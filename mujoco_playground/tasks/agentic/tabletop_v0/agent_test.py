# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for tabletop_v0 plan compilation, execution, and oracle simulation."""

import dataclasses
import json
import os
import signal
import sys
import tempfile

if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
  os.environ["MUJOCO_GL"] = "osmesa"
os.environ.setdefault("WARP_CACHE_PATH", "/tmp/wp_kernel_cache")

# pylint: disable=g-import-not-at-top
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import mujoco
from mujoco_playground.tasks.agentic.tabletop_v0 import agent
from mujoco_playground.tasks.agentic.tabletop_v0 import calibration
from mujoco_playground.tasks.agentic.tabletop_v0 import embodiment
from mujoco_playground.tasks.agentic.tabletop_v0 import env as agentic_env
from mujoco_playground.tasks.agentic.tabletop_v0 import task as agentic_task
from mujoco_playground.tasks.agentic.tabletop_v0 import vision as agentic_vision
import numpy as np
from PIL import Image
import torch

# pylint: enable=g-import-not-at-top


def run_oracle_episode(
    env,
    task,
    robot: str,
    max_turns: int = 3,
    speed_scale: float = 1.0,
    max_speed_scale: float = 2.0,
) -> tuple[bool, int, set[str]]:
  """Runs one oracle episode; returns success, steps, and skipped cubes."""
  backend = agent.OracleBackend(env, task, max_turns=max_turns)
  policy = agent.AgentPolicy(
      backend,
      robot,
      dt=env.device_layer.control_timestep,
      speed_scale=speed_scale,
      max_speed_scale=max_speed_scale,
  )
  torch.manual_seed(0)
  ts = env.reset()
  policy.reset(ts.observation)
  steps, success, idle = 0, False, 0
  while not ts.last():
    ts = env.step({"action": policy.step(ts.observation, success)})
    steps += 1
    success |= float(np.asarray(ts.reward["reward"]).reshape(-1)[0]) >= 1.0
    idle = idle + 1 if backend.exhausted and not policy.executor.busy else 0
    if success or idle > 100:
      break
  return success, steps, set(backend._sort_skipped)  # pylint: disable=protected-access


class PlanExecutorTest(parameterized.TestCase):

  def _obs(
      self, xyz, yaw=0.0, pitch=agent.PITCH_DOWN, grip=1.0
  ) -> dict[str, object]:
    return {
        "ee_pos": torch.tensor(np.asarray([xyz], dtype=np.float32)),
        "ee_ori": torch.tensor([[yaw, pitch]], dtype=torch.float32),
        "gripper_state": torch.tensor([[grip]], dtype=torch.float32),
        "joint_pos": torch.zeros((1, 6)),
    }

  def test_grasp_expands_to_smooth_vertical_approach(self):
    ex = agent.PlanExecutor("so101")
    obs = self._obs([0.2, 0.0, 0.15])
    ex.sync(obs)
    ex.load([{"op": "grasp", "x": 0.25, "y": 0.05, "z": 0.015}], obs)
    actions = []
    measured_gripper = 0.2
    while ex.busy:
      pose = ex._pose[:3]  # pylint: disable=protected-access
      action = ex.step(self._obs(pose, grip=measured_gripper))
      actions.append(action)
      measured_gripper = float(action[3])
    actions = np.stack(actions)
    self.assertEqual(ex.status, "done")
    low = actions[actions[:, 2] < 0.05]
    np.testing.assert_allclose(low[:, :2], [[0.25, 0.05]] * len(low), atol=1e-6)
    closed = actions[actions[:, 3] < 0.5]
    self.assertGreater(len(closed), 0)
    self.assertLessEqual(closed[0, 2], 0.02 + 1e-6)
    self.assertLess(actions[-1, 3], 0.5)
    speed = np.linalg.norm(np.diff(actions[:, :3], axis=0), axis=1) / ex.dt
    self.assertLess(speed.max(), 1.9 * agent.LINEAR_SPEED)

  def test_grasp_uses_pregrasp_and_confirms_open_jaws(self):
    for index in range(10):
      with self.subTest(index=index):
        x = 0.22 + index * 0.002
        y = -0.04 + index * 0.006
        ex = agent.PlanExecutor("so101")
        obs = self._obs([0.2, 0.0, 0.15])
        obs["joint_pos"] = torch.tensor(
            [embodiment.get("so101").home_qpos], dtype=torch.float32
        )
        ex.sync(obs)
        ex.load([{"op": "grasp", "x": x, "y": y, "z": 0.015}], obs)
        segments = ex._segments  # pylint: disable=protected-access
        labels = [segment.label for segment in segments]
        transit = next(s for s in segments if s.label == "grasp:transit")
        opening = next(s for s in segments if s.label == "grasp:open")
        descend = next(s for s in segments if s.label == "grasp:descend")
        self.assertLess(
            labels.index("grasp:open"), labels.index("grasp:descend")
        )
        self.assertTrue(opening.verify_open)
        self.assertEqual(opening.gripper, 1.0)
        self.assertAlmostEqual(transit.pose[2] - descend.pose[2], agent.HOVER)
        np.testing.assert_allclose(transit.pose[:2], [x, y])
        np.testing.assert_allclose(descend.pose[:2], [x, y])

  def test_pregrasp_reduces_clearance_for_unreachable_ik_pose(self):
    emb = embodiment.get("so101")
    obs = self._obs([0.165, 0.05, 0.175])
    obs["joint_pos"] = torch.tensor([emb.home_qpos], dtype=torch.float32)
    ex = agent.PlanExecutor("so101")
    ex.sync(obs)
    ex.load([{"op": "grasp", "x": 0.14, "y": 0.0, "z": 0.024}], obs)
    transit = next(
        segment
        for segment in ex._segments  # pylint: disable=protected-access
        if segment.label == "grasp:transit"
    )
    descend = next(
        segment
        for segment in ex._segments  # pylint: disable=protected-access
        if segment.label == "grasp:descend"
    )
    hover = transit.pose[2] - descend.pose[2]
    self.assertGreaterEqual(hover, agent.MIN_REACHABLE_HOVER)
    self.assertLess(hover, agent.HOVER)

  def test_grasp_targets_are_clamped_to_ik_workspace(self):
    emb = embodiment.get("so101")
    obs = self._obs([0.165, 0.05, 0.175])
    obs["joint_pos"] = torch.tensor([emb.home_qpos], dtype=torch.float32)
    ex = agent.PlanExecutor("so101")
    ex.sync(obs)
    ex.load(
        [{"op": "grasp", "x": 0.1336, "y": -0.1818, "z": 0.009}],
        obs,
    )
    transit = next(
        segment
        for segment in ex._segments  # pylint: disable=protected-access
        if segment.label == "grasp:transit"
    )
    descend = next(
        segment
        for segment in ex._segments  # pylint: disable=protected-access
        if segment.label == "grasp:descend"
    )
    np.testing.assert_allclose(
        transit.pose[:2], emb.workspace_min[:2], atol=1e-6
    )
    np.testing.assert_allclose(descend.pose[:3], emb.workspace_min, atol=1e-6)

  def test_five_x_speed_does_not_accelerate_grasp_segments(self):
    durations = []
    for speed_scale in (1.0, 5.0):
      ex = agent.PlanExecutor("so101", speed_scale=speed_scale)
      obs = self._obs([0.2, 0.0, 0.15])
      obs["joint_pos"] = torch.tensor(
          [embodiment.get("so101").home_qpos], dtype=torch.float32
      )
      ex.sync(obs)
      ex.load([{"op": "grasp", "x": 0.25, "y": 0.0, "z": 0.015}], obs)
      transit = next(
          segment
          for segment in ex._segments  # pylint: disable=protected-access
          if segment.label == "grasp:transit"
      )
      ex._begin(transit)  # pylint: disable=protected-access
      durations.append(ex._duration)  # pylint: disable=protected-access
    self.assertAlmostEqual(durations[0], durations[1])

  def test_unsettled_motion_aborts_before_descent_and_retreats(self):
    ex = agent.PlanExecutor("so101")
    obs = self._obs([0.2, 0.0, 0.15])
    ex.sync(obs)
    ex.load([{"op": "grasp", "x": 0.25, "y": 0.0, "z": 0.015}], obs)
    labels = []
    action = np.zeros(7)
    with mock.patch.object(agent, "SETTLE_TIMEOUT_SECS", 0.0):
      while ex.busy:
        segments = ex._segments  # pylint: disable=protected-access
        labels.append(segments[0].label if segments else "settling")
        pose = ex._pose[:3]  # pylint: disable=protected-access
        action = ex.step(self._obs(pose, grip=1.0))
    self.assertEqual(ex.status, "motion_failed")
    self.assertNotIn("grasp:descend", labels)
    self.assertEqual(action[3], 1.0)
    self.assertGreater(action[2], 0.15)

  def test_grasp_does_not_descend_if_gripper_fails_to_open(self):
    ex = agent.PlanExecutor("so101")
    obs = self._obs([0.2, 0.0, 0.15])
    ex.sync(obs)
    ex.load([{"op": "grasp", "x": 0.25, "y": 0.0, "z": 0.015}], obs)
    labels = []
    while ex.busy:
      segments = ex._segments  # pylint: disable=protected-access
      labels.append(segments[0].label if segments else "settling")
      pose = ex._pose[:3]  # pylint: disable=protected-access
      ex.step(self._obs(pose, grip=0.5))
    self.assertEqual(ex.status, "grasp_failed")
    self.assertNotIn("grasp:descend", labels)

  def test_empty_grasp_aborts_and_reopens(self):
    ex = agent.PlanExecutor("so101")
    obs = self._obs([0.2, 0.0, 0.15])
    ex.sync(obs)
    ex.load(
        [
            {
                "op": "grasp",
                "x": 0.25,
                "y": 0.0,
                "z": 0.015,
                "verify_grasp": True,
            },
            {"op": "home"},
        ],
        obs,
    )
    a = np.zeros(7)
    measured_gripper = 1.0
    while ex.busy:
      pose = ex._pose[:3]  # pylint: disable=protected-access
      a = ex.step(self._obs(pose, grip=measured_gripper))
      measured_gripper = float(a[3])
    self.assertEqual(ex.status, "grasp_failed")
    self.assertEqual(a[3], 1.0)
    self.assertGreater(a[2], 0.08)

  def test_code_as_policies_compiles_loops_and_yaw(self):
    code = """```python
bx, by = 0.21, -0.05
for i, (cx, cy, yaw_deg) in enumerate([(0.23, 0.02, 15), (0.19, 0.07, -35)], 1):
  robot.grasp(x=cx, y=cy, z=0.015, yaw_deg=yaw_deg)
  robot.place(x=bx, y=by, z=0.015 + 0.03 * i)
robot.look_at(u=0.5, v=0.5, z=0.12)
robot.home()
```"""
    plan = agent.parse_plan(code)
    self.assertLen(plan, 6)
    self.assertEqual(plan[0]["op"], "grasp")
    self.assertEqual(plan[0]["yaw_deg"], 15)
    self.assertAlmostEqual(plan[1]["z"], 0.045)
    self.assertAlmostEqual(plan[3]["z"], 0.075)
    self.assertEqual(plan[4]["op"], "goto")
    self.assertAlmostEqual(plan[4]["pitch"], agent.PITCH_DOWN)
    self.assertEqual(plan[5], {"op": "home"})

  @parameterized.parameters("so101", "yam")
  def test_resolve_pixels_and_kinematics_round_trip(self, robot):
    emb = embodiment.get(robot)
    qpos = np.asarray(emb.home_qpos)
    kin = agent.kinematics(emb)

    # Pixel <-> world round-trip at the home configuration.
    u0, v0 = kin.image_size[0] * 0.5, kin.image_size[1] * 0.5
    xy = kin.deproject(u0, v0, qpos, z_plane=0.015)
    proj = kin.project(np.array([xy[0], xy[1], 0.015]), qpos)
    assert proj is not None
    np.testing.assert_allclose(proj, (u0, v0), atol=1e-2)

    plan = [
        {"op": "grasp", "u": 330, "v": 250, "z": 0.015, "yaw_deg": 10},
        {"op": "place", "u": 0.5, "v": 0.5, "z": 0.045},
        {"op": "goto", "u": 0.5, "v": 0.5, "z": 0.14},
        {"op": "home"},
    ]
    out = agent.resolve_pixels(plan, qpos, emb)
    np.testing.assert_allclose(
        [out[0]["x"], out[0]["y"]], kin.deproject(330, 250, qpos, 0.015)
    )
    np.testing.assert_allclose(
        [out[1]["x"], out[1]["y"]], kin.deproject(0.5, 0.5, qpos, 0.03)
    )
    np.testing.assert_allclose(
        [out[2]["x"], out[2]["y"]], kin.deproject(0.5, 0.5, qpos, agent.GRID_Z)
    )
    self.assertNotIn("u", out[0])
    self.assertEqual(out[0]["yaw_deg"], 10)
    self.assertEqual(out[3], {"op": "home"})

  def test_move_by_and_gripper_primitives(self):
    ex = agent.PlanExecutor("yam")
    obs = self._obs([0.2, 0.0, 0.12], grip=0.25)
    ex.sync(obs)
    ex.load(
        agent.parse_plan(
            "robot.move_by(dx=0.02, dy=-0.01, dz=-0.03, dyaw_deg=15,"
            " dpitch_deg=-10, speed=0.04)\n"
            "robot.open_gripper()\n"
            "robot.close_gripper()\n"
            "robot.done()"
        ),
        obs,
    )
    actions = []
    while ex.busy:
      pose = ex._pose[:3]  # pylint: disable=protected-access
      ori = ex._pose[3:5]  # pylint: disable=protected-access
      actions.append(
          ex.step(self._obs(pose, yaw=ori[0], pitch=ori[1], grip=0.25))
      )
    actions = np.stack(actions)
    self.assertEqual(ex.status, "done")
    np.testing.assert_allclose(
        ex._pose[:3], [0.22, -0.01, 0.09], atol=1e-5  # pylint: disable=protected-access
    )
    self.assertTrue(np.any(actions[:, 3] > 0.9))
    self.assertEqual(float(actions[-1, 3]), 0.0)

  @parameterized.parameters("so101", "yam")
  def test_verify_grasp_compares_measured_and_commanded_opening(self, robot):
    emb = embodiment.get(robot)
    closed = emb.commanded_opening(0.0)

    def run(code, grip):
      ex = agent.PlanExecutor(robot)
      obs = self._obs([0.22, 0.0, 0.12])
      ex.sync(obs)
      ex.load(agent.parse_plan(code), obs)
      a = np.zeros(7)
      while ex.busy:
        pose = ex._pose[:3]  # pylint: disable=protected-access
        a = ex.step(self._obs(pose, grip=grip))
      return ex, float(a[3])

    ex, a = run("robot.close_gripper(verify_grasp=True)", closed)
    self.assertEqual(ex.status, "grasp_failed")
    self.assertEqual(a, 1.0)
    ex, a = run("robot.close_gripper()", closed)
    self.assertEqual(ex.status, "done")
    self.assertEqual(a, 0.0)
    held = closed + 2 * agent.GRASP_THRESHOLD
    ex, _ = run("robot.close_gripper(verify_grasp=True)", held)
    self.assertEqual(ex.status, "done")
    self.assertTrue(ex.holding(self._obs([0.22, 0.0, 0.12], grip=held)))
    ex, a = run("robot.gripper(0.4)", emb.commanded_opening(0.4))
    self.assertEqual(ex.status, "done")
    self.assertAlmostEqual(a, 0.4, places=6)

  def test_grasp_and_place_opening_and_clearance(self):
    ex = agent.PlanExecutor("yam")
    obs = self._obs([0.30, 0.0, 0.12], grip=0.2)
    ex.sync(obs)
    plan = agent.parse_plan(
        "robot.grasp(0.30, 0.0, 0.015, opening=0.4)\n"
        "robot.place(0.30, 0.1, 0.03, opening=0.3, clearance=0.002)"
    )
    ex.load(plan, obs)
    segs = ex._segments  # pylint: disable=protected-access
    grip = {s.label: s.gripper for s in segs}
    self.assertEqual(grip["grasp:transit"], 0.4)
    self.assertEqual(grip["grasp:descend"], 0.4)
    self.assertEqual(grip["grasp:gripper"], 0.0)
    self.assertEqual(grip["place:descend"], 0.0)
    self.assertEqual(grip["place:gripper"], 0.3)
    descend = next(s for s in segs if s.label == "place:descend")
    self.assertAlmostEqual(
        float(descend.pose[2]),
        max(0.03 + 0.002, ex.embodiment.workspace_min[2]),
        places=5,
    )

  def test_move_until_contact_and_place_until_contact(self):
    ex = agent.PlanExecutor("so101")
    obs = self._obs([0.22, 0.0, 0.10], grip=0.2)
    ex.sync(obs)
    ex.load(
        agent.parse_plan(
            "robot.move_until_contact(dz=-0.08, speed=0.04, max_lag=0.012,"
            " relief=0.002)"
        ),
        obs,
    )
    a = np.zeros(7)
    while ex.busy:
      pose = ex._pose[:3].copy()  # pylint: disable=protected-access
      pose[2] = max(pose[2], 0.05)
      a = ex.step(self._obs(pose, grip=0.2))
    self.assertEqual(ex.status, "contact")
    self.assertTrue(ex.stopped_on_contact)
    self.assertEqual(ex.contact_pos, [0.22, 0.0, 0.05])
    self.assertAlmostEqual(float(a[2]), 0.052, places=3)

  def test_inflight_grasp_slip_during_place_transit(self):
    ex = agent.PlanExecutor("so101")
    obs = self._obs([0.20, -0.05, 0.12], grip=0.2)
    ex.sync(obs)
    ex.load(
        agent.parse_plan(
            "robot.close_gripper(verify_grasp=True)\n"
            "robot.place(x=0.25, y=0.06, z=0.075)"
        ),
        obs,
    )
    ticks, labels = 0, []
    a = np.zeros(7)
    while ex.busy:
      segs = ex._segments  # pylint: disable=protected-access
      labels.append(segs[0].label if segs else "")
      ticks += labels[-1].startswith("place:")
      pose = ex._pose[:3]  # pylint: disable=protected-access
      grip = 0.02 if ticks > 6 else 0.2
      a = ex.step(self._obs(pose, grip=grip))
    self.assertEqual(ex.status, "grasp_failed")
    self.assertEqual(float(a[3]), 1.0)
    self.assertNotIn("place:descend", labels)

  def test_bridge_and_calibration_card(self):
    bridge_dir = self.enterContext(tempfile.TemporaryDirectory())
    cal_out = calibration.generate_card(
        "so101", os.path.join(bridge_dir, "card.png")
    )
    with Image.open(cal_out) as img:
      self.assertEqual(img.size, (640, 480))

    backend = agent.BridgeBackend(
        "test task", bridge_dir, http_port=0, emb="so101", max_turns=1
    )
    try:
      obs = self._obs([0.2, 0.0, 0.15])
      obs["wrist_rgb"] = np.zeros((240, 320, 3), dtype=np.uint8)
      backend.on_reset(obs)
      self.assertFalse(backend.exhausted)
      with backend._lock:  # pylint: disable=protected-access
        backend._pending = [{"op": "home"}]  # pylint: disable=protected-access
      self.assertEqual(backend.plan(obs), [{"op": "home"}])
      self.assertTrue(backend.exhausted)
      with open(os.path.join(bridge_dir, "obs.json"), encoding="utf-8") as f:
        payload = json.load(f)
      self.assertIn("calibration_image", payload)
    finally:
      backend.close()

  def test_shutdown_ignores_sigint_and_keeps_torque_on_failure(self):
    emb = embodiment.get("so101")
    follower = mock.MagicMock()
    follower.get_measurements.return_value = {
        k: np.float32(0.0) for k in emb.joint_position_keys
    }
    camera = mock.MagicMock()
    seen_sigint = []

    def _on_set_commands(cmds):
      del cmds
      seen_sigint.append(signal.getsignal(signal.SIGINT))

    follower.set_commands.side_effect = _on_set_commands
    orig_sigint = signal.getsignal(signal.SIGINT)
    closer = agentic_env.Shutdown(
        follower=follower, emb=emb, camera=camera, duration_secs=0.01, dt=0.01
    )
    closer.close()
    self.assertEqual(seen_sigint, [signal.SIG_IGN])
    self.assertEqual(signal.getsignal(signal.SIGINT), orig_sigint)
    follower.close.assert_called_once()
    camera.close.assert_called_once()

    follower.reset_mock()
    camera.reset_mock()
    follower.get_measurements.side_effect = RuntimeError("bus error")
    closer.close()
    follower.close.assert_not_called()
    camera.close.assert_called_once()


class OracleTest(parameterized.TestCase):

  def _create_sim_env(
      self,
      *,
      task: str | agentic_task.Task,
      robot: str,
      episode_length_secs: float,
  ):
    return agentic_env.create_sim_env(
        task=task,
        robot=robot,
        episode_length_secs=episode_length_secs,
        enable_wrist_camera=False,
    )

  def test_color_sort_skips_cube_after_three_failed_attempts(self):
    task = agentic_task.make_color_sort_task(2, rng=np.random.default_rng(42))
    task = dataclasses.replace(task, vision_oracle=None)
    assert task.spawn_xy is not None
    poses = {
        obj.name: np.asarray(
            [*task.spawn_xy[obj.name], obj.rest_z, 0.0], dtype=np.float64
        )
        for obj in task.objects
    }
    backend = agent.OracleBackend(None, task, max_turns=20)
    backend.poses = mock.Mock(return_value=poses)

    backend.plan({})
    first_cube = backend._sort_target  # pylint: disable=protected-access
    self.assertIsNotNone(first_cube)
    for _ in range(3):
      backend.on_plan_done({}, "grasp_failed", False)
      if _ < 2:
        backend.plan({})

    self.assertIn(
        first_cube, backend._sort_skipped  # pylint: disable=protected-access
    )
    backend.plan({})
    second_cube = backend._sort_target  # pylint: disable=protected-access
    self.assertIsNotNone(second_cube)
    self.assertNotEqual(second_cube, first_cube)

    for _ in range(3):
      backend.on_plan_done({}, "grasp_failed", False)
      if _ < 2:
        backend.plan({})
    backend.plan({})
    backend.on_plan_done({}, "done", False)
    self.assertTrue(backend.exhausted)

  @parameterized.parameters(*sorted(embodiment.EMBODIMENTS))
  def test_oracle_solves_cube_in_bowl(self, robot):
    task = agentic_task.TASKS["cube_in_bowl"]
    env = self._create_sim_env(
        task="cube_in_bowl", robot=robot, episode_length_secs=60.0
    )
    try:
      success, steps, skipped = run_oracle_episode(env, task, robot)
    finally:
      env.close()
    self.assertTrue(
        success and not skipped,
        f"{robot}/cube_in_bowl not solved in {steps} steps",
    )

  def test_oracle_sorts_ten_cubes_by_color(self):
    task = agentic_task.make_color_sort_task(10, rng=np.random.default_rng(42))
    env = self._create_sim_env(
        task=task, robot="so101", episode_length_secs=300.0
    )
    try:
      success, steps, skipped = run_oracle_episode(
          env, task, "so101", max_turns=20
      )
    finally:
      env.close()
    self.assertTrue(
        success or skipped,
        f"so101/color_sort neither solved nor skipped a stuck cube in {steps}"
        " steps",
    )

  def test_overhead_camera_classifies_twenty_cubes(self):
    task = agentic_task.make_color_sort_task(20, rng=np.random.default_rng(42))
    env = self._create_sim_env(
        task=task, robot="so101", episode_length_secs=60.0
    )
    try:
      ts = env.reset()
      poses = agent.OracleBackend(env, task).poses()
      detected = agentic_vision.classify_sorting_colors(
          ts.observation["sorting_rgb"], poses
      )
    finally:
      env.close()
    expected = {
        obj.name: agentic_task._classify_color(obj.rgba)
        for obj in task.objects
        if obj.name.startswith("cube_")
    }
    self.assertEqual(detected, expected)

  def test_overhead_camera_classifies_hsv_colors_across_brightness(self):
    task = agentic_task.make_color_sort_task(10, rng=np.random.default_rng(42))
    assert task.spawn_xy is not None
    image = np.full((480, 640, 3), 48, dtype=np.uint8)
    poses = {}
    palette = {
        "red": ((220, 64, 54), (132, 38, 34)),
        "green": ((68, 194, 80), (41, 116, 48)),
        "blue": ((42, 100, 220), (26, 62, 138)),
    }
    expected = {}
    for index, cube in enumerate(
        obj for obj in task.objects if obj.name.startswith("cube_")
    ):
      x, y = task.spawn_xy[cube.name]
      poses[cube.name] = np.asarray([x, y, cube.rest_z, 0.0])
      color = agentic_task._classify_color(cube.rgba)
      expected[cube.name] = color
      u, v = agentic_vision._project_world_to_image(
          x, y, cube.rest_z, width=640, height=480
      )
      image[v - 5 : v + 6, u - 5 : u + 6] = palette[color][index % 2]
      image[v - 5 : v - 2, u - 5 : u + 6] = (230, 230, 230)

    detected = agentic_vision.classify_sorting_colors(image, poses)

    self.assertEqual(detected, expected)

  def test_color_sort_continues_when_camera_cannot_see_a_cube(self):
    task = agentic_task.make_color_sort_task(10, rng=np.random.default_rng(42))
    assert task.spawn_xy is not None
    poses = {
        obj.name: np.asarray(
            [*task.spawn_xy[obj.name], obj.rest_z, 0.0], dtype=np.float64
        )
        for obj in task.objects
    }
    image = np.zeros((480, 640, 3), dtype=np.float32)
    assert task.vision_oracle is not None

    plan = task.vision_oracle(poses, image)
    skipped_cube = plan[0]["_oracle_target_cube"]
    next_plan = task.vision_oracle(
        poses, image, excluded_cubes=frozenset({skipped_cube})
    )

    self.assertEqual(plan[0]["op"], "grasp")
    self.assertNotEqual(next_plan[0]["_oracle_target_cube"], skipped_cube)

  @parameterized.parameters(7, 42, 123)
  def test_oracle_sorts_or_skips_ten_cubes_at_five_x(self, seed):
    task = agentic_task.make_color_sort_task(
        10, rng=np.random.default_rng(seed)
    )
    env = self._create_sim_env(
        task=task, robot="so101", episode_length_secs=300.0
    )
    try:
      success, steps, skipped = run_oracle_episode(
          env,
          task,
          "so101",
          max_turns=20,
          speed_scale=5.0,
          max_speed_scale=5.0,
      )
    finally:
      env.close()
    self.assertTrue(
        success or skipped,
        "so101/color_sort at 5x neither solved nor skipped a stuck cube "
        f"in {steps} steps",
    )

  def test_color_sort_targets_are_flat_plates(self):
    task = agentic_task.TASKS["color_sort"]
    plates = [obj for obj in task.objects if obj.name.endswith("_plate")]
    self.assertLen(plates, 3)
    for plate in plates:
      model = plate.spec().compile()
      self.assertEqual(model.ngeom, 1)
      self.assertEqual(model.geom_type[0], mujoco.mjtGeom.mjGEOM_BOX)
      np.testing.assert_allclose(model.geom_size[0], [0.060, 0.060, 0.003])

  def test_color_sort_task_supports_one_to100_randomized_cubes(self):
    for num_cubes in (1, 10, 11, 20, 100):
      with self.subTest(num_cubes=num_cubes):
        task = agentic_task.make_color_sort_task(
            num_cubes, rng=np.random.default_rng(7)
        )
        assert task.spawn_xy is not None
        cubes = [obj for obj in task.objects if obj.name.startswith("cube_")]
        self.assertLen(cubes, num_cubes)
        counts = {
            color: sum(
                agentic_task._classify_color(cube.rgba) == color
                for cube in cubes
            )
            for color in ("red", "green", "blue")
        }
        self.assertEqual(sum(counts.values()), num_cubes)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertLen(task.spawn_xy, num_cubes + 3)
        self.assertEqual(
            sum(
                len(keys)
                for keys in task.success_params["object_keys_by_color"].values()
            ),
            num_cubes,
        )
        if num_cubes == 10:
          self.assertAlmostEqual(max(cube.half[0] for cube in cubes), 0.015)
        for index, cube in enumerate(cubes):
          cube_x, cube_y = task.spawn_xy[cube.name]
          for other in cubes[index + 1 :]:
            other_x, other_y = task.spawn_xy[other.name]
            overlaps_x = abs(cube_x - other_x) < cube.half[0] + other.half[0]
            overlaps_y = abs(cube_y - other_y) < cube.half[1] + other.half[1]
            self.assertFalse(
                overlaps_x and overlaps_y,
                f"{cube.name} overlaps {other.name} at spawn",
            )
        plates = [obj for obj in task.objects if obj.name.endswith("_plate")]
        for cube in cubes:
          for plate in plates:
            cube_x, cube_y = task.spawn_xy[cube.name]
            plate_x, plate_y = task.spawn_xy[plate.name]
            gap_x = abs(cube_x - plate_x) - cube.half[0] - plate.half[0]
            gap_y = abs(cube_y - plate_y) - cube.half[1] - plate.half[1]
            self.assertGreaterEqual(
                max(gap_x, gap_y) + 1e-9,
                0.005,
                f"{cube.name} overlaps {plate.name}",
            )

        if num_cubes in (20, 100):
          if num_cubes == 100:
            self.assertLess(max(cube.half[0] for cube in cubes), 0.006)
          poses = {
              obj.name: np.asarray([*task.spawn_xy[obj.name], obj.rest_z, 0.0])
              for obj in task.objects
          }
          for _ in range(num_cubes + 1):
            plan = task.oracle(poses)
            if plan[0]["op"] == "home":
              break
            self.assertEqual(plan[0]["op"], "grasp")
            target = plan[1]
            self.assertLessEqual(
                np.hypot(target["x"] - 0.04, target["y"]), 0.24
            )
            moved_cube = min(
                cubes,
                key=lambda cube: np.hypot(
                    poses[cube.name][0] - plan[0]["x"],
                    poses[cube.name][1] - plan[0]["y"],
                ),
            )
            poses[moved_cube.name] = np.asarray([
                target["x"],
                target["y"],
                0.01,
                0.0,
            ])
          else:
            self.fail("Color-sort oracle did not finish all 100 cubes.")

    task_a = agentic_task.make_color_sort_task(10, rng=np.random.default_rng(1))
    task_b = agentic_task.make_color_sort_task(10, rng=np.random.default_rng(2))
    assert task_a.spawn_xy is not None
    assert task_b.spawn_xy is not None
    colors_a = [
        agentic_task._classify_color(obj.rgba)
        for obj in sorted(
            (obj for obj in task_a.objects if obj.name.startswith("cube_")),
            key=lambda obj: task_a.spawn_xy[obj.name],
        )
    ]
    colors_b = [
        agentic_task._classify_color(obj.rgba)
        for obj in sorted(
            (obj for obj in task_b.objects if obj.name.startswith("cube_")),
            key=lambda obj: task_b.spawn_xy[obj.name],
        )
    ]
    self.assertNotEqual(colors_a, colors_b)

  def test_env_config_accepts_dynamic_color_sort_task(self):
    task = agentic_task.make_color_sort_task(100, rng=np.random.default_rng(3))
    cfg = agentic_task.env_config(task=task, robot="so101")
    cube_devices = [
        name for name in cfg.device_layer.devices if name.startswith("cube_")
    ]
    self.assertLen(cube_devices, 100)
    env = agentic_env.create_sim_env(
        task=task,
        robot="so101",
        episode_length_secs=60.0,
        enable_wrist_camera=False,
    )
    try:
      model = env.device_layer.sim.mj_model
      self.assertGreater(model.body("cube_100/cube_100").id, 0)
      env.reset()
    finally:
      env.close()


if __name__ == "__main__":
  absltest.main()
