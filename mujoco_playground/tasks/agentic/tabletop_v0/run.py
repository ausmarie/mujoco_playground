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

"""Runs an agent on the tabletop pick-and-place tasks in sim or on a real arm.

The arm is chosen with `--robot` (see `embodiment.EMBODIMENTS`); tasks, the
agent harness and the bridge protocol are robot-agnostic.

Examples:
  # Oracle practice run in simulation.
  run --task=stack3 --agent=oracle --episodes=10
  # Same task on the i2rt YAM arm.
  run --robot=yam --task=stack3 --agent=oracle
  # Hand control to an external agent over HTTP (see ctl.py), with a viewer.
  run --task=stack3 --agent=bridge --viewer
  # Same agent, real robot.
  run --mode=real --agent=bridge --task_prompt="Stack the three cubes."
"""

from dataclasses import dataclass
import os
import queue
import threading
import time
from typing import Any

os.environ.setdefault("WARP_CACHE_PATH", "/tmp/wp_kernel_cache")

# pylint: disable=g-import-not-at-top
from absl import app
from absl import flags
from etils import epath
import mujoco
from mujoco.studio import app as studio_app
from mujoco.studio import launch_web
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio import viewer_protocol
from mujoco.studio.dear_imgui import dear_imgui as imgui
from mujoco_playground.tasks.agentic.tabletop_v0 import agent
from mujoco_playground.tasks.agentic.tabletop_v0 import embodiment
from mujoco_playground.tasks.agentic.tabletop_v0 import env as agentic_env
from mujoco_playground.tasks.agentic.tabletop_v0 import task as agentic_task
import numpy as np
from reaf.simulation.torch import flat_scene as build

# pylint: enable=g-import-not-at-top

_FLAGS = flags.FlagValues()

_MODE = flags.DEFINE_enum(
    "mode", "sim", ["sim", "real"], "Sim or real arm.", flag_values=_FLAGS
)
_ROBOT = flags.DEFINE_enum(
    "robot",
    "so101",
    sorted(embodiment.EMBODIMENTS),
    "Arm embodiment.",
    flag_values=_FLAGS,
)
_AGENT = flags.DEFINE_enum(
    "agent",
    "oracle",
    ["oracle", "bridge", "cli"],
    "Where plans come from.",
    flag_values=_FLAGS,
)
_TASK = flags.DEFINE_enum(
    "task",
    "cube_in_bowl",
    sorted(agentic_task.TASKS),
    "Sim task to load.",
    flag_values=_FLAGS,
)
_TASK_PROMPT = flags.DEFINE_string(
    "task_prompt",
    "",
    "Instruction for the agent (defaults to the task's).",
    flag_values=_FLAGS,
)
_EPISODES = flags.DEFINE_integer(
    "episodes", 1, "Number of episodes.", flag_values=_FLAGS
)
_MAX_TURNS = flags.DEFINE_integer(
    "max_turns",
    0,
    "Maximum model turns per episode (0 uses backend default: unlimited for"
    " bridge, 20 for cli, 3 for oracle).",
    flag_values=_FLAGS,
)
_EPISODE_LENGTH_SECS = flags.DEFINE_float(
    "episode_length_secs",
    1800.0,
    "Maximum active episode duration in seconds.",
    flag_values=_FLAGS,
)
_VIEWER = flags.DEFINE_bool(
    "viewer", False, "Show the MuJoCo Studio viewer.", flag_values=_FLAGS
)
_HTTP_PORT = flags.DEFINE_integer(
    "http_port", 8081, "Bridge HTTP port.", flag_values=_FLAGS
)
_BRIDGE_DIR = flags.DEFINE_string(
    "bridge_dir",
    "",
    "Bridge directory for obs.json and wrist_cam.png.",
    flag_values=_FLAGS,
)
_CLI_CMD = flags.DEFINE_string(
    "cli_cmd", "gemini -p", "Command for --agent=cli.", flag_values=_FLAGS
)
_VIDEO = flags.DEFINE_string(
    "video",
    "",
    "Optional output path (.mp4 or .gif) to record the rollout.",
    flag_values=_FLAGS,
)
_SPEED_SCALE = flags.DEFINE_float(
    "speed_scale",
    0.0,
    "Motion speed multiplier (0 uses mode default: 0.35 for real, 1.0 for"
    " sim; simulation is capped at 5x).",
    flag_values=_FLAGS,
)
_PLAYBACK_SPEED = flags.DEFINE_enum(
    "playback_speed",
    "1",
    ["1", "2", "5", "10", "20", "50", "100"],
    "Simulation viewer playback speed; applies only with --viewer in sim mode.",
    flag_values=_FLAGS,
)

_PROMPT_FILE = epath.Path(__file__).parent / "AGENT_PROMPT.md"


@dataclass(frozen=True)
class _SortRunRequest:
  num_cubes: int
  playback_speed: int


class _SortControlPanel(plugin.ViewerPlugin):
  """Thread-safe controls for repeated color-sort runs."""

  _SPEEDS = (1, 2, 5, 10, 20, 50, 100)

  def __init__(self, playback_speed: int):
    self._lock = threading.Lock()
    self._requests: queue.Queue[_SortRunRequest] = queue.Queue()
    self._num_cubes = 10
    self._playback_speed = playback_speed
    self._running = False
    self._paused = False
    self._completion: tuple[int, bool, int] | None = None
    self._completion_serial = 0
    self._dismissed_completion_serial = 0

  def configuration(self) -> tuple[int, int]:
    with self._lock:
      return self._num_cubes, self._playback_speed

  def is_running(self) -> bool:
    with self._lock:
      return self._running

  def is_paused(self) -> bool:
    with self._lock:
      return self._paused

  def set_running(self, running: bool) -> None:
    with self._lock:
      self._running = running
      self._paused = False

  def complete(self, num_cubes: int, success: bool) -> None:
    with self._lock:
      self._running = False
      self._paused = False
      self._completion = (num_cubes, success, self._completion_serial + 1)
      self._completion_serial += 1

  def take_run_request(self) -> _SortRunRequest | None:
    try:
      return self._requests.get_nowait()
    except queue.Empty:
      return None

  @messages.handler(priority=messages.Priority.USER)
  def _on_build_gui(self, _: messages.BuildGuiEvent) -> None:
    io = imgui.GetIO()
    flags = (
        int(imgui.WindowFlags.NoMove)
        | int(imgui.WindowFlags.NoResize)
        | int(imgui.WindowFlags.NoCollapse)
        | int(imgui.WindowFlags.NoSavedSettings)
        | int(imgui.WindowFlags.NoDocking)
    )
    imgui.SetNextWindowPos(
        imgui.Vec2(12.0, io.DisplaySize.y - 12.0),
        int(imgui.Cond.Always),
        imgui.Vec2(0.0, 1.0),
    )
    imgui.Begin("Color Sort Controls", True, flags)
    with self._lock:
      num_cubes = self._num_cubes
      playback_speed = self._playback_speed
      running = self._running
      paused = self._paused
      completion = self._completion

    imgui.BeginDisabled(running)
    changed, num_cubes = imgui.InputInt("Cubes", num_cubes)
    num_cubes = max(1, min(100, num_cubes))
    speed_index = self._SPEEDS.index(playback_speed)
    changed_speed, speed_index = imgui.Combo(
        "Playback speed",
        speed_index,
        [f"{speed}x" for speed in self._SPEEDS],
    )
    imgui.EndDisabled()
    if changed or changed_speed:
      with self._lock:
        self._num_cubes = num_cubes
        self._playback_speed = self._SPEEDS[speed_index]

    if running:
      imgui.Text("Paused" if paused else f"Sorting {num_cubes} cubes")
      if imgui.Button("Resume" if paused else "Pause"):
        with self._lock:
          self._paused = not self._paused
    else:
      imgui.Text("Ready to run" if completion is None else "Run again anytime")
      if imgui.Button("Run"):
        with self._lock:
          if not self._running:
            self._running = True
            self._paused = False
            self._completion = None
            self._requests.put(
                _SortRunRequest(self._num_cubes, self._playback_speed)
            )
    imgui.End()

    with self._lock:
      completion = self._completion
      show_completion = (
          completion is not None
          and completion[2] > self._dismissed_completion_serial
      )
    if show_completion and completion is not None:
      imgui.SetNextWindowPos(
          imgui.Vec2(io.DisplaySize.x / 2, io.DisplaySize.y / 2),
          int(imgui.Cond.Always),
          imgui.Vec2(0.5, 0.5),
      )
      dialog_flags = (
          int(imgui.WindowFlags.NoMove)
          | int(imgui.WindowFlags.NoResize)
          | int(imgui.WindowFlags.NoCollapse)
          | int(imgui.WindowFlags.NoSavedSettings)
          | int(imgui.WindowFlags.NoDocking)
          | int(imgui.WindowFlags.NoTitleBar)
          | int(imgui.WindowFlags.AlwaysAutoResize)
      )
      imgui.Begin("Sorting finished", True, dialog_flags)
      num_cubes, success, _ = completion
      result = (
          f"All {num_cubes} cubes were sorted."
          if success
          else f"The {num_cubes}-cube run ended before sorting was complete."
      )
      imgui.Text(result)
      imgui.Text("Change the count or speed, then press Run to start again.")
      if imgui.Button("Continue"):
        with self._lock:
          self._dismissed_completion_serial = completion[2]
      imgui.End()


class _SortCubeVisibility(plugin.ViewerPlugin):
  """Shows the color-sort cubes, which use MuJoCo's hidden group 5."""

  @messages.handler(priority=messages.Priority.USER)
  def _on_viewer_init(self, _: plugin.ViewerInitEvent) -> None:
    self.viewer.vis_options.geomgroup[5] = 1


class Viewer:
  """Studio viewer mirroring the sim state or the measured real arm."""

  def __init__(
      self,
      env,
      is_real: bool,
      emb: embodiment.Embodiment,
      control_panel: _SortControlPanel | None = None,
  ):
    self._is_real = is_real
    self._env = env
    self._emb = emb
    if is_real:
      cfg = agentic_task.env_config(robot=emb.name)
      deploy_cfg = build.make_deployment_config(
          cfg, observation_groups=tuple(cfg.observation_adapter)
      )
      self._model = build.build_scene(deploy_cfg).compile()
      self._data = mujoco.MjData(self._model)
      self._qpos_adr = np.array([
          self._model.joint(f"{embodiment.ATTACHMENT_PREFIX}{j}").qposadr[0]
          for j in emb.mj_joints
      ])
    else:
      sim = env.device_layer.sim
      self._model, self._data = sim.mj_model, sim.mj_data
    lookat, distance, azimuth, elevation = emb.overview_camera
    self._model.stat.center[:] = lookat
    self._model.stat.extent = (distance * 1.6) / 1.5
    self._model.vis.global_.azimuth = azimuth
    self._model.vis.global_.elevation = elevation
    if control_panel is None:
      plugins = [studio_app.App(), _SortCubeVisibility()]
    else:
      app_config = studio_app.Config(
          show_options=False,
          show_inspector=False,
          show_view_gizmo=False,
      )
      plugins = [
          studio_app.App(config=app_config),
          _SortCubeVisibility(),
          control_panel,
      ]
    self._viewer = launch_web.launch(
        viewer_protocol.ViewerConfig(open_browser=True),
        plugins=plugins,
    )
    self._viewer.set_model(self._model, data=self._data)

  @property
  def running(self) -> bool:
    return self._viewer.is_running()

  def sync(self, obs) -> None:
    if self._is_real:
      self._data.qpos[self._qpos_adr] = self._emb.follower_to_mj_qpos(
          obs["joint_pos"][0].cpu().numpy()
      )
    else:
      self._data.qpos[:] = self._env.device_layer.sim.data.qpos[0].cpu().numpy()
    mujoco.mj_forward(self._model, self._data)
    self._viewer.sync()

  def replace_env(self, env) -> None:
    """Replaces the simulation model shown by the viewer."""
    self._env = env
    sim = env.device_layer.sim
    self._model, self._data = sim.mj_model, sim.mj_data
    self._model.stat.center[:] = self._emb.overview_camera[0]
    distance = self._emb.overview_camera[1]
    self._model.stat.extent = (distance * 1.6) / 1.5
    self._model.vis.global_.azimuth = self._emb.overview_camera[2]
    self._model.vis.global_.elevation = self._emb.overview_camera[3]
    self._viewer.set_model(self._model, data=self._data)

  def close(self) -> None:
    self._viewer.close()


def _reward(ts) -> float:
  if ts.reward is None:
    return 0.0
  val = ts.reward["reward"] if isinstance(ts.reward, dict) else ts.reward
  return float(np.asarray(val).reshape(-1)[0])


def _color_sort_max_turns(num_cubes: int) -> int:
  return max(20, 3 * num_cubes + 5)


def _create_sort_session(
    emb: embodiment.Embodiment,
    num_cubes: int,
    playback_speed: int,
    rng: np.random.Generator,
):
  task = agentic_task.make_color_sort_task(num_cubes, rng=rng)
  env = agentic_env.create_sim_env(
      task=task,
      robot=emb.name,
      episode_length_secs=_EPISODE_LENGTH_SECS.value,
      enable_wrist_camera=False,
  )
  backend = agent.OracleBackend(
      env, task, max_turns=_color_sort_max_turns(num_cubes)
  )
  speed_scale = _SPEED_SCALE.value if _SPEED_SCALE.value > 0 else 1.0
  speed_scale = min(speed_scale * min(playback_speed, 5), 5.0)
  policy = agent.AgentPolicy(
      backend,
      emb,
      dt=env.device_layer.control_timestep,
      speed_scale=speed_scale,
      max_speed_scale=5.0,
  )
  return env, backend, policy


def _run_interactive_color_sort(emb: embodiment.Embodiment) -> None:
  """Runs repeatable color-sort episodes controlled by the viewer panel."""
  controls = _SortControlPanel(int(_PLAYBACK_SPEED.value))
  rng = np.random.default_rng()
  num_cubes, playback_speed = controls.configuration()
  env, backend, policy = _create_sort_session(
      emb, num_cubes, playback_speed, rng
  )
  ts = env.reset()
  policy.reset(ts.observation)
  last_obs = ts.observation
  controls.set_running(True)
  viewer = Viewer(env, is_real=False, emb=emb, control_panel=controls)
  successes = 0
  try:
    viewer.sync(ts.observation)
    while viewer.running:
      request = controls.take_run_request()
      if request is not None:
        new_env, new_backend, new_policy = _create_sort_session(
            emb, request.num_cubes, request.playback_speed, rng
        )
        ts = new_env.reset()
        new_policy.reset(ts.observation)
        viewer.replace_env(new_env)
        viewer.sync(ts.observation)
        env.close()
        env, backend, policy = new_env, new_backend, new_policy
        controls.set_running(True)
        last_obs = ts.observation

      if not controls.is_running():
        if last_obs is not None:
          viewer.sync(last_obs)
        time.sleep(0.02)
        continue

      num_cubes, playback_speed = controls.configuration()
      success, steps, idle_steps = False, 0, 0
      sync_stride = max(1, playback_speed)
      while not ts.last() and viewer.running:
        if controls.is_paused():
          viewer.sync(ts.observation)
          time.sleep(0.02)
          continue
        t0 = time.perf_counter()
        action = policy.step(ts.observation, success)
        ts = env.step({"action": action})
        steps += 1
        success |= _reward(ts) >= 1.0
        idle_steps = idle_steps + 1 if policy.idle and backend.exhausted else 0
        last_obs = ts.observation
        if (not policy.executor.busy and success) or idle_steps > 100:
          break
        if viewer.running and (
            steps % sync_stride == 0 or success or ts.last()
        ):
          viewer.sync(ts.observation)
        frame_secs = policy.executor.dt / playback_speed
        time.sleep(max(0.0, frame_secs - (time.perf_counter() - t0)))

      policy.finish(ts.observation, success)
      successes += int(success)
      print(
          f"color_sort: success={success} cubes={num_cubes} turns="
          f"{backend.turn} steps={steps} ({successes} successful runs)",
          flush=True,
      )
      controls.complete(num_cubes, success)
      last_obs = ts.observation
  finally:
    viewer.close()
    env.close()


def main(argv):
  del argv
  is_real = _MODE.value == "real"
  task: agentic_task.Task | None = (
      None if is_real else agentic_task.TASKS[_TASK.value]
  )
  if _TASK_PROMPT.value:
    prompt = _TASK_PROMPT.value
  elif not is_real and task is not None:
    prompt = task.prompt
  else:
    prompt = "Manipulate tabletop objects as requested."
  bridge_dir = _BRIDGE_DIR.value or agent.default_bridge_dir()
  emb = embodiment.get(_ROBOT.value)

  if (
      _VIEWER.value
      and not is_real
      and _AGENT.value == "oracle"
      and _TASK.value == "color_sort"
      and not _VIDEO.value
  ):
    _run_interactive_color_sort(emb)
    return

  if is_real:
    env = agentic_env.create_real_env(
        robot=emb.name, episode_length_secs=_EPISODE_LENGTH_SECS.value
    )
  else:
    assert task is not None
    env = agentic_env.create_sim_env(
        task=task.name,
        robot=emb.name,
        episode_length_secs=_EPISODE_LENGTH_SECS.value,
        enable_wrist_camera=(_AGENT.value != "oracle" or bool(_VIDEO.value)),
    )

  max_turns = _MAX_TURNS.value
  backend: agent.OracleBackend | agent.BridgeBackend | agent.CLIBackend
  if _AGENT.value == "oracle":
    if is_real:
      raise ValueError(
          "--agent=oracle needs simulator state; use bridge or cli."
      )
    assert task is not None
    default_max_turns = (
        _color_sort_max_turns(
            sum(obj.name.startswith("cube_") for obj in task.objects)
        )
        if task.name == "color_sort"
        else 3
    )
    backend = agent.OracleBackend(
        env, task, max_turns=max_turns or default_max_turns
    )
  elif _AGENT.value == "bridge":
    backend = agent.BridgeBackend(
        prompt, bridge_dir, _HTTP_PORT.value, emb, max_turns=max_turns
    )
    print(f"Bridge: http://127.0.0.1:{backend.http_port}  files: {bridge_dir}")
  else:
    backend = agent.CLIBackend(
        prompt,
        bridge_dir,
        _CLI_CMD.value,
        str(_PROMPT_FILE),
        emb,
        max_turns=max_turns or 20,
    )

  speed_scale = (
      _SPEED_SCALE.value
      if _SPEED_SCALE.value > 0
      else (0.35 if is_real else 1.0)
  )
  playback_speed = float(_PLAYBACK_SPEED.value)
  if _VIEWER.value and not is_real:
    speed_scale = min(speed_scale * min(playback_speed, 5.0), 5.0)
  policy = agent.AgentPolicy(
      backend,
      emb,
      dt=env.device_layer.control_timestep,
      speed_scale=speed_scale,
      max_speed_scale=5.0 if not is_real else 2.0,
  )
  ts = env.reset()
  viewer = Viewer(env, is_real, emb) if _VIEWER.value else None
  recorder = (
      agent.VideoRecorder(env, _VIDEO.value, emb, task_name=task.name)
      if _VIDEO.value and not is_real and task is not None
      else None
  )
  pace = viewer is not None and not is_real
  sync_stride = max(1, int(playback_speed)) if pace else 1
  successes = 0
  try:
    for ep in range(1, _EPISODES.value + 1):
      if ep > 1:
        ts = env.reset()
      policy.reset(ts.observation)
      if viewer is not None:
        viewer.sync(ts.observation)
      success, steps, idle_steps = False, 0, 0
      if recorder is not None:
        recorder.record(ts.observation, policy, steps, success)
      is_bridge = (
          isinstance(backend, agent.BridgeBackend)
          and not isinstance(backend, agent.CLIBackend)
          and backend.http_port > 0
      )
      while not ts.last() and (viewer is None or viewer.running):
        if is_bridge:
          if backend.consume_reset_request():  # pyrefly: ignore[missing-attribute]
            break
          if policy.idle and not backend.has_pending_plan():  # pyrefly: ignore[missing-attribute]
            if backend.exhausted or (not is_bridge and success):
              break
            if not is_real:
              if viewer is not None:
                viewer.sync(ts.observation)
              time.sleep(0.02)
              continue
        t0 = time.perf_counter()
        action = policy.step(ts.observation, success)
        ts = env.step({"action": action})
        steps += 1
        success = (
            _reward(ts) >= 1.0 if is_bridge else (success or _reward(ts) >= 1.0)
        )
        idle_steps = (
            idle_steps + 1 if (policy.idle and backend.exhausted) else 0
        )
        if (
            not is_bridge and not policy.executor.busy and success
        ) or idle_steps > 100:
          break
        # Full rate while a plan executes, ~1 fps while waiting on the agent.
        stride = 2 if policy.executor.busy else 50
        if recorder is not None and (steps % stride == 0 or ts.last()):
          recorder.record(ts.observation, policy, steps, success)
        if viewer is not None and (
            steps % sync_stride == 0 or success or ts.last()
        ):
          viewer.sync(ts.observation)
        if pace:
          frame_secs = policy.executor.dt / playback_speed
          time.sleep(max(0.0, frame_secs - (time.perf_counter() - t0)))
      policy.finish(ts.observation, success)
      successes += success
      print(
          f"episode {ep}: success={success} turns={backend.turn}"
          f" steps={steps} ({successes}/{ep})",
          flush=True,
      )
      if viewer is not None and not viewer.running:
        break
  finally:
    if recorder is not None:
      recorder.close()
    if isinstance(backend, agent.BridgeBackend):
      backend.close()
    if viewer is not None:
      viewer.close()
    env.close()


if __name__ == "__main__":
  flags.FLAGS.append_flag_values(_FLAGS)
  app.run(main)
