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

"""Tests for tabletop_v0 runner startup."""

from unittest import mock

from absl.testing import absltest
import mujoco
from mujoco_playground.tasks.agentic.tabletop_v0 import embodiment
from mujoco_playground.tasks.agentic.tabletop_v0 import run


class InteractiveColorSortStartupTest(absltest.TestCase):

  def test_color_sort_turn_budget_allows_three_attempts_per_cube(self):
    self.assertEqual(run._color_sort_max_turns(1), 20)
    self.assertEqual(run._color_sort_max_turns(10), 35)
    self.assertEqual(run._color_sort_max_turns(24), 77)

  def test_viewer_starts_with_reset_state(self):
    events = []
    observation = object()

    class FakeEnv:

      def reset(self):
        events.append("reset")
        return mock.Mock(observation=observation)

      def close(self):
        events.append("env.close")

    class FakePolicy:

      def reset(self, obs):
        self.assert_observation(obs)

      def assert_observation(self, obs):
        if obs is not observation:
          raise AssertionError("policy reset with unexpected observation")
        events.append("policy.reset")

    class FakeViewer:
      running = False

      def sync(self, obs):
        if obs is not observation:
          raise AssertionError("viewer synced with unexpected observation")
        events.append("viewer.sync")

      def close(self):
        events.append("viewer.close")

    env = FakeEnv()
    policy = FakePolicy()
    controls = mock.Mock()
    controls.configuration.return_value = (10, 1)

    def create_viewer(*args, **kwargs):
      del args, kwargs
      events.append("viewer.create")
      if events[0] != "reset":
        raise AssertionError("viewer created before environment reset")
      return FakeViewer()

    with (
        mock.patch.object(run, "_PLAYBACK_SPEED", mock.Mock(value=1)),
        mock.patch.object(run, "_SortControlPanel", return_value=controls),
        mock.patch.object(
            run, "_create_sort_session", return_value=(env, mock.Mock(), policy)
        ),
        mock.patch.object(run, "Viewer", side_effect=create_viewer),
    ):
      run._run_interactive_color_sort(embodiment.get("so101"))

    self.assertEqual(
        events,
        [
            "reset",
            "policy.reset",
            "viewer.create",
            "viewer.sync",
            "viewer.close",
            "env.close",
        ],
    )

  def test_color_sort_viewer_shows_hidden_cube_group(self):
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom type='plane' size='1 1 0.1'/>"
        "</worldbody></mujoco>"
    )
    env = mock.Mock()
    env.device_layer.sim.mj_model = model
    env.device_layer.sim.mj_data = mujoco.MjData(model)
    viewer_handle = mock.Mock()

    for control_panel in (None, mock.Mock()):
      with mock.patch.object(
          run.launch_web, "launch", return_value=viewer_handle
      ) as launch:
        run.Viewer(
            env,
            is_real=False,
            emb=embodiment.get("so101"),
            control_panel=control_panel,
        )

      plugins = launch.call_args.kwargs["plugins"]
      visibility_plugin = next(
          item for item in plugins if isinstance(item, run._SortCubeVisibility)
      )
      vis_options = mujoco.MjvOption()
      visibility_plugin.viewer = mock.Mock(vis_options=vis_options)
      visibility_plugin._on_viewer_init(mock.Mock())
      self.assertEqual(vis_options.geomgroup[5], 1)


if __name__ == "__main__":
  absltest.main()
