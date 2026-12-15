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

"""Color perception from the fixed overhead tabletop camera."""

from collections.abc import Mapping
from collections.abc import Sequence

from absl import logging
import numpy as np
import torch

CAMERA_NAME = "sorting_overhead"
CAMERA_SIZE = (640, 480)
CAMERA_POSITION = (0.23, 0.0, 1.8)
CAMERA_FOVY_DEGREES = 30.0
_PATCH_RADIUS = 5
_MIN_COLOR_PIXELS = 8
_MIN_COLOR_FRACTION = 0.55
_MIN_SATURATION = 0.25
_MIN_VALUE = 0.08


class ColorRecognitionError(ValueError):
  """Raised when an image patch does not contain a confidently colored cube."""


def classify_rgb_color(rgb: Sequence[float]) -> str:
  """Classifies one RGB sample using the task's configured color thresholds."""
  if len(rgb) < 3:
    raise ValueError("RGB samples must contain at least three channels.")
  r, g, b = (float(channel) for channel in rgb[:3])
  channels = {"red": r, "green": g, "blue": b}
  color = max(channels, key=lambda channel: channels[channel])
  other_channels = [value for key, value in channels.items() if key != color]
  if channels[color] > 1.05 * max(other_channels):
    return color
  raise ValueError(f"Unsupported RGB sample: {tuple(rgb[:3])}")


def _project_world_to_image(
    x: float, y: float, z: float, *, width: int, height: int
) -> tuple[int, int]:
  camera_x, camera_y, camera_z = CAMERA_POSITION
  depth = camera_z - z
  if depth <= 0:
    raise ValueError("Object position must be below the sorting camera.")
  view_height = 2 * depth * np.tan(np.deg2rad(CAMERA_FOVY_DEGREES) / 2)
  view_width = view_height * width / height
  u = width / 2 + (x - camera_x) * width / view_width
  v = height / 2 - (y - camera_y) * height / view_height
  return int(round(u)), int(round(v))


def _classify_patch(image: np.ndarray, u: int, v: int, name: str) -> str:
  height, width = image.shape[:2]
  x0, x1 = max(0, u - _PATCH_RADIUS), min(width, u + _PATCH_RADIUS + 1)
  y0, y1 = max(0, v - _PATCH_RADIUS), min(height, v + _PATCH_RADIUS + 1)
  if x0 >= x1 or y0 >= y1:
    raise ValueError(f"{name} projects outside the sorting camera image.")
  pixels = image[y0:y1, x0:x1, :3].astype(np.float32)
  if pixels.max() > 1.0:
    pixels /= 255.0
  red, green, blue = (pixels[..., channel] for channel in range(3))
  maximum = pixels.max(axis=-1)
  minimum = pixels.min(axis=-1)
  delta = maximum - minimum
  hue = np.zeros_like(maximum)
  chromatic = delta > 1e-6
  red_max = chromatic & (maximum == red)
  green_max = chromatic & (maximum == green)
  blue_max = chromatic & (maximum == blue)
  hue[red_max] = ((green[red_max] - blue[red_max]) / delta[red_max]) % 6
  hue[green_max] = (blue[green_max] - red[green_max]) / delta[green_max] + 2
  hue[blue_max] = (red[blue_max] - green[blue_max]) / delta[blue_max] + 4
  hue *= 60
  saturation = np.divide(
      delta, maximum, out=np.zeros_like(delta), where=maximum > 1e-6
  )
  colored = (saturation >= _MIN_SATURATION) & (maximum >= _MIN_VALUE)
  masks = {
      "red": colored & ((hue <= 20) | (hue >= 340)),
      "green": colored & (hue >= 80) & (hue <= 165),
      "blue": colored & (hue >= 170) & (hue <= 280),
  }
  counts = {color: int(mask.sum()) for color, mask in masks.items()}
  color = max(counts, key=lambda candidate: counts[candidate])
  visible_pixels = sum(counts.values())
  if (
      counts[color] < _MIN_COLOR_PIXELS
      or counts[color] / visible_pixels < _MIN_COLOR_FRACTION
  ):
    raise ColorRecognitionError(
        f"Could not confidently recognize {name} in the overhead image."
    )
  return color


def classify_sorting_colors(
    rgb: torch.Tensor | np.ndarray,
    poses: Mapping[str, np.ndarray],
    *,
    fallback_colors: Mapping[str, str] | None = None,
) -> dict[str, str]:
  """Classifies cubes from camera pixels, optionally falling back by name."""
  if isinstance(rgb, torch.Tensor):
    rgb = rgb.detach().cpu().numpy()
  image = np.asarray(rgb)
  if image.ndim == 4:
    image = image[0]
  if image.ndim != 3 or image.shape[-1] < 3:
    raise ValueError(f"Expected an RGB image, got shape {image.shape}.")
  height, width = image.shape[:2]
  colors = {}
  for name, pose in poses.items():
    if not name.startswith("cube_"):
      continue
    u, v = _project_world_to_image(
        float(pose[0]),
        float(pose[1]),
        float(pose[2]),
        width=width,
        height=height,
    )
    try:
      colors[name] = _classify_patch(image, u, v, name)
    except ColorRecognitionError:
      if fallback_colors is None or name not in fallback_colors:
        raise
      colors[name] = fallback_colors[name]
      logging.warning(
          "Could not recognize %s in the overhead image; using its known "
          "simulation color.",
          name,
      )
  if not colors:
    raise ValueError("No cubes were visible to the sorting camera.")
  return colors
