"""Headless replay view and resource lifecycle tests."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent
helpers = types.ModuleType("helpers")
helpers.DEFAULT_CAMERA_CALIBRATION = {}
helpers.DEFAULT_LOOKAHEAD = 10
helpers.DISPLAY_3D_W = 100
helpers.DISPLAY_3D_H = 100
helpers.normalize_poses = lambda poses: (poses, poses, 1.0)
helpers.colorize_segmentation = lambda labels: np.repeat(labels[..., None], 3, axis=2)
helpers.DESIRE = {0: "none"}
spec = importlib.util.spec_from_file_location("replay_under_test", ROOT / "sim/replay.py")
replay = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"helpers": helpers, "display3d": types.SimpleNamespace(Display3D=MagicMock())}):
  spec.loader.exec_module(replay)


class Capture:
  def __init__(self, values, count=None, opened=True):
    self.values = list(values)
    self.count = len(values) if count is None else count
    self.opened = opened
    self.released = False

  def isOpened(self):
    return self.opened

  def get(self, prop):
    return self.count

  def read(self):
    if not self.values:
      return False, None
    return True, np.full((32, 32, 3), self.values.pop(0), dtype=np.uint8)

  def release(self):
    self.released = True


def arrays(count=2, sides=True):
  result = {name: np.zeros((count, 6)) for name in ("poses", "imu", "gnss")}
  result.update({name: np.zeros(count) for name in ("desires", "steering_angles", "throttles", "speeds")})
  result.update(predicted_poses=None, segmentation=np.full((count, 32, 32), 20, dtype=np.uint8))
  result["side_views"] = ({side: (Path(side), np.full((count, 32, 32), value, dtype=np.uint8))
                           for side, value in (("left", 10), ("right", 30))} if sides else {})
  return result


class ReplayViewsTests(unittest.TestCase):
  def run_replay(self, data, captures, render="1"):
    shown = []
    with patch.dict(os.environ, {"RENDER_2D": render, "RENDER_3D": "0"}, clear=True), \
         patch.object(replay.cv2, "VideoCapture", side_effect=lambda path: captures[Path(path).name]), \
         patch.object(replay.cv2, "imshow", side_effect=lambda name, frame: shown.append((name, frame.copy()))), \
         patch.object(replay.cv2, "putText"), patch.object(replay.cv2, "waitKey", return_value=-1), \
         patch.object(replay.cv2, "destroyAllWindows"), patch.object(replay, "print_frame_data"), \
         patch.object(replay, "annotate_frame", side_effect=lambda frame, *args: frame), \
         patch.object(replay, "project_path_to_image", return_value=np.zeros((0, 2), dtype=np.int32)):
      replay._run_replay(Path("front"), data)
    return shown

  def test_grid_order_and_frame_pairing(self):
    caps = {name: Capture(values) for name, values in (("left", [1, 2]), ("front", [3, 4]), ("right", [5, 6]))}
    data = arrays()
    data["segmentation"][1] = 21
    shown = self.run_replay(data, caps)
    self.assertEqual(len(shown), 2)
    self.assertEqual(shown[0][0], "CARLA Replay")
    for i, (_, grid) in enumerate(shown):
      self.assertEqual(grid.shape, (64, 96, 3))
      self.assertEqual([int(grid[0, x, 0]) for x in (0, 32, 64)], [1+i, 3+i, 5+i])
      self.assertEqual([int(grid[32, x, 0]) for x in (0, 32, 64)], [10, 20+i, 30])
    self.assertTrue(all(c.released for c in caps.values()))

  def test_front_only_and_render_disabled(self):
    caps = {"front": Capture([3, 4])}
    grid = self.run_replay(arrays(sides=False), caps)[0][1]
    self.assertEqual([int(grid[0, x, 0]) for x in (0, 32, 64)], [0, 3, 0])
    self.assertEqual([int(grid[32, x, 0]) for x in (0, 32, 64)], [0, 20, 0])
    self.assertEqual(self.run_replay(arrays(sides=False), {"front": Capture([3, 4])}, "0"), [])

  def test_incomplete_video_and_open_failure_release_all(self):
    for side in (Capture([5], count=0), Capture([], opened=False), Capture([5, 6, 7], count=0)):
      caps = {"front": Capture([3, 4]), "left": Capture([1, 2]), "right": side}
      with self.subTest(side=side), self.assertRaises((ValueError, RuntimeError)):
        self.run_replay(arrays(), caps)
      self.assertTrue(all(c.released for c in caps.values()))

  def test_mismatched_label_count_rejected(self):
    data = arrays()
    data["side_views"]["right"] = (Path("right"), np.zeros((1, 32, 32), np.uint8))
    caps = {"front": Capture([1, 2]), "left": Capture([1, 2])}
    with self.assertRaisesRegex(ValueError, "Segmentation frame count mismatch"):
      self.run_replay(data, caps)
    self.assertTrue(all(c.released for c in caps.values()))

  def test_multiview_required_arrays_must_match_both_directions(self):
    for count in (1, 3):
      data = arrays()
      data["speeds"] = np.zeros(count)
      caps = {name: Capture([1, 2]) for name in ("front", "left", "right")}
      with self.subTest(count=count), self.assertRaisesRegex(ValueError, "Frame count mismatch for speeds"):
        self.run_replay(data, caps)
      self.assertTrue(all(c.released for c in caps.values()))

  def test_legacy_unequal_lengths_truncate_with_warning(self):
    data = arrays(count=3, sides=False)
    data["speeds"] = np.zeros(2)
    with self.assertWarnsRegex(RuntimeWarning, "truncating to 2"):
      shown = self.run_replay(data, {"front": Capture([1, 2, 3])})
    self.assertEqual(len(shown), 2)
    with self.assertWarnsRegex(RuntimeWarning, "video ended at frame 1"):
      shown = self.run_replay(arrays(sides=False), {"front": Capture([1], count=0)})
    self.assertEqual(len(shown), 1)

  def test_metadata_count_checked_against_labels_and_arrays(self):
    for mismatch in ("metadata", "poses"):
      data = arrays()
      data["recording_metadata"] = {"status": "complete", "streams_aligned": True, "frame_count": 2}
      if mismatch == "metadata":
        data["recording_metadata"]["frame_count"] = 3
      else:
        data["poses"] = np.zeros((3, 6))
      caps = {name: Capture([1, 2]) for name in ("front", "left", "right")}
      with self.subTest(mismatch=mismatch), self.assertRaisesRegex(ValueError, "frame_count|Frame count mismatch"):
        self.run_replay(data, caps)

  def test_metadata_status_and_alignment_validated_by_main(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp)
      (path / "video.hevc").touch()
      for metadata in ({"status": "failed", "streams_aligned": False, "frame_count": 2},
                       {"status": "interrupted", "streams_aligned": False, "frame_count": 2},
                       {"status": "complete", "streams_aligned": False, "frame_count": 2},
                       {"status": "complete", "streams_aligned": True, "frame_count": True}):
        (path / "metadata.json").write_text(json.dumps(metadata))
        with self.subTest(metadata=metadata), patch.object(replay, "resolve_data_path", return_value=path), \
             patch.object(replay, "load_dataset") as load, self.assertRaises(ValueError):
          replay.main()
        load.assert_not_called()
      metadata = {"status": "complete", "streams_aligned": True, "frame_count": 2}
      (path / "metadata.json").write_text(json.dumps(metadata))
      front = MagicMock()
      with patch.object(replay, "resolve_data_path", return_value=path), \
           patch.object(replay, "load_dataset", return_value={"segmentation_file": front}), \
           patch.object(replay, "_run_replay") as run:
        replay.main()
      self.assertEqual(run.call_args.args[1]["recording_metadata"], metadata)
      front.close.assert_called_once()

  def test_large_grid_is_bounded_and_labels_use_nearest_neighbor(self):
    frames = {"front": np.zeros((900, 1200, 3), np.uint8)}
    labels = np.zeros((900, 1200), np.uint8)
    labels[:, 600:] = 200
    with patch.object(replay.cv2, "putText"):
      grid = replay.make_view_grid(frames, {"front": labels})
    self.assertLessEqual(grid.shape[1], 1440)
    self.assertLessEqual(grid.shape[0], 810)
    panel_width = grid.shape[1] // 3
    front_labels = grid[grid.shape[0] // 2:, panel_width:2 * panel_width]
    self.assertEqual(set(np.unique(front_labels)), {0, 200})

  def test_3d_only_and_render_failure_cleanup(self):
    display = MagicMock()
    cap = Capture([1, 2])
    with patch.dict(os.environ, {"RENDER_2D": "0", "RENDER_3D": "1"}, clear=True), \
         patch.object(replay.cv2, "VideoCapture", return_value=cap), \
         patch.object(replay.cv2, "imshow") as imshow, \
         patch.object(replay, "Display3D", return_value=display), \
         patch.object(replay, "print_frame_data"):
      replay._run_replay(Path("front"), arrays(sides=False))
    self.assertEqual(display.draw.call_count, 2)
    display.close.assert_called_once()
    imshow.assert_not_called()
    self.assertTrue(cap.released)

    cap = Capture([1, 2])
    display = MagicMock()
    display.draw.side_effect = RuntimeError("display failed")
    with patch.dict(os.environ, {"RENDER_2D": "0", "RENDER_3D": "1"}, clear=True), \
         patch.object(replay.cv2, "VideoCapture", return_value=cap), \
         patch.object(replay, "Display3D", return_value=display), \
         patch.object(replay, "print_frame_data"), self.assertRaisesRegex(RuntimeError, "display failed"):
      replay._run_replay(Path("front"), arrays(sides=False))
    self.assertTrue(cap.released)
    display.close.assert_called_once()

  def test_main_rejects_partial_sides_and_closes_front_h5(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp)
      (path / "video.hevc").touch()
      (path / "video_left.hevc").touch()
      front = MagicMock()
      with patch.object(replay, "resolve_data_path", return_value=path), \
           patch.object(replay, "load_dataset", return_value={"segmentation_file": front}), \
           self.assertRaisesRegex(ValueError, "Incomplete side"):
        replay.main()
      front.close.assert_called_once()

  def test_side_h5_failure_closes_open_files(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp)
      for name in ("video.hevc", "video_left.hevc", "video_right.hevc"):
        (path / name).touch()
      for side in ("left", "right"):
        with h5py.File(path / f"segmentation_{side}.h5", "w") as f:
          if side == "left":
            f.create_dataset("labels", data=np.zeros((1, 2, 2), np.uint8))
      front = MagicMock()
      opened = []
      real_file = h5py.File
      def open_file(*args, **kwargs):
        f = real_file(*args, **kwargs)
        opened.append(f)
        return f
      with patch.object(replay, "resolve_data_path", return_value=path), \
           patch.object(replay, "load_dataset", return_value={"segmentation_file": front}), \
           patch.object(replay.h5py, "File", side_effect=open_file), self.assertRaises(KeyError):
        replay.main()
      front.close.assert_called_once()
      self.assertEqual(len(opened), 2)
      self.assertTrue(all(not f.id.valid for f in opened))


if __name__ == "__main__":
  unittest.main()
