"""Focused tests for sampled BGR comparison and stream validation."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from sim import analyze_color_samples as analysis


class FakeCapture:
  def __init__(self, frames):
    self.frames = iter(frames)
    self.released = False

  def isOpened(self):
    return True

  def read(self):
    frame = next(self.frames, None)
    return (frame is not None, frame)

  def release(self):
    self.released = True


class ColorAnalysisTests(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.path = Path(self.temp.name)
    self.samples = self.path / "color_samples"
    self.samples.mkdir()
    self.metadata = {"status": "complete", "streams_aligned": True, "fps": 2, "frame_count": 3,
                     "color_sampling": {"interval": 2, "max_per_view": 2}}
    self.frames = [np.full((2, 2, 3), [10 + i, 20 + i, 30 + i], dtype=np.uint8) for i in range(3)]
    self.entries = []
    self.captures = []
    (self.path / "video.hevc").write_bytes(b"video bytes")
    (self.path / "video_left.hevc").write_bytes(b"left")
    (self.path / "video_right.hevc").write_bytes(b"right video")
    for view in analysis.VIDEOS:
      self.add_sample(2, view)
      self.add_sample(0, view)
    self.save_state([100, 101, 102])
    self.save_metadata()
    self.save_manifest()

  def add_sample(self, index, view="front"):
    filename = f"{view}_{index:06d}.npy"
    np.save(self.samples / filename, self.frames[index])
    self.entries.append({"view": view, "frame_index": index, "carla_frame_id": 100 + index,
                         "sensor_timestamp": index / 2, "filename": filename})

  def save_metadata(self):
    (self.path / "metadata.json").write_text(json.dumps(self.metadata))

  def save_manifest(self):
    (self.samples / "manifest.json").write_text(json.dumps({"samples": self.entries}))

  def save_state(self, frame_ids):
    with h5py.File(self.path / "state.h5", "w") as state:
      state.create_dataset("frame_id", data=np.array(frame_ids, dtype=np.uint64))
      state.create_dataset("timestamp", data=[1000.0 + i / 2 for i in range(len(frame_ids))])

  def decoder(self, path):
    capture = FakeCapture(self.frames)
    self.captures.append(capture)
    return capture

  def test_sequential_order_lossless_metrics_size_and_report(self):
    result = analysis.analyze(self.path, self.decoder)
    stream = result["front"]
    self.assertEqual(stream["size_bytes"], 11)
    self.assertEqual(stream["duration_s"], 1.5)
    self.assertEqual([x["sample"]["frame_index"] for x in stream["comparisons"]], [0, 2])
    metrics = stream["comparisons"][0]["metrics"]
    self.assertEqual(metrics["signed_mean_error"], [0, 0, 0])
    self.assertEqual(metrics["mae"], [0, 0, 0])
    self.assertEqual(metrics["worst_abs_error"], [0, 0, 0])
    self.assertEqual(metrics["psnr_db"], [float("inf")] * 3)
    self.assertEqual(metrics["raw"]["mean"], [10, 20, 30])
    self.assertTrue(self.captures[0].released)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      analysis.print_report(result)
    self.assertIn("11 bytes", out.getvalue())
    self.assertIn("30 MB soft goal: within", out.getvalue())
    self.assertIn("p95-p05", out.getvalue())

  def test_signed_error_and_percentiles(self):
    raw = np.array([[[10, 20, 30], [20, 40, 60]]], dtype=np.uint8)
    decoded = np.array([[[12, 17, 30], [22, 37, 60]]], dtype=np.uint8)
    metrics = analysis.color_stats(raw, decoded)
    self.assertEqual(metrics["signed_mean_error"], [2, -3, 0])
    self.assertEqual(metrics["mae"], [2, 3, 0])
    self.assertEqual(metrics["worst_abs_error"], [2, 3, 0])
    self.assertAlmostEqual(metrics["psnr_db"][0], 42.1102036954)
    self.assertEqual(metrics["raw"]["p05"], [10.5, 21, 31.5])

  def test_each_stream_has_own_decoder_and_size(self):
    result = analysis.analyze(self.path, self.decoder)
    self.assertEqual([result[v]["size_bytes"] for v in ("front", "left", "right")], [11, 4, 11])
    self.assertEqual(result["left"]["comparisons"][0]["sample"]["frame_index"], 0)
    self.assertEqual(len(self.captures), 3)
    self.assertTrue(all(c.released for c in self.captures))

  def test_invalid_metadata_and_manifest(self):
    for field, value in (("status", "failed"), ("streams_aligned", False), ("fps", 0), ("frame_count", 0)):
      original = self.metadata[field]
      self.metadata[field] = value
      self.save_metadata()
      with self.subTest(field=field), self.assertRaises(ValueError):
        analysis.analyze(self.path, self.decoder)
      self.metadata[field] = original
    self.save_metadata()
    for field, value in (("frame_index", 3), ("frame_index", -1), ("sensor_timestamp", None),
                         ("filename", "../bad.npy"), ("view", "back")):
      original = self.entries[0][field]
      self.entries[0][field] = value
      self.save_manifest()
      with self.subTest(field=field, value=value), self.assertRaises(ValueError):
        analysis.analyze(self.path, self.decoder)
      self.entries[0][field] = original
    del self.entries[0]["carla_frame_id"]
    self.save_manifest()
    with self.assertRaisesRegex(ValueError, "Incomplete"):
      analysis.analyze(self.path, self.decoder)

  def test_truncated_stream_and_shape_mismatch(self):
    with self.assertRaisesRegex(ValueError, "decoded 2 frames"):
      analysis.analyze(self.path, lambda _: FakeCapture(self.frames[:2]))
    np.save(self.samples / self.entries[1]["filename"], np.zeros((1, 1, 3), dtype=np.uint8))
    with self.assertRaisesRegex(ValueError, "mismatch"):
      analysis.analyze(self.path, self.decoder)

  def test_sampling_settings_and_incomplete_schedule(self):
    for settings in (None, {"interval": 0, "max_per_view": 2},
                     {"interval": 2, "max_per_view": 0}, {"interval": 1, "max_per_view": 2},
                     {"interval": 2, "max_per_view": 1}):
      self.metadata["color_sampling"] = settings
      self.save_metadata()
      with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, "color_sampling"):
        analysis.analyze(self.path, self.decoder)
    self.metadata["color_sampling"] = {"interval": 2, "max_per_view": 2}
    self.save_metadata()
    self.entries.pop()
    self.save_manifest()
    with self.assertRaisesRegex(ValueError, "indexes for right"):
      analysis.analyze(self.path, self.decoder)

  def test_stale_samples_and_cross_view_frame_id(self):
    self.entries[0]["carla_frame_id"] = 999
    self.save_manifest()
    with self.assertRaisesRegex(ValueError, "frame ID mismatch"):
      analysis.analyze(self.path, self.decoder)
    self.entries[0]["carla_frame_id"] = 102
    for entry in self.entries:
      entry["carla_frame_id"] += 1000
    self.save_manifest()
    with self.assertRaisesRegex(ValueError, "frame ID mismatch"):
      analysis.analyze(self.path, self.decoder)

  def test_cross_view_timestamp_tolerance(self):
    self.entries[2]["sensor_timestamp"] += 0.001
    self.save_manifest()
    analysis.analyze(self.path, self.decoder)
    self.entries[2]["sensor_timestamp"] += 0.5
    self.save_manifest()
    with self.assertRaisesRegex(ValueError, "timestamps disagree"):
      analysis.analyze(self.path, self.decoder)

  def test_duplicate_and_misnamed_samples(self):
    self.entries.append(self.entries[0].copy())
    self.save_manifest()
    with self.assertRaisesRegex(ValueError, "duplicate frame index"):
      analysis.analyze(self.path, self.decoder)
    self.entries.pop()
    self.entries[2]["filename"] = self.entries[0]["filename"]
    self.save_manifest()
    with self.assertRaisesRegex(ValueError, "duplicate sample filename"):
      analysis.analyze(self.path, self.decoder)
    self.entries[2]["filename"] = "left_000000.npy"
    self.save_manifest()
    with self.assertRaisesRegex(ValueError, "filename does not match"):
      analysis.analyze(self.path, self.decoder)

  def test_missing_video_or_invalid_state(self):
    (self.path / "video_right.hevc").unlink()
    with self.assertRaisesRegex(ValueError, "Missing video"):
      analysis.analyze(self.path, self.decoder)
    (self.path / "video_right.hevc").touch()
    self.save_state([100, 101])
    with self.assertRaisesRegex(ValueError, "frame_count"):
      analysis.analyze(self.path, self.decoder)
    (self.path / "state.h5").unlink()
    with self.assertRaisesRegex(ValueError, "Cannot read state.h5"):
      analysis.analyze(self.path, self.decoder)

  def test_cli_environment_and_explicit_path(self):
    with patch.dict("os.environ", {"DATA_PATH": str(self.path)}), patch.object(analysis, "analyze", return_value={}) as analyze, contextlib.redirect_stdout(io.StringIO()):
      analysis.main([])
      analysis.main(["override"])
    self.assertEqual([call.args[0] for call in analyze.call_args_list], [str(self.path), "override"])


if __name__ == "__main__":
  unittest.main()
