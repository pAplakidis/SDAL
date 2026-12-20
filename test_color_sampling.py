"""Raw color sampling tests with synthetic CARLA sensors and writers."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import test_carla_collection as fixtures


class ColorSamplingTests(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.path = Path(self.tmp.name)
    with patch.dict("os.environ", {"COLOR_SAMPLE_INTERVAL": "0", "COLOR_SAMPLE_MAX": "6"}):
      self.c = fixtures.load_collector(self.path)

  def run_loop(self, sampler=None):
    fixture = fixtures.CollectorTests()
    fixture.path, fixture.c = self.path, self.c
    original = self.c.mainloop
    def run(*args):
      if sampler is not None:
        args[-1]["color_sampler"] = sampler
      return original(*args)
    with patch.object(self.c, "mainloop", side_effect=run):
      return fixture.run_loop()

  def test_sampled_bytes_match_writer_inputs_for_each_view(self):
    directory = self.path / "color_samples"
    directory.mkdir()
    sampler = self.c.ColorSampler(str(directory), 1, 1)
    progress, writers = self.run_loop(sampler)
    self.assertEqual(progress["frame_count"], 2)
    entries = json.loads((directory / "manifest.json").read_text())["samples"]
    self.assertEqual(len(entries), 3)
    self.assertEqual({entry["view"] for entry in entries}, {"front", "left", "right"})
    for entry in entries:
      self.assertEqual(entry["frame_index"], 0)
      self.assertEqual(entry["carla_frame_id"], 10)
      self.assertEqual(entry["sensor_timestamp"], 0.5)
      expected = writers[entry["view"]].write.call_args_list[0].args[0]
      actual = np.load(directory / entry["filename"], allow_pickle=False)
      self.assertEqual(actual.dtype, np.uint8)
      np.testing.assert_array_equal(actual, expected)
      self.assertEqual(actual.tobytes(), expected.tobytes())
      self.assertEqual(writers[entry["view"]].write.call_count, 2)

  def test_interval_and_bound(self):
    directory = self.path / "color_samples"
    directory.mkdir()
    sampler = self.c.ColorSampler(str(directory), 2, 2)
    frame = np.array([[[1, 2, 3]]], dtype=np.uint8)
    for index in range(7):
      for view in ("front", "left", "right"):
        sampler.save(view, index, fixtures.NS(frame=100 + index, timestamp=index / 20), frame)
    entries = json.loads((directory / "manifest.json").read_text())["samples"]
    for view in ("front", "left", "right"):
      self.assertEqual([x["frame_index"] for x in entries if x["view"] == view], [0, 2])
    self.assertEqual(len(list(directory.glob("*.npy"))), 6)

  def test_disabled_has_no_samples_and_metadata_records_settings(self):
    self.run_loop()
    self.assertFalse((self.path / "color_samples").exists())
    with tempfile.TemporaryDirectory() as output:
      self.c.OUT_PATH = output
      self.c.init_carla = MagicMock(side_effect=RuntimeError("offline"))
      with self.assertRaisesRegex(RuntimeError, "offline"):
        self.c.carla_main()
      metadata = json.loads((Path(output) / "metadata.json").read_text())
      self.assertEqual(metadata["color_sampling"], {"interval": 0, "max_per_view": 6})
      self.assertNotIn("color_samples", metadata["output_paths_relative_to_metadata"])
      self.assertFalse((Path(output) / "color_samples").exists())

  def test_existing_sample_path_is_untouched(self):
    self.c.COLOR_SAMPLE_INTERVAL = 1
    directory = self.path / "color_samples"
    directory.mkdir()
    (directory / "keep").write_text("existing")
    self.c.init_carla = MagicMock()
    with self.assertRaises(FileExistsError):
      self.c.carla_main()
    self.assertEqual((directory / "keep").read_text(), "existing")
    self.assertFalse((self.path / "metadata.json").exists())
    self.c.init_carla.assert_not_called()

  def test_enabled_initialization_failure_records_settings_and_empty_manifest(self):
    self.c.COLOR_SAMPLE_INTERVAL, self.c.COLOR_SAMPLE_MAX = 200, 6
    self.c.init_carla = MagicMock(side_effect=RuntimeError("offline"))
    with self.assertRaisesRegex(RuntimeError, "offline"):
      self.c.carla_main()
    metadata = json.loads((self.path / "metadata.json").read_text())
    self.assertEqual(metadata["status"], "failed")
    self.assertFalse(metadata["streams_aligned"])
    self.assertEqual(metadata["color_sampling"], {"interval": 200, "max_per_view": 6})
    self.assertEqual(metadata["output_paths_relative_to_metadata"]["color_samples"], "color_samples")
    self.assertEqual(json.loads((self.path / "color_samples/manifest.json").read_text()), {"samples": []})

  def test_sample_write_failure_marks_episode_failed(self):
    self.c.COLOR_SAMPLE_INTERVAL = 1
    client, world, tm, vehicle = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    client.get_server_version.return_value = "0.9.16"
    world.tick.return_value = 10
    world.get_weather.return_value = fixtures.NS(cloudiness=55.0)
    views = {name: (fixtures.queued(fixtures.NS(frame=10)), fixtures.queued(fixtures.NS(frame=10)))
             for name in ("front", "left", "right")}
    sensors = (object(), object(), object(), object(), views["front"][0], views["front"][1],
               fixtures.queued(fixtures.NS(frame=10)), fixtures.queued(fixtures.NS(frame=10)), views)
    self.c.init_carla = MagicMock(return_value=(client, world, tm, vehicle, object(), sensors))
    self.c.cleanup = MagicMock()
    def fail_sampling(*args):
      args[-1]["color_sampler"].save("front", 0, fixtures.image(10, 1), np.zeros((1, 2, 3), dtype=np.uint8))
    self.c.mainloop = MagicMock(side_effect=fail_sampling)
    with patch.object(self.c.np, "save", side_effect=OSError("disk full")):
      with self.assertRaisesRegex(OSError, "disk full"):
        self.c.carla_main()
    metadata = json.loads((self.path / "metadata.json").read_text())
    self.assertEqual(metadata["status"], "failed")
    self.assertFalse(metadata["streams_aligned"])
    self.assertEqual(json.loads((self.path / "color_samples/manifest.json").read_text()), {"samples": []})


if __name__ == "__main__":
  unittest.main()
