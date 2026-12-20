"""Collector contract tests using synthetic sensors and no CARLA server."""

import importlib.util
import json
from pathlib import Path
from queue import Queue
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, call, patch

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent
NS = types.SimpleNamespace


def load_collector(output):
  """Load script without leaking its sibling imports or environment globally."""
  config_spec = importlib.util.spec_from_file_location("carla_config", ROOT / "sim/carla_config.py")
  config = importlib.util.module_from_spec(config_spec)
  config_spec.loader.exec_module(config)
  helpers = types.ModuleType("helpers")
  helpers.MAPS = ["Town01"]
  helpers.WEATHERS = {"CloudyNoon": NS(cloudiness=75.0)}
  helpers.DESIRE = {0: "None", 1: "Right", 2: "Left"}
  helpers.RIGHT_BLINKER_POS = 4
  helpers.LEFT_BLINKER_POS = 5
  helpers.carla_image_to_bgr = lambda image: np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)[:, :, :3].copy()
  writer = types.ModuleType("hevc_writer")
  writer.HEVCWriter = MagicMock()
  carla = types.ModuleType("carla")
  spec = importlib.util.spec_from_file_location("collector_under_test", ROOT / "sim/carla_collector.py")
  module = importlib.util.module_from_spec(spec)
  with patch.dict(sys.modules, {"carla": carla, "cv2": types.ModuleType("cv2"), "carla_config": config, "helpers": helpers, "hevc_writer": writer}), \
       patch.dict("os.environ", {"OUT_PATH": str(output), "MAP": "0", "WEATHER": "CloudyNoon", "RENDER": "0", "EDGE_MODE": "false"}):
    spec.loader.exec_module(module)
  return module


def queued(*values):
  queue = Queue()
  for value in values:
    queue.put(value)
  return queue


def image(frame, label):
  pixels = np.array([[[1, 2, label, 255], [3, 4, label + 1, 255]]], dtype=np.uint8)
  return NS(frame=frame, timestamp=frame / 20, width=2, height=1, raw_data=pixels.tobytes())


class CollectorTests(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.path = Path(self.tmp.name)
    self.c = load_collector(self.path)

  def test_commands_and_unknown_actions(self):
    waypoint = NS(transform=NS(location=object(), rotation=object()))
    tm = MagicMock()
    for name, value in (("LaneFollow", 0), ("Left", 1), ("Straight", 2), ("Right", 3),
                        ("ChangeLaneLeft", 4), ("ChangeLaneRight", 5)):
      with self.subTest(name=name):
        tm.get_next_action.return_value = (NS(name=name), waypoint)
        self.assertEqual(self.c.command_and_waypoint(tm, object()), (value, waypoint))
    tm.get_next_action.return_value = ("RoadOption.NewAction", waypoint)
    self.assertEqual(self.c.command_and_waypoint(tm, object()), (255, waypoint))
    for action in (None, (), ("Left",), ("Left", object())):
      tm.get_next_action.return_value = action
      command, wp = self.c.command_and_waypoint(tm, object())
      self.assertIsNone(wp)
      self.assertEqual(command, 1 if len(action or ()) == 2 else 255)
    tm.get_next_action.side_effect = RuntimeError("unavailable")
    self.assertEqual(self.c.command_and_waypoint(tm, object()), (255, None))

  def test_sensor_frame_skips_stale_and_rejects_missing_or_future(self):
    current = NS(frame=9)
    self.assertIs(self.c.get_sensor_for_frame(queued(NS(frame=7), NS(frame=8), current), 9), current)
    with self.assertRaisesRegex(RuntimeError, "jumped past.*9.*10"):
      self.c.get_sensor_for_frame(queued(NS(frame=10)), 9)
    with self.assertRaisesRegex(RuntimeError, "Timed out.*9"):
      self.c.get_sensor_for_frame(queued(), 9, timeout=0.001)

  def test_traffic_ignore_policy_excludes_ego(self):
    for edge in (False, True):
      with self.subTest(edge=edge):
        c = load_collector(self.path)
        c.EDGE_MODE = edge
        c.TRAFFIC_SPAWN_FRACTION = 1.0
        npc, ego = MagicMock(), MagicMock()
        world, tm = MagicMock(), MagicMock()
        world.get_map.return_value.get_spawn_points.return_value = [object()]
        world.get_blueprint_library.return_value.filter.return_value = [object()]
        world.try_spawn_actor.side_effect = [npc, ego]
        c.configure_vehicle_physics = MagicMock()
        c.spawn_traffic(world, tm)
        c.spawn_ego_vehicle(world, tm)
        for method in (tm.ignore_lights_percentage, tm.ignore_signs_percentage):
          self.assertEqual(method.call_args_list, [call(npc, 10.0 if edge else 0.0), call(ego, 0.0)])
        npc.set_autopilot.assert_called_once_with(True, tm.get_port.return_value)
        ego.set_autopilot.assert_called_once_with(True, tm.get_port.return_value)

  def run_loop(self, bad_view=None):
    c = self.c
    c.IMG_WIDTH, c.IMG_HEIGHT = 2, 1
    c.REC_TIME, c.FIXED_DELTA_SECONDS, c.FPS = 0.1, 0.05, 20
    c.trange = lambda count: NS_ITER(range(count))
    c.OUT_PATH = str(self.path)
    c.RENDER = 0
    world, vehicle, tm = MagicMock(), MagicMock(), MagicMock()
    world.tick.side_effect = [10, 11]
    world.get_snapshot.side_effect = [NS(frame=i, timestamp=NS(elapsed_seconds=i / 20)) for i in (10, 11)]
    world.get_map.return_value.transform_to_geolocation.side_effect = lambda loc: NS(latitude=40 + loc.x / 1000, longitude=-70, altitude=loc.z)
    vehicle.get_transform.return_value = NS(location=NS(x=1, y=2, z=3), rotation=NS(roll=4, pitch=5, yaw=170))
    vehicle.get_control.return_value = NS(throttle=0.6, steer=-0.2, brake=0.1, hand_brake=False, reverse=False, manual_gear_shift=False, gear=2)
    vehicle.get_velocity.return_value = NS(x=3, y=4, z=0)
    vehicle.get_speed_limit.return_value = 50
    vehicle.get_light_state.return_value = 0
    wp = NS(transform=NS(location=NS(x=4, y=6, z=3), rotation=NS(roll=0, pitch=0, yaw=-170)), road_id=8, lane_id=-2, is_junction=True)
    tm.get_next_action.side_effect = [(NS(name="Left"), wp), (NS(name="Unknown"), None)]
    views = {}
    for index, view in enumerate(("front", "left", "right")):
      second = 12 if view == bad_view else 11
      views[view] = (queued(image(9, 0), image(10, 10 + index), image(second, 20 + index)),
                     queued(image(9, 0), image(10, 30 + index), image(second, 40 + index)))
    imu = queued(*(NS(frame=i, timestamp=i / 20 + 0.001, accelerometer=NS(x=1, y=2, z=3), gyroscope=NS(x=4, y=5, z=6), compass=0.7) for i in (10, 11)))
    gnss = queued(*(NS(frame=i, timestamp=i / 20 + 0.002, latitude=1.1, longitude=2.2, altitude=3.3) for i in (10, 11)))
    writers = {view: MagicMock() for view in views}
    progress = {"frame_count": 0}
    if bad_view:
      with self.assertRaisesRegex(RuntimeError, "jumped past"):
        c.mainloop(world, vehicle, tm, views, imu, gnss, writers, progress)
    else:
      c.mainloop(world, vehicle, tm, views, imu, gnss, writers, progress)
    return progress, writers

  def test_aligned_frames_state_and_hdf5_outputs(self):
    progress, writers = self.run_loop()
    self.assertEqual(progress["frame_count"], 2)
    for index, view in enumerate(("front", "left", "right")):
      name = "segmentation.h5" if view == "front" else f"segmentation_{view}.h5"
      with h5py.File(self.path / name) as f:
        self.assertEqual(f["labels"].compression, "gzip")
        np.testing.assert_array_equal(f["labels"][:, 0, :], [[30 + index, 31 + index], [40 + index, 41 + index]])
      self.assertEqual(writers[view].write.call_count, 2)
      np.testing.assert_array_equal(writers[view].write.call_args_list[1].args[0][0, :, 2], [20 + index, 21 + index])
    with h5py.File(self.path / "state.h5") as f:
      np.testing.assert_array_equal(f["frame_id"][:], [10, 11])
      np.testing.assert_allclose(f["timestamp"][:], [0.5, 0.55])
      np.testing.assert_allclose(f["imu_timestamp"][:], [0.501, 0.551])
      np.testing.assert_allclose(f["gnss_timestamp"][:], [0.502, 0.552])
      np.testing.assert_allclose(f["speed"][:], [5, 5])
      self.assertAlmostEqual(f["pedal_acceleration"][0], 0.5)
      self.assertAlmostEqual(f["waypoint_distance"][0], 5)
      self.assertAlmostEqual(f["waypoint_heading_error"][0], 20)
      self.assertEqual(f["waypoint_road_id"][0], 8)
      self.assertEqual(f["waypoint_road_id"][1], -1)
      self.assertTrue(np.isnan(f["waypoint_x"][1]))
      self.assertTrue(f["speed"].attrs["units"])
    np.testing.assert_array_equal(np.load(self.path / "commands.npy"), [1, 255])
    np.testing.assert_allclose(np.load(self.path / "throttles.npy"), [0.6, 0.6])

  def test_failed_alignment_keeps_only_completed_frame(self):
    progress, writers = self.run_loop(bad_view="right")
    self.assertEqual(progress["frame_count"], 1)
    self.assertTrue(all(writer.write.call_count == 1 for writer in writers.values()))
    with h5py.File(self.path / "state.h5") as f:
      np.testing.assert_array_equal(f["frame_id"][:], [10])
    for name in ("segmentation.h5", "segmentation_left.h5", "segmentation_right.h5"):
      with h5py.File(self.path / name) as f:
        self.assertEqual(f["labels"].shape[0], 1)
    np.testing.assert_array_equal(np.load(self.path / "commands.npy"), [1])

  def test_metadata_records_options_and_failure_status(self):
    c = self.c
    c.EDGE_MODE, c.SEED = True, 123
    c.VIDEO_ENCODER, c.VIDEO_CRF, c.VIDEO_PRESET = "test-encoder", 22, "fast"
    c.init_carla = MagicMock(side_effect=RuntimeError("simulator unavailable"))
    with self.assertRaisesRegex(RuntimeError, "simulator unavailable"):
      c.carla_main()
    metadata = json.loads((self.path / "metadata.json").read_text())
    self.assertEqual(metadata["status"], "failed")
    self.assertEqual(metadata["frame_count"], 0)
    self.assertEqual(metadata["seed"], 123)
    self.assertTrue(metadata["edge_mode"])
    self.assertEqual(metadata["commands"]["Unknown"], 255)
    self.assertEqual(metadata["traffic_configuration_requested"]["npc_ignore_signs_lights_percent"], 10.0)
    self.assertEqual(metadata["video"]["encoder"], "test-encoder")
    self.assertEqual(metadata["video"]["crf"], 22)
    self.assertEqual(metadata["video"]["preset"], "fast")
    self.assertEqual(metadata["output_paths_relative_to_metadata"]["state"], "state.h5")
    self.assertEqual(set(metadata["cameras"]), {"front", "left", "right"})

  def test_successful_metadata_counts_and_writer_options(self):
    c = self.c
    c.SEED, c.VIDEO_ENCODER, c.VIDEO_CRF, c.VIDEO_PRESET = 17, "encoder", 23, "fast"
    c.vehicles[:] = [object(), object()]
    c.walkers[:] = [object()]
    c.traffic_requested = 3
    client, world, tm, vehicle = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    client.get_server_version.return_value = "0.9.16"
    world.get_weather.return_value = NS(cloudiness=55.0)
    world.tick.return_value = 10
    views = {name: (queued(NS(frame=10)), queued(NS(frame=10))) for name in ("front", "left", "right")}
    sensors = (object(), object(), object(), object(), views["front"][0], views["front"][1],
               queued(NS(frame=10)), queued(NS(frame=10)), views)
    c.init_carla = MagicMock(return_value=(client, world, tm, vehicle, object(), sensors))
    c.cleanup = MagicMock()
    c.HEVCWriter = MagicMock()
    c.mainloop = MagicMock(side_effect=lambda *args: args[-1].update(frame_count=2))
    c.carla_main()
    metadata = json.loads((self.path / "metadata.json").read_text())
    self.assertEqual(metadata["status"], "complete")
    self.assertEqual(metadata["frame_count"], 2)
    self.assertEqual(metadata["recorded_duration_s"], 2 / c.FPS)
    self.assertEqual(metadata["actor_counts"]["traffic_vehicles"], 2)
    self.assertEqual(metadata["actor_counts"]["traffic_vehicles_requested"], 3)
    self.assertEqual(metadata["actor_counts"]["walkers"], 1)
    self.assertEqual(metadata["weather_parameters"]["cloudiness"], 55.0)
    self.assertEqual(metadata["carla_version"], "0.9.16")
    self.assertEqual(c.HEVCWriter.call_count, 3)
    for call in c.HEVCWriter.call_args_list:
      self.assertEqual(call.kwargs, {"encoder": "encoder", "crf": 23, "preset": "fast"})
    self.assertEqual(c.HEVCWriter.return_value.close.call_count, 3)
    c.cleanup.assert_called_once()


class NS_ITER:
  """Minimal tqdm replacement."""
  def __init__(self, iterable):
    self.iterable = iterable

  def __iter__(self):
    return iter(self.iterable)

  def set_description(self, description):
    pass


if __name__ == "__main__":
  unittest.main()
