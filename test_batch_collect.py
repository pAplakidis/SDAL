import collections
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from sim import batch_collect as batch


MAPS = [f"/Game/Carla/Maps/Town{i:02d}_Opt" for i in range(1, 8)]


class ScheduleTests(unittest.TestCase):
  def test_distribution_and_reproducibility(self):
    clips = batch.make_schedule(MAPS + ["/Game/Carla/Maps/Town04"], 42)
    self.assertEqual(clips, batch.make_schedule(list(reversed(MAPS)), 42))
    self.assertNotEqual(clips, batch.make_schedule(MAPS, 43))
    counts = collections.Counter(c["town"] for c in clips)
    self.assertEqual((counts["town04"], counts["town06"]), (90, 90))
    self.assertEqual([counts[f"town{i:02}"] for i in (1, 2, 3, 5, 7)], [60] * 5)
    self.assertEqual(len({c["seed"] for c in clips}), 480)
    self.assertEqual(collections.Counter(c["scenario"] for c in clips),
                     {"none": 384, **{s: 24 for s in batch.SCENARIOS}})
    for town in counts:
      subset = [c for c in clips if c["town"] == town]
      self.assertEqual({c["weather"] for c in subset}, set(batch.WEATHERS))
      self.assertTrue(all(c["highway_mode"] == (town in ("town04", "town06")) for c in subset))

  def test_impossible_maps(self):
    for maps in (MAPS[:3], MAPS[3:4] + MAPS[5:6], MAPS + [f"Town{i:02}" for i in range(8, 24)]):
      with self.assertRaises(ValueError):
        batch.make_schedule(maps, 1)


class PreflightTests(unittest.TestCase):
  def setUp(self):
    self.manifest = {"clips": batch.make_schedule(MAPS, 9)}
    self.client = mock.MagicMock()
    self.client.get_available_maps.return_value = MAPS
    self.api = mock.MagicMock()
    self.api.Client.return_value = self.client
    self.maps = {}
    for name in (MAPS[3], MAPS[5]):
      carla_map = mock.MagicMock()
      carla_map.name = name
      carla_map.get_spawn_points.return_value = [mock.Mock(location="point")]
      world = mock.MagicMock()
      world.get_map.return_value = carla_map
      self.maps[name] = world
    self.client.load_world.side_effect = lambda name, reset: self.maps[name]
    self.modules = mock.patch.dict(sys.modules, {"carla": self.api, "h5py": mock.Mock(), "cv2": mock.Mock(), "tqdm": mock.Mock()})
    self.tools = mock.patch.object(batch.subprocess, "run")
    self.encoder = mock.patch.object(batch, "check_encoder")
    self.roads = mock.patch("sim.scenario_targeting.motorway_roads", return_value={7})
    self.waypoint = mock.patch("sim.scenario_targeting.waypoint_at", return_value=mock.Mock(road_id=7))
    for patcher in (self.modules, self.tools, self.encoder, self.roads, self.waypoint):
      patcher.start()
      self.addCleanup(patcher.stop)

  def test_checks_maps_without_changing_world_settings(self):
    batch.preflight(self.manifest)
    self.assertEqual(self.client.load_world.call_args_list, [mock.call(MAPS[3], False), mock.call(MAPS[5], False)])
    for world in self.maps.values():
      world.apply_settings.assert_not_called()
      world.tick.assert_not_called()

  def test_missing_dependency_tool_and_server_fail_clearly(self):
    with mock.patch.object(batch.importlib, "import_module", side_effect=ImportError("missing")):
      with self.assertRaisesRegex(RuntimeError, "numpy"):
        batch.preflight(self.manifest)
    with mock.patch.object(batch.importlib, "import_module", side_effect=lambda name: (_ for _ in ()).throw(ImportError("missing")) if name == "h5py" else mock.Mock()):
      with self.assertRaisesRegex(RuntimeError, "h5py"):
        batch.preflight(self.manifest)
    for module in ("cv2", "tqdm"):
      with self.subTest(module=module), mock.patch.object(batch.importlib, "import_module", side_effect=lambda name: (_ for _ in ()).throw(ImportError("missing")) if name == module else mock.Mock()):
        with self.assertRaisesRegex(RuntimeError, module):
          batch.preflight(self.manifest)
    self.client.load_world.assert_not_called()
    with mock.patch.object(batch.subprocess, "run", side_effect=FileNotFoundError("missing")):
      with self.assertRaisesRegex(RuntimeError, "ffmpeg"):
        batch.preflight(self.manifest)
    with mock.patch.object(batch.subprocess, "run", side_effect=[mock.Mock(), FileNotFoundError("missing")]):
      with self.assertRaisesRegex(RuntimeError, "ffprobe"):
        batch.preflight(self.manifest)
    with mock.patch.object(batch, "check_encoder", side_effect=RuntimeError("encoder unavailable")):
      with self.assertRaisesRegex(RuntimeError, "encoder unavailable"):
        batch.preflight(self.manifest)
    self.client.load_world.assert_not_called()
    self.api.Client.assert_not_called()
    self.client.get_available_maps.side_effect = RuntimeError("offline")
    with self.assertRaisesRegex(RuntimeError, "localhost:2000"):
      batch.preflight(self.manifest)

  def test_missing_maps_and_unsupported_motorway(self):
    self.client.get_available_maps.return_value = MAPS[:-1]
    with self.assertRaisesRegex(RuntimeError, "scheduled map identifiers unavailable"):
      batch.preflight(self.manifest)
    self.client.get_available_maps.return_value = MAPS
    with mock.patch("sim.scenario_targeting.motorway_roads", return_value=None):
      with self.assertRaisesRegex(RuntimeError, "motorway-labelled"):
        batch.preflight(self.manifest)
    with mock.patch("sim.scenario_targeting.waypoint_at", return_value=mock.Mock(road_id=99)):
      with self.assertRaisesRegex(RuntimeError, "no spawn point"):
        batch.preflight(self.manifest)
    self.maps[MAPS[3]].get_map.return_value.name = "Town99"
    with self.assertRaisesRegex(RuntimeError, "unexpected map"):
      batch.preflight(self.manifest)

  def test_run_preflight_failure_creates_no_attempt(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      manifest = {"version": 1, **self.manifest}
      batch.write_manifest(root, manifest)
      original = (root / "manifest.json").read_bytes()
      with mock.patch.object(batch, "SERVER_LOCK", root / "server.lock"), \
           mock.patch.object(batch, "preflight", side_effect=RuntimeError("preflight failed")), \
           mock.patch.object(batch, "run_batch") as run, \
           mock.patch.object(sys, "argv", ["batch_collect.py", "run", directory]), \
           mock.patch("builtins.print"):
        with self.assertRaisesRegex(RuntimeError, "preflight failed"):
          batch.main()
        run.assert_not_called()
      self.assertEqual((root / "manifest.json").read_bytes(), original)
      self.assertFalse(any(root.glob("clip_*")))


class EncoderTests(unittest.TestCase):
  def test_default_and_configured_encoder_use_collector_settings(self):
    from sim.carla_config import IMG_WIDTH, IMG_HEIGHT
    encoded = subprocess.CompletedProcess([], 0, b"synthetic HEVC", b"")
    decoded = subprocess.CompletedProcess([], 0, bytes(IMG_WIDTH * IMG_HEIGHT * 3), b"")
    for env, encoder, options in (({}, "libx265", ["-preset", "medium", "-crf", "18"]),
                                  ({"VIDEO_ENCODER": "libx265", "VIDEO_CRF": "22", "VIDEO_PRESET": "fast"}, "libx265", ["-preset", "fast", "-crf", "22"]),
                                  ({"VIDEO_ENCODER": "hevc_nvenc", "VIDEO_CRF": "24", "VIDEO_PRESET": "slow"}, "hevc_nvenc", ["-preset", "p4", "-cq", "24", "-b:v", "0"])):
      with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=True), \
           mock.patch.object(batch.subprocess, "run", side_effect=[encoded, decoded]) as run:
        batch.check_encoder()
        command = run.call_args_list[0].args[0]
        self.assertEqual(command[command.index("-c:v") + 1], encoder)
        start = command.index("-preset")
        self.assertEqual(command[start:start + len(options)], options)
        self.assertEqual(run.call_args_list[1].kwargs["input"], encoded.stdout)

  def test_encoder_failures_are_clear_and_no_server_is_needed(self):
    failures = [subprocess.CalledProcessError(1, "ffmpeg", stderr=b"unknown encoder"),
                subprocess.TimeoutExpired("ffmpeg", 60),
                subprocess.CompletedProcess([], 0, b"", b"")]
    for failure in failures:
      with self.subTest(failure=failure), mock.patch.dict(os.environ, {"VIDEO_ENCODER": "bad_encoder"}, clear=True), \
           mock.patch.object(batch.subprocess, "run", side_effect=[failure]):
        with self.assertRaisesRegex(RuntimeError, "bad_encoder"):
          batch.check_encoder()
    with mock.patch.dict(os.environ, {"VIDEO_CRF": "invalid"}, clear=True):
      with self.assertRaisesRegex(RuntimeError, "VIDEO_CRF"):
        batch.check_encoder()
    with mock.patch.dict(os.environ, {}, clear=True), \
         mock.patch.object(batch.subprocess, "run", side_effect=[subprocess.CompletedProcess([], 0, b"bad", b""), subprocess.CompletedProcess([], 0, b"", b"")]):
      with self.assertRaisesRegex(RuntimeError, "full-size"):
        batch.check_encoder()


class ExecutionTests(unittest.TestCase):
  def test_video_decode_and_probe_failures(self):
    ok = subprocess.CompletedProcess([], 0, "", "")
    probe = subprocess.CompletedProcess([], 0, json.dumps({"streams": [{"codec_name": "hevc", "nb_read_frames": "1200"}]}), "")
    with mock.patch.object(batch.subprocess, "run", side_effect=[ok, probe]) as run:
      batch.validate_video(Path("video_left.hevc"))
      self.assertEqual(run.call_args_list[0].args[0][0], "ffmpeg")
      self.assertEqual(run.call_args_list[1].args[0][0], "ffprobe")
    for bad in (subprocess.CompletedProcess([], 1, "", "corrupt"),):
      with mock.patch.object(batch.subprocess, "run", return_value=bad):
        with self.assertRaisesRegex(ValueError, "video_left.hevc"):
          batch.validate_video(Path("video_left.hevc"))
    for streams in ([], [{"codec_name": "hevc", "nb_read_frames": "1199"}], [{"codec_name": "h264", "nb_read_frames": "1200"}]):
      bad_probe = subprocess.CompletedProcess([], 0, json.dumps({"streams": streams}), "")
      with mock.patch.object(batch.subprocess, "run", side_effect=[ok, bad_probe]):
        with self.assertRaisesRegex(ValueError, "video_right.hevc"):
          batch.validate_video(Path("video_right.hevc"))
    with mock.patch.object(batch.subprocess, "run", side_effect=FileNotFoundError):
      with self.assertRaises(batch.ValidationUnavailable):
        batch.validate_video(Path("video.hevc"))

  def test_collection_checks_all_three_videos(self):
    import types
    import numpy
    clip = batch.make_schedule(MAPS, 1)[0]
    meta = {"status": "complete", "streams_aligned": True, "frame_count": 1200, "fps": 20,
            "map": clip["map_name"], "loaded_map": clip["map_name"], "weather": clip["weather"],
            "seed": clip["seed"], "targeting": {"highway_mode": clip["highway_mode"], "edge_scenario": clip["scenario"]}}
    dataset = mock.Mock()
    dataset.shape = (1200,)
    file = mock.MagicMock()
    file.__enter__.return_value = file
    file.__getitem__.return_value = dataset
    file.keys.return_value = ["field"]
    file.values.return_value = [range(1200)]
    fake_h5py = types.SimpleNamespace(File=lambda *args: file)
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory)
      (path / "metadata.json").write_text(json.dumps(meta))
      for name in set(batch.INPUTS) | {"video_left.hevc", "video_right.hevc"}:
        (path / name).write_bytes(b"data")
      with mock.patch.dict(sys.modules, {"h5py": fake_h5py}), \
           mock.patch("numpy.load", return_value=range(1200)), \
           mock.patch.object(batch, "validate_video") as validate:
        batch.validate_collection(path, clip)
        self.assertEqual([call.args[0].name for call in validate.call_args_list], ["video.hevc", "video_left.hevc", "video_right.hevc"])

  def test_orphan_child_retains_both_locks(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      marker, release = root / "ready", root / "release"
      script = root / "collector.py"
      script.write_text("import os,time\nfrom pathlib import Path\nPath(os.environ['MARKER']).write_text(str(os.getpid()))\nwhile not Path(os.environ['RELEASE']).exists(): time.sleep(0.02)\n")
      code = ("import os\nfrom pathlib import Path\nfrom sim import batch_collect as b\n"
              "b.HERE=Path(os.environ['DIR'])\n"
              "with b.acquire_lock(Path(os.environ['DIR'])/'root.lock') as r, b.acquire_lock(Path(os.environ['DIR'])/'server.lock') as s:\n"
              " b.invoke('collector.py', {}, (r.fileno(), s.fileno()))\n")
      env = {**os.environ, "DIR": directory, "MARKER": str(marker), "RELEASE": str(release)}
      parent = subprocess.Popen([sys.executable, "-c", code], env=env)
      child_pid = None
      try:
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline:
          if parent.poll() is not None:
            self.fail("launcher exited before child started")
          time.sleep(0.02)
        self.assertTrue(marker.exists())
        child_pid = int(marker.read_text())
        parent.kill()
        parent.wait(timeout=5)
        for name in ("root.lock", "server.lock"):
          with self.assertRaises(BlockingIOError):
            batch.acquire_lock(root / name)
        release.touch()
        deadline = time.monotonic() + 10
        while True:
          try:
            with batch.acquire_lock(root / "server.lock"), batch.acquire_lock(root / "root.lock"):
              child_pid = None
              break
          except BlockingIOError:
            if time.monotonic() >= deadline:
              self.fail("orphan locks were not released")
            time.sleep(0.02)
      finally:
        release.touch()
        if parent.poll() is None:
          parent.kill()
          parent.wait()
        if child_pid is not None:
          try:
            os.kill(child_pid, signal.SIGTERM)
          except ProcessLookupError:
            pass

  def test_loaded_map_is_independently_verified(self):
    clip = batch.make_schedule(MAPS, 1)[0]
    meta = {"status": "complete", "streams_aligned": True, "frame_count": 1200, "fps": 20,
            "map": clip["map_name"], "loaded_map": clip["map_name"], "weather": clip["weather"],
            "seed": clip["seed"], "targeting": {"highway_mode": clip["highway_mode"],
                                                   "edge_scenario": clip["scenario"]}}
    batch.validate_metadata(meta, clip)
    meta["loaded_map"] = clip["map_name"].rsplit("/", 1)[-1]
    batch.validate_metadata(meta, clip)
    for loaded in (None, "Town99", "/Other/" + meta["loaded_map"]):
      meta["loaded_map"] = loaded
      with self.assertRaisesRegex(ValueError, "actual loaded map"):
        batch.validate_metadata(meta, clip)

  def test_resume_marks_previously_complete_invalid(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      clip = batch.make_schedule(MAPS, 1)[0]
      clip.update(collection="complete", attempts=[{"path": "old", "status": "complete"}])
      with mock.patch.object(batch, "validate_collection", side_effect=ValueError("wrong loaded map")):
        with self.assertRaisesRegex(ValueError, "wrong loaded map"):
          batch.run_batch(root, {"clips": [clip]})
      saved = json.loads((root / "manifest.json").read_text())["clips"][0]
      self.assertEqual(saved["collection"], "invalid")
      self.assertEqual(saved["attempts"][0]["status"], "invalid")
      clip.update(preprocessing="complete", processing_path="old_prediction", metrics={"frames": 1200})
      with mock.patch.object(batch, "invoke", side_effect=RuntimeError("stop")):
        with self.assertRaises(RuntimeError):
          batch.run_batch(root, {"clips": [clip]})
      self.assertEqual(clip["preprocessing"], "pending")
      self.assertNotIn("processing_path", clip)

  def test_invalid_preprocessing_retries_in_fresh_directory(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      clip = batch.make_schedule(MAPS, 1)[0]
      clip_dir = root / clip["id"]
      old = clip_dir / "processing_000"
      old.mkdir(parents=True)
      (old / "output").write_text("preserve")
      clip.update(collection="complete", attempts=[{"path": "source", "status": "complete"}],
                  preprocessing="complete", processing_path=str(old.relative_to(root)), metrics={"frames": 1200})
      manifest = {"clips": [clip]}
      with mock.patch.object(batch, "validate_collection", return_value={}), \
           mock.patch.object(batch, "validate_prediction", side_effect=ValueError("corrupt metrics")):
        with self.assertRaisesRegex(ValueError, "corrupt metrics"):
          batch.run_batch(root, manifest)
      self.assertEqual(clip["preprocessing"], "invalid")
      self.assertNotIn("metrics", clip)
      with mock.patch.object(batch, "validate_collection", return_value={}), \
           mock.patch.object(batch, "validate_prediction", return_value={"frames": 1200}), \
           mock.patch.object(batch, "invoke"):
        batch.run_batch(root, manifest)
      self.assertEqual(clip["preprocessing"], "complete")
      self.assertEqual(clip["processing_path"], f"{clip['id']}/processing_001")
      self.assertEqual((old / "output").read_text(), "preserve")

  def test_missing_validator_does_not_trigger_recollection(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      clip = batch.make_schedule(MAPS, 1)[0]
      manifest = {"clips": [clip]}
      with mock.patch.object(batch, "invoke") as invoke, \
           mock.patch.object(batch, "validate_collection", side_effect=[batch.ValidationUnavailable("missing ffmpeg"), {}]), \
           mock.patch.object(batch, "validate_prediction", return_value={"frames": 1200}):
        with self.assertRaises(batch.ValidationUnavailable):
          batch.run_batch(root, manifest)
        self.assertEqual(clip["collection"], "recorded_unvalidated")
        batch.run_batch(root, manifest)
        self.assertEqual(sum(call.args[0] == "carla_collector.py" for call in invoke.call_args_list), 1)

  def test_failure_retry_barrier_and_resume(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      clips = batch.make_schedule(MAPS, 1)[:2]
      manifest = {"clips": clips}
      calls = []

      def invoke(script, env, lock_fds=()):
        calls.append((script, env))
        if len(calls) == 1:
          (Path(env["OUT_PATH"]) / "partial").write_text("keep")
          raise RuntimeError("collector failed")

      with mock.patch.object(batch, "invoke", side_effect=invoke), \
           mock.patch.object(batch, "validate_collection", return_value={"status": "complete"}), \
           mock.patch.object(batch, "validate_prediction", return_value={"frames": 1200}):
        with self.assertRaises(RuntimeError):
          batch.run_batch(root, manifest)
        self.assertEqual(clips[0]["collection"], "failed")
        self.assertEqual(json.loads((root / "manifest.json").read_text())["clips"][0]["collection"], "failed")
        batch.run_batch(root, manifest)
        self.assertEqual([x[0] for x in calls], ["carla_collector.py"] * 3 + ["post_process_clip.py"] * 2)
        self.assertEqual((root / clips[0]["attempts"][0]["path"] / "partial").read_text(), "keep")
        self.assertNotEqual(clips[0]["attempts"][0]["path"], clips[0]["attempts"][1]["path"])
        self.assertEqual(calls[1][1]["MAP_NAME"], clips[0]["map_name"])
        self.assertEqual(calls[1][1]["EDGE_SCENARIO"], clips[0]["scenario"])
        batch.run_batch(root, manifest)
        self.assertEqual(len(calls), 5)

  def test_invalid_collection_and_processing(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory)
      (path / "metadata.json").write_text(json.dumps({"status": "complete", "frame_count": 42}))
      with self.assertRaises(ValueError):
        batch.validate_collection(path, batch.make_schedule(MAPS, 1)[0])
      with self.assertRaises(FileNotFoundError):
        batch.validate_prediction(path)

  def test_prediction_validation_detects_partial_and_changed_inputs(self):
    import numpy as np
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory)
      for name in batch.INPUTS:
        (path / name).write_bytes(name.encode())
      np.save(path / "predicted_poses.npy", np.zeros((1200, 6), dtype=np.float32))
      sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
      (path / "predicted_poses.json").write_text(json.dumps({
        "sha256": sha(path / "predicted_poses.npy"),
        "sources": {name: sha(path / name) for name in batch.INPUTS},
      }))
      metrics = {"frames": 1200, **{key: 1.0 for key in batch.METRIC_KEYS}}
      (path / "pose_metrics.json").write_text(json.dumps(metrics))
      self.assertEqual(batch.validate_prediction(path)["frames"], 1200)
      for invalid in (None, float("nan"), float("inf"), True):
        (path / "pose_metrics.json").write_text(json.dumps({**metrics, "yaw_rmse_deg": invalid}))
        with self.assertRaisesRegex(ValueError, "pose metric"):
          batch.validate_prediction(path)
      (path / "pose_metrics.json").write_text(json.dumps({key: value for key, value in metrics.items() if key != "x_rmse_m"}))
      with self.assertRaisesRegex(ValueError, "pose metric"):
        batch.validate_prediction(path)
      (path / "pose_metrics.json").write_text(json.dumps(metrics))
      (path / "video.hevc").write_bytes(b"changed")
      with self.assertRaisesRegex(ValueError, "fingerprints"):
        batch.validate_prediction(path)
      (path / "pose_metrics.json").write_text(json.dumps({"frames": 1199}))
      with self.assertRaisesRegex(ValueError, "incomplete"):
        batch.validate_prediction(path)


class ReportTests(unittest.TestCase):
  def test_outcomes_distinguish_pending_observed_unavailable_and_not_observed(self):
    def clip(identifier, scenario, state, measurements=None):
      return {"id": identifier, "town": "town04", "highway_mode": True,
              "scenario": scenario, "weather": "ClearNoon", "collection": state, "preprocessing": "pending",
              "attempts": [{"collector_metadata": {"targeting": {"measurements": measurements}}}]}

    def measure(available, observations, motorway, valid=1000):
      return {"scenario": {"requested": "sudden_braking", "action": {"status": "attempted"},
                           "observation_available": available, "observation_samples": 10,
                           "observations": observations},
              "highway": {"classification_available": True, "valid_frames": valid,
                          "motorway_frames": motorway, "total_frames": 1200}}

    clips = [clip("observed", "sudden_braking", "complete", measure(True, [{"frame": 50}], 300)),
             clip("not_seen", "sudden_braking", "complete", measure(True, [], 0)),
             clip("unknown", "sudden_braking", "complete", measure(False, [{"frame": 5}], 0, 0)),
             clip("waiting", "sudden_braking", "pending"),
             clip("violation", "rule_violation", "complete", {"scenario": {"requested": "rule_violation", "observation_available": False}})]
    report = batch.batch_report({"clips": clips})
    event = report["scenario_targets"]["sudden_braking"]
    self.assertEqual((event["scheduled"], event["observed"], event["not_observed"], event["unavailable"], event["pending_or_failed"]), (4, 1, 1, 1, 1))
    self.assertEqual(event["not_yet_observed"], 3)
    self.assertEqual(event["unmet_clip_ids"], ["not_seen", "unknown"])
    self.assertEqual(report["scenario_targets"]["rule_violation"]["unavailable"], 1)
    road = report["highway_targets"]["town04"]
    self.assertEqual((road["motorway_observed"], road["no_motorway_observed"], road["unavailable"], road["pending_or_failed"]), (1, 1, 2, 1))
    self.assertEqual(road["motorway_fraction_of_classified_frames"], 0.15)
    self.assertEqual(road["total_frames"], 2400)

  def test_schedule_and_weighted_movement(self):
    clips = batch.make_schedule(MAPS, 42)
    for clip, frames, fraction in zip(clips[:2], (100, 300), (0.0, 1.0)):
      clip["town"] = "town04"
      clip["collection"] = "complete"
      clip["attempts"] = [{"collector_metadata": {"targeting": {"measurements": {
        "movement": {"valid_frames": frames, "moving_fraction": fraction, "speed_threshold_m_s": 0.5}}}}}]
    report = batch.batch_report({"clips": clips})
    self.assertEqual(report["schedule"]["clips"], 480)
    self.assertEqual(report["schedule"]["seconds"], 28800)
    self.assertEqual(report["schedule"]["frames"], 576000)
    self.assertEqual(report["schedule"]["sample_estimate_total_mib"], 78240)
    self.assertEqual(report["schedule"]["town_weather_cases"], 126)
    moving = report["movement_by_town"]["town04"]
    self.assertEqual(moving["valid_frames"], 400)
    self.assertEqual(moving["moving_fraction"], 0.75)
    self.assertEqual(moving["stopped_fraction"], 0.25)

  def test_missing_or_invalid_movement_is_not_counted_as_stopped(self):
    clips = batch.make_schedule(MAPS, 9)[:2]
    for clip, movement in zip(clips, ({}, {"valid_frames": 100, "moving_fraction": float("nan"), "speed_threshold_m_s": 0.5})):
      clip["town"] = "town01"
      clip["collection"] = "complete"
      clip["attempts"] = [{"collector_metadata": {"targeting": {"measurements": {"movement": movement}}}}]
    result = batch.batch_report({"clips": clips})["movement_by_town"]["town01"]
    self.assertEqual(result["unavailable_clips"], 2)
    self.assertEqual(result["valid_frames"], 0)
    self.assertIsNone(result["stopped_fraction"])


if __name__ == "__main__":
  unittest.main()
