#!/usr/bin/env python3
"""Plan and execute a resumable CARLA batch without overwriting attempts."""
import argparse
import collections
import fcntl
import importlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WEATHERS = ("ClearNoon", "CloudyNoon", "WetNoon", "WetCloudyNoon", "MidRainyNoon",
            "HardRainNoon", "SoftRainNoon", "ClearSunset", "CloudySunset", "WetSunset",
            "WetCloudySunset", "MidRainSunset", "HardRainSunset", "SoftRainSunset",
            "ClearNight", "CloudyNight", "HardRainNight", "SoftRainNight")
SCENARIOS = ("pedestrian_crossing", "sudden_braking", "cut_in_merge", "rule_violation")
INPUTS = ("video.hevc", "steering_angles.npy", "speeds.npy", "poses.npy", "imu.npy", "gnss.npy", "camera_calibration.json")
FRAMES = 1200
CLIP_SECONDS = 60
SAMPLE_MIB_PER_CLIP = 163
SERVER_LOCK = Path("/tmp/sdal-carla-localhost-2000.lock")
METRIC_KEYS = ("translation_rmse_m", "translation_mae_m", "translation_max_m",
               "final_translation_error_m", "x_rmse_m", "y_rmse_m", "z_rmse_m",
               "roll_rmse_deg", "pitch_rmse_deg", "yaw_rmse_deg")


class ValidationUnavailable(RuntimeError):
  """Validation could not run; existing data is not known to be invalid."""


def acquire_lock(path):
  # Never unlink lock files: replacing an inode would split the lock domain.
  fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o666)
  try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return os.fdopen(fd, "r+")
  except BaseException:
    os.close(fd)
    raise


def towns_from_maps(maps):
  groups = collections.defaultdict(list)
  for name in set(maps):
    match = re.fullmatch(r"(Town\d+)(?:_Opt)?", name.rsplit("/", 1)[-1], re.IGNORECASE)
    if match:
      groups[match.group(1).lower()].append(name)
  # Prefer optimized variant, then lexicographically smallest exact server identifier.
  return {key: sorted(values, key=lambda x: (not x.lower().endswith("_opt"), x))[0]
          for key, values in sorted(groups.items())}


def make_schedule(maps, seed):
  towns = towns_from_maps(maps)
  if not {"town04", "town06"} <= towns.keys():
    raise ValueError("Town04 and Town06 must both be installed")
  others = [town for town in towns if town not in ("town04", "town06")]
  if not others or 300 // len(others) < 18:
    raise ValueError("Cannot distribute 300 clips with at least 18 per remaining town")
  rng = random.Random(seed)
  rng.shuffle(others)
  counts = {town: 300 // len(others) + (i < 300 % len(others)) for i, town in enumerate(others)}
  counts.update(town04=90, town06=90)
  clips = []
  seeds = rng.sample(range(1, 2**31), 480)
  for town in sorted(counts):
    weather = list(WEATHERS)
    rng.shuffle(weather)
    for i in range(counts[town]):
      clips.append({"town": town, "map_name": towns[town], "weather": weather[i % 18],
                    "highway_mode": town in ("town04", "town06"), "scenario": "none"})
  rng.shuffle(clips)
  scenarios = list(SCENARIOS) * 24
  rng.shuffle(scenarios)
  for i, clip in enumerate(clips):
    clip.update(id=f"clip_{i:03d}", seed=seeds[i], scenario=scenarios[i] if i < 96 else "none",
                collection="pending", preprocessing="pending", attempts=[])
  return clips


def write_manifest(root, manifest):
  fd, name = tempfile.mkstemp(prefix=".manifest-", dir=root)
  try:
    with os.fdopen(fd, "w", encoding="utf-8") as file:
      json.dump(manifest, file, indent=2, allow_nan=False)
      file.write("\n")
      file.flush()
      os.fsync(file.fileno())
    os.replace(name, root / "manifest.json")
  finally:
    if os.path.exists(name):
      os.unlink(name)


def read_json(path):
  with path.open(encoding="utf-8") as file:
    return json.load(file)


def same_map(requested, loaded):
  if not isinstance(loaded, str) or not loaded:
    return False
  # CARLA may return either the full asset path or its short name.
  if "/" in requested and "/" in loaded:
    return requested == loaded
  return requested.rsplit("/", 1)[-1] == loaded.rsplit("/", 1)[-1]


def check_encoder():
  """Exercise collector's HEVC settings on one synthetic BGR frame in memory."""
  if __package__:
    from .carla_config import IMG_WIDTH, IMG_HEIGHT, FPS
  else:
    from carla_config import IMG_WIDTH, IMG_HEIGHT, FPS
  encoder = os.getenv("VIDEO_ENCODER", "libx265")
  try:
    crf = int(os.getenv("VIDEO_CRF", "18"))
  except ValueError as error:
    raise RuntimeError("Preflight: VIDEO_CRF must be an integer") from error
  command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s:v", f"{IMG_WIDTH}x{IMG_HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
             "-frames:v", "1", "-an", "-c:v", encoder]
  if encoder == "libx265":
    command += ["-preset", os.getenv("VIDEO_PRESET", "medium"), "-crf", str(crf)]
  elif encoder == "hevc_nvenc":
    command += ["-preset", "p4", "-cq", str(crf), "-b:v", "0"]
  command += ["-pix_fmt", "yuv420p", "-f", "hevc", "pipe:1"]
  decode = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-f", "hevc", "-i", "pipe:0",
            "-frames:v", "1", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
  try:
    encoded = subprocess.run(command, input=bytes(IMG_WIDTH * IMG_HEIGHT * 3),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=60)
    if not encoded.stdout:
      raise RuntimeError("encoder produced no output")
    decoded = subprocess.run(decode, input=encoded.stdout, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, check=True, timeout=60)
    if len(decoded.stdout) != IMG_WIDTH * IMG_HEIGHT * 3:
      raise RuntimeError("encoded output did not decode to one full-size BGR frame")
  except (OSError, subprocess.SubprocessError, RuntimeError) as error:
    detail = getattr(error, "stderr", None)
    if isinstance(detail, bytes):
      detail = detail.decode("utf-8", errors="replace").strip()
    raise RuntimeError(f"Preflight: HEVC encoder {encoder!r} failed synthetic encode/decode: {detail or error}") from error


def preflight(manifest):
  """Check dependencies and server maps before creating any collection attempt."""
  for module in ("numpy", "h5py", "carla", "cv2", "tqdm"):
    try:
      importlib.import_module(module)
    except Exception as error:
      raise RuntimeError(f"Preflight: cannot import {module}: {error}") from error
  for tool in ("ffmpeg", "ffprobe"):
    try:
      subprocess.run([tool, "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                     check=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as error:
      raise RuntimeError(f"Preflight: {tool} unavailable or failed: {error}") from error
  check_encoder()
  carla = importlib.import_module("carla")
  try:
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    available = set(client.get_available_maps())
  except Exception as error:
    raise RuntimeError(f"Preflight: cannot query CARLA localhost:2000: {error}") from error
  missing = sorted({clip["map_name"] for clip in manifest["clips"]} - available)
  if missing:
    raise RuntimeError("Preflight: scheduled map identifiers unavailable: " + ", ".join(missing))
  if __package__:
    from .scenario_targeting import motorway_roads, waypoint_at
  else:
    from scenario_targeting import motorway_roads, waypoint_at
  for town in ("town04", "town06"):
    names = {clip["map_name"] for clip in manifest["clips"] if clip["town"] == town and clip["highway_mode"]}
    if len(names) != 1:
      raise RuntimeError(f"Preflight: expected one scheduled highway map for {town}")
    name = next(iter(names))
    try:
      # Preserve world settings; loading still replaces the active world and actors.
      world = client.load_world(name, False)
      carla_map = world.get_map()
      if not same_map(name, getattr(carla_map, "name", None)):
        raise RuntimeError(f"server loaded unexpected map {getattr(carla_map, 'name', None)!r}")
      roads = motorway_roads(carla_map)
      if not roads:
        raise RuntimeError("no fully motorway-labelled OpenDRIVE roads")
      if not any((wp := waypoint_at(carla_map, point.location)) is not None and wp.road_id in roads
                 for point in carla_map.get_spawn_points()):
        raise RuntimeError("no spawn point on a labelled motorway")
    except Exception as error:
      raise RuntimeError(f"Preflight: highway targeting unsupported for {name}: {error}") from error


def validate_metadata(meta, clip):
  if (meta.get("status") != "complete" or meta.get("streams_aligned") is not True
      or meta.get("frame_count") != FRAMES or meta.get("fps") != 20
      or meta.get("map") != clip["map_name"] or meta.get("weather") != clip["weather"]
      or meta.get("seed") != clip["seed"]):
    raise ValueError("collector metadata does not match scheduled complete one-minute clip")
  if not same_map(clip["map_name"], meta.get("loaded_map")):
    raise ValueError("actual loaded map is missing or differs from scheduled map")
  targeting = meta.get("targeting") or {}
  if targeting.get("highway_mode") is not clip["highway_mode"] or targeting.get("edge_scenario") != clip["scenario"]:
    raise ValueError("collector did not confirm requested targeting configuration")


def validate_video(path):
  commands = (
    ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
    ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
     "stream=codec_name,nb_read_frames", "-of", "json", str(path)],
  )
  results = []
  for command in commands:
    try:
      result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    except OSError as error:
      raise ValidationUnavailable(f"cannot start {command[0]} required for video validation: {error}") from error
    if result.returncode:
      raise ValueError(f"video validation failed for {path.name}: {result.stderr.strip()}")
    results.append(result)
  try:
    streams = json.loads(results[1].stdout)["streams"]
    if len(streams) != 1 or streams[0]["codec_name"] != "hevc" or int(streams[0]["nb_read_frames"]) != FRAMES:
      raise ValueError("unexpected codec or frame count")
  except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
    raise ValueError(f"invalid video codec/frame count for {path.name}: {error}") from error


def validate_collection(path, clip):
  meta = read_json(path / "metadata.json")
  validate_metadata(meta, clip)
  try:
    import numpy as np
    import h5py
  except ImportError as error:
    raise ValidationUnavailable(f"collection validation dependency missing: {error}") from error
  for name in INPUTS:
    if not (path / name).is_file() or (path / name).stat().st_size == 0:
      raise ValueError(f"missing or empty {name}")
  for name in ("poses", "steering_angles", "speeds", "imu", "gnss", "desires", "throttles", "commands"):
    if len(np.load(path / (name + ".npy"), mmap_mode="r", allow_pickle=False)) != FRAMES:
      raise ValueError(f"invalid frame count: {name}")
  for view in ("", "_left", "_right"):
    video = path / ("video" + view + ".hevc")
    if not video.is_file() or video.stat().st_size == 0:
      raise ValueError(f"missing or empty {video.name}")
    validate_video(video)
    with h5py.File(path / ("segmentation" + view + ".h5"), "r") as file:
      if file["labels"].shape[0] != FRAMES:
        raise ValueError("invalid segmentation frame count")
  with h5py.File(path / "state.h5", "r") as file:
    if not file.keys() or any(len(dataset) != FRAMES for dataset in file.values()):
      raise ValueError("invalid state frame count")
  return meta


def validate_prediction(path):
  try:
    import numpy as np
  except ImportError as error:
    raise ValidationUnavailable(f"preprocessing validation dependency missing: {error}") from error
  predictions = np.load(path / "predicted_poses.npy", allow_pickle=False)
  metrics = read_json(path / "pose_metrics.json")
  metadata = read_json(path / "predicted_poses.json")
  if predictions.shape != (FRAMES, 6) or not np.isfinite(predictions).all() or metrics.get("frames") != FRAMES:
    raise ValueError("incomplete or invalid preprocessing output")
  for key in METRIC_KEYS:
    value = metrics.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
      raise ValueError(f"missing or non-finite pose metric: {key}")
  import hashlib
  def digest_file(file_path):
    digest = hashlib.sha256()
    with file_path.open("rb") as file:
      for chunk in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()

  digest = digest_file(path / "predicted_poses.npy")
  if metadata.get("sha256") != digest:
    raise ValueError("prediction checksum mismatch")
  expected = {name: digest_file(path / name) for name in INPUTS}
  if metadata.get("sources") != expected:
    raise ValueError("prediction source fingerprints mismatch")
  return metrics


def invoke(script, env, lock_fds=()):
  child_env = os.environ.copy()
  for key in ("MAP", "MAP_NAME", "HIGHWAY_MODE", "EDGE_SCENARIO", "EDGE_MODE", "SEED", "OUT_PATH", "WEATHER", "RENDER", "DATA_PATH", "MAX_FRAMES", "LOOKAHEAD", "COLOR_SAMPLE_INTERVAL"):
    child_env.pop(key, None)
  child_env.update(env)
  subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, env=child_env, check=True, pass_fds=lock_fds)


def run_batch(root, manifest, lock_fds=()):
  for clip in manifest["clips"]:
    if clip["collection"] in ("complete", "recorded_unvalidated"):
      try:
        clip["attempts"][-1]["collector_metadata"] = validate_collection(root / clip["attempts"][-1]["path"], clip)
      except ValidationUnavailable:
        raise
      except Exception as error:
        clip["collection"] = "invalid"
        clip["attempts"][-1]["status"] = "invalid"
        clip["attempts"][-1]["error"] = str(error)
        if clip["preprocessing"] == "complete":
          clip["preprocessing"] = "invalid"
        clip.pop("metrics", None)
        write_manifest(root, manifest)
        raise
      clip["collection"] = clip["attempts"][-1]["status"] = "complete"
      write_manifest(root, manifest)
      continue
    # Each retry has a fresh directory, including after process interruption.
    index = len(clip["attempts"])
    while (root / clip["id"] / f"collection_{index:03d}").exists():
      index += 1
    attempt = {"path": f"{clip['id']}/collection_{index:03d}", "status": "running"}
    path = root / attempt["path"]
    path.mkdir(parents=True, exist_ok=False)
    clip["attempts"].append(attempt)
    clip["collection"] = "running"
    # Predictions from an earlier recording cannot validate a replacement attempt.
    clip["preprocessing"] = "pending"
    clip.pop("metrics", None)
    clip.pop("processing_path", None)
    clip.pop("processing_error", None)
    write_manifest(root, manifest)
    try:
      invoke("carla_collector.py", {"MAP_NAME": clip["map_name"], "HIGHWAY_MODE": str(int(clip["highway_mode"])),
             "EDGE_SCENARIO": clip["scenario"], "SEED": str(clip["seed"]), "OUT_PATH": str(path),
             "WEATHER": clip["weather"], "RENDER": "0"}, lock_fds)
      attempt["status"] = clip["collection"] = "recorded_unvalidated"
      write_manifest(root, manifest)
      meta = validate_collection(path, clip)
      attempt["collector_metadata"] = meta
      attempt["status"] = clip["collection"] = "complete"
    except ValidationUnavailable:
      write_manifest(root, manifest)
      raise
    except BaseException as error:
      attempt["status"] = clip["collection"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
      attempt["error"] = str(error)
      write_manifest(root, manifest)
      raise
    write_manifest(root, manifest)
  # Barrier: no preprocessing starts before every collection validates.
  for clip in manifest["clips"]:
    if clip["preprocessing"] in ("complete", "produced_unvalidated"):
      try:
        clip["metrics"] = validate_prediction(root / clip["processing_path"])
      except ValidationUnavailable:
        raise
      except Exception as error:
        clip["preprocessing"] = "invalid"
        clip.pop("metrics", None)
        clip["processing_error"] = str(error)
        write_manifest(root, manifest)
        raise
      else:
        clip["preprocessing"] = "complete"
        write_manifest(root, manifest)
        continue
    source = root / clip["attempts"][-1]["path"]
    parent = root / clip["id"]
    index = 0
    while (parent / f"processing_{index:03d}").exists():
      index += 1
    target = parent / f"processing_{index:03d}"
    target.mkdir()
    clip["processing_path"] = str(target.relative_to(root))
    clip["preprocessing"] = "running"
    write_manifest(root, manifest)
    try:
      # Symlinks keep recordings intact; post-processor writes only new outputs here.
      for name in INPUTS:
        (target / name).symlink_to(source / name)
      invoke("post_process_clip.py", {"DATA_PATH": str(target), "RENDER": "0"}, lock_fds)
      clip["preprocessing"] = "produced_unvalidated"
      write_manifest(root, manifest)
      clip["metrics"] = validate_prediction(target)
      clip["preprocessing"] = "complete"
    except ValidationUnavailable:
      write_manifest(root, manifest)
      raise
    except BaseException as error:
      clip["preprocessing"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
      clip["processing_error"] = str(error)
      write_manifest(root, manifest)
      raise
    clip.pop("processing_error", None)
    write_manifest(root, manifest)


def batch_report(manifest):
  clips = manifest["clips"]
  movement = {town: {"completed_clips": 0, "measured_clips": 0, "unavailable_clips": 0,
                     "valid_frames": 0, "moving_frame_equivalent": 0.0}
              for town in sorted({clip["town"] for clip in clips})}
  scenarios = {name: {"scheduled": 0, "pending_or_failed": 0, "observed": 0,
                      "not_observed": 0, "unavailable": 0, "action_attempted": 0,
                      "action_failed": 0, "unmet_clip_ids": []} for name in SCENARIOS}
  highway = {town: {"scheduled": 0, "pending_or_failed": 0, "motorway_observed": 0,
                    "no_motorway_observed": 0, "unavailable": 0, "motorway_frames": 0,
                    "classified_frames": 0, "total_frames": 0, "unmet_clip_ids": []}
             for town in ("town04", "town06")}
  for clip in clips:
    scenario = scenarios.get(clip["scenario"])
    road = highway.get(clip["town"]) if clip["highway_mode"] else None
    for group in (scenario, road):
      if group is not None:
        group["scheduled"] += 1
    if clip["collection"] != "complete":
      for group in (scenario, road):
        if group is not None:
          group["pending_or_failed"] += 1
      continue
    metadata = clip["attempts"][-1].get("collector_metadata") or {}
    measurements = (metadata.get("targeting") or {}).get("measurements") or {}
    moving = movement[clip["town"]]
    moving["completed_clips"] += 1
    measure = measurements.get("movement") or {}
    valid, fraction = measure.get("valid_frames"), measure.get("moving_fraction")
    if (measure.get("speed_threshold_m_s") == 0.5 and type(valid) is int and 0 < valid <= FRAMES
        and type(fraction) in (int, float) and math.isfinite(fraction) and 0 <= fraction <= 1):
      moving["measured_clips"] += 1
      moving["valid_frames"] += valid
      moving["moving_frame_equivalent"] += valid * fraction
    else:
      moving["unavailable_clips"] += 1
    if scenario is not None:
      event = measurements.get("scenario") or {}
      action = event.get("action") or {}
      if action.get("status") == "attempted":
        scenario["action_attempted"] += 1
      elif action.get("status") == "failed":
        scenario["action_failed"] += 1
      samples = event.get("observation_samples")
      available = (event.get("requested") == clip["scenario"] and event.get("observation_available") is True
                   and type(samples) is int and samples > 0 and isinstance(event.get("observations"), list))
      state = "observed" if available and event["observations"] else "not_observed" if available else "unavailable"
      scenario[state] += 1
      if state != "observed":
        scenario["unmet_clip_ids"].append(clip["id"])
    if road is not None:
      coverage = measurements.get("highway") or {}
      valid, motorway, total = (coverage.get(key) for key in ("valid_frames", "motorway_frames", "total_frames"))
      available = (coverage.get("classification_available") is True
                   and all(type(n) is int for n in (valid, motorway, total))
                   and 0 <= motorway <= valid <= total == FRAMES and valid > 0)
      state = "motorway_observed" if available and motorway > 0 else "no_motorway_observed" if available else "unavailable"
      road[state] += 1
      if available:
        road["motorway_frames"] += motorway
        road["classified_frames"] += valid
        road["total_frames"] += total
      if state != "motorway_observed":
        road["unmet_clip_ids"].append(clip["id"])
  for group in scenarios.values():
    group["not_yet_observed"] = group["scheduled"] - group["observed"]
  for group in highway.values():
    group["not_yet_observed"] = group["scheduled"] - group["motorway_observed"]
    group["motorway_fraction_of_classified_frames"] = (
      group["motorway_frames"] / group["classified_frames"] if group["classified_frames"] else None)
  for group in movement.values():
    frames = group["valid_frames"]
    group["moving_fraction"] = group["moving_frame_equivalent"] / frames if frames else None
    group["stopped_fraction"] = 1 - group["moving_fraction"] if frames else None
  return {"collection": dict(collections.Counter(c["collection"] for c in clips)),
          "preprocessing": dict(collections.Counter(c["preprocessing"] for c in clips)),
          "towns_scheduled": dict(collections.Counter(c["town"] for c in clips)),
          "schedule": {"town_weather_cases": len({(c["town"], c["weather"]) for c in clips}),
                       "clips": len(clips), "seconds": len(clips) * CLIP_SECONDS,
                       "frames": len(clips) * FRAMES,
                       "sample_estimate_mib_per_clip": SAMPLE_MIB_PER_CLIP,
                       "sample_estimate_total_mib": len(clips) * SAMPLE_MIB_PER_CLIP},
          "movement_by_town": movement,
          "scenario_targets": scenarios, "highway_targets": highway}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("action", choices=("plan", "run", "status"))
  parser.add_argument("root", type=Path, help="dedicated batch directory")
  parser.add_argument("--seed", type=int, default=2026)
  args = parser.parse_args()
  root = args.root.resolve()
  root.mkdir(parents=True, exist_ok=True)
  with acquire_lock(root / ".batch.lock") as lock:
    manifest_path = root / "manifest.json"
    if args.action == "plan":
      if manifest_path.exists() or any(p.name != ".batch.lock" for p in root.iterdir()):
        raise FileExistsError("batch directory must be empty")
      import carla
      client = carla.Client("localhost", 2000)
      client.set_timeout(10.0)
      maps = client.get_available_maps()
      manifest = {"version": 1, "schedule_seed": args.seed, "discovered_maps": sorted(maps),
                  "clips": make_schedule(maps, args.seed)}
      write_manifest(root, manifest)
    else:
      manifest = read_json(manifest_path)
      if manifest.get("version") != 1 or len(manifest.get("clips", [])) != 480:
        raise ValueError("invalid batch manifest")
      if args.action == "run":
        with acquire_lock(SERVER_LOCK) as server_lock:
          try:
            preflight(manifest)
            run_batch(root, manifest, (lock.fileno(), server_lock.fileno()))
          finally:
            print(json.dumps(batch_report(manifest), indent=2))
        return
    print(json.dumps(batch_report(manifest), indent=2))


if __name__ == "__main__":
  main()
