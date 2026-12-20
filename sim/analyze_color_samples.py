#!/usr/bin/env python3
"""Compare sampled encoder-input BGR frames with their decoded HEVC frames.

Usage: python sim/analyze_color_samples.py EPISODE  (or set DATA_PATH).
"""

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import h5py
import numpy as np


VIDEOS = {"front": "video.hevc", "left": "video_left.hevc", "right": "video_right.hevc"}


def load_json(path):
  try:
    with path.open(encoding="utf-8") as file:
      return json.load(file)
  except (OSError, ValueError) as error:
    raise ValueError(f"Cannot read {path}: {error}") from error


def color_stats(raw, decoded):
  delta = decoded.astype(np.float64) - raw.astype(np.float64)
  mse = np.mean(delta ** 2, axis=(0, 1))
  psnr = [math.inf if value == 0 else 10 * math.log10(255 ** 2 / value) for value in mse]
  def distribution(image):
    pixels = image.reshape(-1, 3)
    return {"mean": pixels.mean(axis=0).tolist(),
            "p05": np.percentile(pixels, 5, axis=0).tolist(),
            "p95": np.percentile(pixels, 95, axis=0).tolist()}
  return {"signed_mean_error": delta.mean(axis=(0, 1)).tolist(),
          "mae": np.abs(delta).mean(axis=(0, 1)).tolist(), "psnr_db": psnr,
          "worst_abs_error": np.abs(delta).max(axis=(0, 1)).tolist(),
          "raw": distribution(raw), "decoded": distribution(decoded)}


def analyze(path, capture_factory=None):
  path = Path(path)
  metadata = load_json(path / "metadata.json")
  if not isinstance(metadata, dict) or metadata.get("status") != "complete" or metadata.get("streams_aligned") is not True:
    raise ValueError("Episode metadata must indicate complete, aligned streams")
  fps, count = metadata.get("fps"), metadata.get("frame_count")
  if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
    raise ValueError("Episode metadata requires positive finite fps")
  if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
    raise ValueError("Episode metadata requires a positive integer frame_count")
  settings = metadata.get("color_sampling")
  if not isinstance(settings, dict):
    raise ValueError("Episode metadata requires enabled color_sampling settings")
  interval, maximum = settings.get("interval"), settings.get("max_per_view")
  if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (interval, maximum)):
    raise ValueError("color_sampling interval and max_per_view must be positive integers")
  sample_dir = path / "color_samples"
  manifest = load_json(sample_dir / "manifest.json")
  samples = manifest.get("samples") if isinstance(manifest, dict) else None
  if not isinstance(samples, list) or not samples:
    raise ValueError("Manifest requires a nonempty samples list")
  by_view = {view: {} for view in VIDEOS}
  filenames = set()
  for entry in samples:
    if not isinstance(entry, dict) or not all(key in entry for key in ("view", "frame_index", "carla_frame_id", "sensor_timestamp", "filename")):
      raise ValueError("Incomplete sample metadata")
    view, index, frame_id, timestamp, filename = (entry[key] for key in ("view", "frame_index", "carla_frame_id", "sensor_timestamp", "filename"))
    if not isinstance(view, str) or view not in VIDEOS:
      raise ValueError(f"Invalid sample view: {view!r}")
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < count or index in by_view[view]:
      raise ValueError(f"Invalid or duplicate frame index for {view}: {index!r}")
    if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0 or isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
      raise ValueError("Invalid CARLA frame ID or sensor timestamp")
    if not isinstance(filename, str) or filename in filenames:
      raise ValueError("Invalid or duplicate sample filename")
    if filename != f"{view}_{index:06d}.npy":
      raise ValueError("Sample filename does not match view and frame index")
    filenames.add(filename)
    by_view[view][index] = entry

  expected_count = min(maximum, (count + interval - 1) // interval)
  for view, entries in by_view.items():
    if len(entries) != expected_count or any(index % interval or index // interval >= maximum for index in entries):
      raise ValueError(f"Sample indexes for {view} do not match color_sampling settings")
  try:
    with h5py.File(path / "state.h5", "r") as state:
      if "frame_id" not in state or not isinstance(state["frame_id"], h5py.Dataset):
        raise ValueError("state.h5 requires a frame_id dataset")
      frame_ids = state["frame_id"]
      if frame_ids.shape != (count,) or frame_ids.dtype.kind not in "ui":
        raise ValueError("state.h5 frame_id must be an integer vector matching metadata frame_count")
      for index in by_view["front"]:
        entries = [by_view[view][index] for view in VIDEOS]
        if any(entry["carla_frame_id"] != int(frame_ids[index]) for entry in entries):
          raise ValueError(f"Sample CARLA frame ID mismatch with state.h5 at frame index {index}")
        timestamps = [entry["sensor_timestamp"] for entry in entries]
        # Same-tick sensors should agree within half a frame, allowing small clock differences.
        if max(timestamps) - min(timestamps) > 0.5 / fps:
          raise ValueError(f"Sample sensor timestamps disagree across views at frame index {index}")
  except OSError as error:
    raise ValueError(f"Cannot read state.h5: {error}") from error

  for name in VIDEOS.values():
    if not (path / name).is_file():
      raise ValueError(f"Missing video: {path / name}")
  result = {}
  capture_factory = capture_factory or cv2.VideoCapture
  for view, name in VIDEOS.items():
    video = path / name
    size = video.stat().st_size
    capture = capture_factory(str(video))
    try:
      if not capture.isOpened():
        raise ValueError(f"Cannot open video: {video}")
      comparisons = []
      decoded_count = 0
      while True:
        ok, decoded = capture.read()
        if not ok:
          break
        if decoded_count in by_view[view]:
          entry = by_view[view][decoded_count]
          try:
            raw = np.load(sample_dir / entry["filename"], allow_pickle=False)
          except (OSError, ValueError) as error:
            raise ValueError(f"Cannot load sample {entry['filename']}: {error}") from error
          if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3 or not raw.size:
            raise ValueError(f"Invalid BGR sample shape or dtype: {entry['filename']}")
          if not isinstance(decoded, np.ndarray) or decoded.dtype != np.uint8 or decoded.shape != raw.shape:
            raise ValueError(f"Decoded frame shape or dtype mismatch: {view} frame {decoded_count}")
          comparisons.append({"sample": entry, "metrics": color_stats(raw, decoded)})
        decoded_count += 1
      if decoded_count != count:
        raise ValueError(f"{name}: decoded {decoded_count} frames, metadata expects {count}")
      result[view] = {"filename": name, "size_bytes": size, "decoded_frames": decoded_count,
                      "duration_s": decoded_count / fps, "comparisons": comparisons}
    finally:
      capture.release()
  return result


def print_report(result):
  print("BGR channel order; signed error = decoded - pre-encode. Percentiles describe channel distributions, not cause.")
  for view, stream in result.items():
    size = stream["size_bytes"]
    print(f"\n{view}: {stream['filename']}: {size} bytes ({size / 1_000_000:.3f} MB); "
          f"{stream['decoded_frames']} decoded frames, {stream['duration_s']:.3f} s; "
          f"30 MB soft goal: {'within' if size <= 30_000_000 else 'above'}")
    for comparison in stream["comparisons"]:
      sample, metrics = comparison["sample"], comparison["metrics"]
      print(f"  frame {sample['frame_index']} (CARLA {sample['carla_frame_id']}, timestamp {sample['sensor_timestamp']}):")
      for key in ("signed_mean_error", "mae", "psnr_db", "worst_abs_error"):
        print(f"    {key} BGR: {metrics[key]}")
      for key in ("raw", "decoded"):
        dist = metrics[key]
        print(f"    {key} BGR mean: {dist['mean']}; p05: {dist['p05']}; p95: {dist['p95']}; "
              f"p95-p05: {(np.array(dist['p95']) - np.array(dist['p05'])).tolist()}")
  print("\nOptional: compare matched scenes across episodes to investigate visible color differences.")


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("episode", nargs="?", default=os.environ.get("DATA_PATH"), help="episode directory (default: DATA_PATH)")
  args = parser.parse_args(argv)
  if not args.episode:
    parser.error("provide an episode directory or set DATA_PATH")
  try:
    print_report(analyze(args.episode))
  except (ValueError, OSError) as error:
    parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
  main()
