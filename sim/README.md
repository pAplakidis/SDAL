# SDAL Workflow

## Setup

1. Create/activate venv.
2. From repository root, install base deps (including vendored CARLA wheel):

```bash
python -m pip install -r requirements.txt
```

3. Install extra runtime deps used by replay/post-process as needed:

```bash
python -m pip install scipy scikit-image
```

4. Install CARLA 1.0 server under `$HOME/CARLA_1.0` or set `CARLA_ROOT` to its install directory.
   Vendored Python API wheel targets CPython 3.12 on Linux x86_64.
5. Run collection commands from `sim/` unless noted otherwise.

## Data Collection

Start CARLA server:

```bash
./start_carla.sh
```

Collect dataset:

```bash
OUT_PATH="../data/1/" MAP=0 WEATHER=CloudyNoon RENDER=0 ./carla_collector.py
```

To enable edge mode with a seed:

```bash
OUT_PATH="../data/2/" MAP=0 WEATHER=CloudyNoon RENDER=0 EDGE_MODE=1 SEED=42 ./carla_collector.py
```

The collector rejects an output directory containing any of its output artifacts. Incomplete runs can leave streams misaligned; check `metadata.json` for `status` and `streams_aligned` before using a run.

Collector writes:

- `video.hevc`
- `poses.npy`
- `desires.npy`
- `steering_angles.npy`
- `throttles.npy`
- `speeds.npy`
- `imu.npy`
- `gnss.npy`
- `segmentation.h5`
- `camera_calibration.json` (resolution, intrinsics, and vehicle-relative camera mount)

### Collection behavior

- Three RGB streams at 20 Hz, encoded as lossy HEVC with `libx265` at CRF 18: front `video.hevc`, left `video_left.hevc`, and right `video_right.hevc`. A soft target is 30 MB per 60-second RGB video; CRF encoding does not guarantee file size.
- Lossless semantic segmentation labels for each view: front `segmentation.h5`, left `segmentation_left.h5`, and right `segmentation_right.h5`. RGB video is lossy; segmentation labels are lossless.
- The front camera retains the current calibration. Side cameras are co-located with the front camera: left yaw offset is -45 degrees, right yaw offset is +45 degrees.
- `commands.npy` records road commands: `0` LaneFollow, `1` Left, `2` Straight, `3` Right, `4` ChangeLaneLeft, `5` ChangeLaneRight, and `255` unknown.
- `state.h5` and `metadata.json` record collection state and metadata.
- A `SEED` environment variable controls seeding. A fixed seed improves reproducibility but does not guarantee identical runs across CARLA versions, platforms, or simulator execution conditions.
- `EDGE_MODE` is opt-in. When enabled, CARLA Traffic Manager configures a 10% chance to ignore lights and a 10% chance to ignore signs for each NPC vehicle, not a fixed 10% of vehicles.
- The collector requests 100 walkers, with 30% running and a pedestrian crossing factor of 0.4.

Batch run:

```bash
./collect_sim_data.sh
```

This script collects across maps/weather, then runs `post_process_clip.py` per dataset so `predicted_poses.npy` and `pose_metrics.json` get written too.

### Color diagnostics

RGB output can currently appear washed-out; the cause of the color ambiguity is not yet established. No automatic color enhancement is applied.

To capture raw frames before video encoding for diagnosis:

```bash
OUT_PATH="../data/color_diagnostic/" MAP=0 WEATHER=CloudyNoon RENDER=0 COLOR_SAMPLE_INTERVAL=200 COLOR_SAMPLE_MAX=6 ./carla_collector.py
```

Sampling is disabled by default (`COLOR_SAMPLE_INTERVAL=0`). With the settings above, the collector samples zero-based frame indices 0, 200, 400, and so on, up to six frames per view. It writes raw BGR `.npy` arrays and `manifest.json` under `color_samples/`; the manifest records each sample's view, frame index, CARLA frame ID, timestamp, and filename.

Run the color sample analyzer from `sim/`:

```bash
python analyze_color_samples.py <episode-dir>
```

## Replay

Replay dataset:

```bash
DATA_PATH="../data/1/" RENDER_2D=1 RENDER_3D=0 ./replay.py
```

The 2D replay displays a six-panel 2x3 grid: left, front, and right RGB views across the top, with their semantic segmentation views below. The front RGB panel overlays the ground-truth future path in green and, when valid predictions exist, the predicted path in red.

`RENDER_2D` and `RENDER_3D` independently control the 2D grid and 3D normalized paths; both default to enabled. Set either to `0` or `False` to disable it. The 3D display includes the ground-truth path and the predicted path when valid `predicted_poses.npy` data exists.

Legacy front-only episodes replay with unavailable side panels shown in black. If any side-view file exists, replay requires both left and right video and segmentation files; incomplete sets, frame-count mismatches, and prematurely ended videos cause errors. Check `metadata.json` for collection status and alignment before replaying incomplete runs.

## Post Process

Post-process clip with wheel odometry, IMU, GNSS, visual odometry, and EKF sensor fusion:

```bash
DATA_PATH="../collected_data/1/" python post_process_clip.py
```

This script:

- replays RGB video
- draws GT, odometry, IMU, GNSS, visual odometry, and predicted EKF poses in 3D
- overlays visual odometry keypoints on 2D frame
- saves `predicted_poses.npy`
- saves `pose_metrics.json`

3D colors:

- ground truth: green
- odometry: blue
- IMU: magenta
- GNSS: yellow
- visual odometry: cyan
- predicted EKF poses: red

The EKF predicts from wheel odometry and IMU, then corrects with GNSS and valid visual odometry updates. Ground truth is only used for metrics.

## Workflow

1. Start CARLA server.
2. Collect dataset with `carla_collector.py`.
3. Replay raw data with `replay.py`.
4. Run `post_process_clip.py` for pose comparisons, visual odometry, and sensor fusion.

## Notes

- `carla_collector.py` expects `RENDER=0` or `RENDER=1`.
- `replay.py` uses `RENDER_2D` and `RENDER_3D` rather than `RENDER`.
- `post_process_clip.py` currently accepts standard string boolean values for `RENDER`.
- Visual odometry lives in `../visual_odometry/monocular.py` and runs frame-by-frame.
- Sensor fusion lives in `../sensor_fusion/ekf.py`.
