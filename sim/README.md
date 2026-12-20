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

Batch run:

```bash
./collect_sim_data.sh
```

This script collects across maps/weather, then runs `post_process_clip.py` per dataset so `predicted_poses.npy` and `pose_metrics.json` get written too.

## Replay

Replay dataset:

```bash
DATA_PATH="../collected_data/1/" RENDER=False ./replay.py
```

Replay shows:

- RGB video
- semantic segmentation
- 3D normalized ground-truth path
- 3D normalized predicted path when `predicted_poses.npy` exists
- projected ground-truth future path on RGB frame in green
- projected predicted future path on RGB frame in red when `predicted_poses.npy` exists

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
- `replay.py` accepts string boolean `RENDER=False`/unset.
- `post_process_clip.py` currently accepts standard string boolean values for `RENDER`.
- Visual odometry lives in `../visual_odometry/monocular.py` and runs frame-by-frame.
- Sensor fusion lives in `../sensor_fusion/ekf.py`.
