import os
import sys
import json
import cv2
import numpy as np
from pathlib import Path

from tqdm import trange

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from carla_config import (
  FIXED_DELTA_SECONDS,
  IMG_WIDTH,
  IMG_HEIGHT,
)
from helpers import *
from display3d import Display3D
from utils.coordinates import LocalCoord
from sensor_fusion import PoseEKF, compute_pose_metrics, pose_to_display_transform
from visual_odometry import (
  VisualOdometry,
  draw_keypoints,
  draw_optical_flow,
)
from sensor_fusion.ekf import euler_to_rotation_matrix_rad, integrate_body_rotation


DATA_PATH = os.getenv("DATA_PATH", None)
if DATA_PATH is None:
  print("Usage: DATA_PATH=<path_to_data> python post_process_clip.py")

RENDER = os.getenv("RENDER", "0").lower() not in ("0", "false", "no", "off", "")

# Edit these constants directly when tuning post-processing.
ODOMETRY_DT = FIXED_DELTA_SECONDS
ODOMETRY_WHEELBASE_M = 2.875
ODOMETRY_MAX_STEER_DEG = 35.0
IMU_GRAVITY_MPS2 = 9.81
IMU_ACCEL_MAX_MPS2 = 100.0
VO_ENABLED = True
VO_IMAGE_SCALE = 0.5
VO_MAX_FEATURES = 2000
VO_MATCH_RATIO = 0.75
VO_MAX_HAMMING_DISTANCE = 32
VO_MIN_INLIERS = 20
VO_RANSAC_THRESHOLD = 1.0
PRINT_FRAME_DATA = False


def load_array(path, mmap_mode=None):
  if not Path(path).exists():
    raise FileNotFoundError(path)
  return np.load(path, mmap_mode=mmap_mode)

def load_data(path):
  video_path = os.path.join(path, "video.hevc")
  steers_path = os.path.join(path, "steering_angles.npy")
  speeds_path = os.path.join(path, "speeds.npy")
  poses_path = os.path.join(path, "poses.npy")
  imu_path = os.path.join(path, "imu.npy")
  gnss_path = os.path.join(path, "gnss.npy")

  return {
    "video_path": video_path,
    "steers": load_array(steers_path),
    "speeds": load_array(speeds_path),
    "poses": load_array(poses_path),
    "imu": load_array(imu_path),
    "gnss": load_array(gnss_path),
    "camera_calibration": load_camera_calibration(path),
  }

def print_frame_data(frame_idx, arrays):
  throttle = arrays.get("throttles")
  throttle_str = "N/A" if throttle is None else f"{float(throttle[frame_idx]):.6f}"
  print(f"[frame {frame_idx}]")
  print(f"pose [x y z roll pitch yaw]: {arrays['poses'][frame_idx]}")
  print(f"steering_angle: {float(arrays['steers'][frame_idx]):.6f}")
  print(f"throttle: {throttle_str}")
  print(f"speed_mps: {float(arrays['speeds'][frame_idx]):.6f}")
  print(f"imu [acc xyz gyro xyz compass]: {arrays['imu'][frame_idx]}")
  print(f"gnss [lat lon alt]: {arrays['gnss'][frame_idx]}")


def wrap_angle_deg(angle_deg):
  return (float(angle_deg) + 180.0) % 360.0 - 180.0


def zero_start_pose_stream(raw_poses):
  raw_poses = np.asarray(raw_poses, dtype=np.float32)
  zeroed = raw_poses.copy()
  initial_rot = carla_euler_to_rotation_matrix(zeroed[0, 3], zeroed[0, 4], zeroed[0, 5])
  zeroed[:, :3] = (zeroed[:, :3] - zeroed[0, :3]) @ initial_rot
  for i, pose in enumerate(raw_poses):
    zeroed[i, 3:6] = rotation_matrix_to_carla_rpy(initial_rot.T @ carla_euler_to_rotation_matrix(*pose[3:6]))
  return zeroed


def gnss_poses_from_measurements(gnss_data, reference_pose):
  gnss_data = np.asarray(gnss_data, dtype=np.float64)
  converter = LocalCoord.from_geodetic(gnss_data[0])
  ned_positions = converter.geodetic2ned(gnss_data)
  carla_positions = np.column_stack((ned_positions[:, 1], -ned_positions[:, 0], -ned_positions[:, 2]))

  gnss_poses = np.zeros((len(gnss_data), 6), dtype=np.float32)
  gnss_poses[:, :3] = carla_positions.astype(np.float32)
  gnss_poses[:, 3] = float(reference_pose[3])
  gnss_poses[:, 4] = float(reference_pose[4])
  gnss_poses[:, 5] = float(reference_pose[5])
  return gnss_poses


# assumes bicycle model kinematics
def pose_from_odometry(curr_pose, steering_angle, speed_mps, dt):
  x, y, z, roll, pitch, yaw_deg = curr_pose
  yaw = np.deg2rad(float(yaw_deg))
  steer = np.clip(float(steering_angle), -1.0, 1.0)
  steering_rad = steer * np.deg2rad(ODOMETRY_MAX_STEER_DEG)
  distance = float(speed_mps) * float(dt)

  if abs(steering_rad) < 1e-6:
    next_x = x + distance * np.cos(yaw)
    next_y = y + distance * np.sin(yaw)
    next_yaw = yaw
  else:
    yaw_rate = float(speed_mps) / ODOMETRY_WHEELBASE_M * np.tan(steering_rad)
    next_yaw = yaw + yaw_rate * float(dt)

    if abs(yaw_rate) < 1e-6:
      next_x = x + distance * np.cos(yaw)
      next_y = y + distance * np.sin(yaw)
    else:
      turn_radius = float(speed_mps) / yaw_rate
      next_x = x + turn_radius * (np.sin(next_yaw) - np.sin(yaw))
      next_y = y - turn_radius * (np.cos(next_yaw) - np.cos(yaw))

  return np.array([next_x, next_y, z, roll, pitch, np.rad2deg(next_yaw)], dtype=np.float32)


def imu_pose_from_measurement(curr_pose, curr_velocity, imu, dt, gravity_direction=None):
  curr_pose = np.asarray(curr_pose, dtype=np.float64)
  curr_velocity = np.asarray(curr_velocity, dtype=np.float64)

  roll_deg, pitch_deg, yaw_deg = curr_pose[3:6]
  gyro = np.asarray([imu[3], imu[4], imu[5]], dtype=np.float64)
  accel_body = np.asarray([imu[0], imu[1], imu[2]], dtype=np.float64)

  rotation = carla_euler_to_rotation_matrix(roll_deg, pitch_deg, yaw_deg)
  rotation = integrate_body_rotation(rotation, gyro, dt)
  roll_deg, pitch_deg, yaw_deg = rotation_matrix_to_carla_rpy(rotation)
  if gravity_direction is None:
    gravity_direction = np.array([0., 0., 1.])
  world_accel = np.zeros(3)
  if np.isfinite(accel_body).all() and np.linalg.norm(accel_body) <= IMU_ACCEL_MAX_MPS2:
    world_accel = rotation @ accel_body - IMU_GRAVITY_MPS2 * gravity_direction
  next_velocity = curr_velocity + world_accel * dt
  next_position = curr_pose[:3] + next_velocity * dt

  return (
    np.array([
      next_position[0],
      next_position[1],
      next_position[2],
      roll_deg,
      pitch_deg,
      yaw_deg,
    ], dtype=np.float32),
    next_velocity,
  )


def imu_poses_from_measurements(imu_data, dt, gravity_direction=None):
  imu_poses = np.zeros((len(imu_data), 6), dtype=np.float32)
  velocity = np.zeros(3, dtype=np.float64)
  for frame_idx in range(1, len(imu_poses)):
    imu_poses[frame_idx], velocity = imu_pose_from_measurement(
      imu_poses[frame_idx - 1],
      velocity,
      imu_data[frame_idx],
      dt,
      gravity_direction,
    )
  return imu_poses


def camera_pose_to_vehicle_pose(camera_pose, calibration=None):
  """Convert VO camera-relative pose to vehicle-relative pose via rigid extrinsics."""
  if calibration is None:
    calibration = DEFAULT_CAMERA_CALIBRATION
  camera_pose = np.asarray(camera_pose, dtype=np.float64)
  mount = np.eye(4, dtype=np.float64)
  mount[:3, :3] = carla_euler_to_rotation_matrix(*calibration["mount_rpy_deg"])
  mount[:3, 3] = calibration["mount_xyz_m"]

  # VO already maps CV axes to forward/right/up, and returns standard Euler angles.
  vo_transform = np.eye(4, dtype=np.float64)
  vo_transform[:3, :3] = euler_to_rotation_matrix_rad(*np.radians(camera_pose[3:6]))
  vo_transform[:3, 3] = camera_pose[:3]
  vehicle_transform = mount @ vo_transform @ np.linalg.inv(mount)
  rpy = rotation_matrix_to_carla_rpy(vehicle_transform[:3, :3])
  return np.concatenate((vehicle_transform[:3, 3], rpy)).astype(np.float32)


def odometry_from_controls(steering_angles, speeds_mps, dt):
  odometry_poses = np.zeros((len(speeds_mps), 6), dtype=np.float32)
  for frame_idx in range(1, len(odometry_poses)):
    odometry_poses[frame_idx] = pose_from_odometry(
      odometry_poses[frame_idx - 1],
      steering_angles[frame_idx - 1],
      speeds_mps[frame_idx - 1],
      dt,
    )
  return odometry_poses


if __name__ == "__main__":
  print(f"[*] Replay data: {DATA_PATH}")
  source_fingerprints = prediction_source_fingerprints(DATA_PATH)
  data = load_data(DATA_PATH)

  cap = cv2.VideoCapture(data["video_path"])
  if not cap.isOpened():
    raise RuntimeError(f"Could not open HEVC video: {data['video_path']}")

  total_frames = frame_count(cap, data)
  max_frames = os.getenv("MAX_FRAMES")
  if max_frames is not None:
    total_frames = min(total_frames, int(max_frames))
  lookahead = int(os.getenv("LOOKAHEAD", DEFAULT_LOOKAHEAD))
  print(f"[*] Total replay frames: {total_frames}")

  ground_truth_poses = zero_start_pose_stream(data["poses"])
  gravity_direction = carla_euler_to_rotation_matrix(*data["poses"][0, 3:6]).T @ np.array([0., 0., 1.])
  display_poses, display_path, pose_scale = normalize_poses(ground_truth_poses)
  print(f"[*] Pose scale: {pose_scale:.6f} display units per CARLA unit")

  odometry_poses = zero_start_pose_stream(odometry_from_controls(data["steers"], data["speeds"], ODOMETRY_DT))
  odometry_display_poses, odometry_display_path, odometry_pose_scale = normalize_poses(odometry_poses)
  print(f"[*] Odometry pose scale: {odometry_pose_scale:.6f} display units per odometry unit")

  imu_poses = imu_poses_from_measurements(data["imu"], ODOMETRY_DT, gravity_direction)
  imu_display_poses, imu_display_path, imu_pose_scale = normalize_poses(imu_poses)
  print(f"[*] IMU pose scale: {imu_pose_scale:.6f} display units per IMU unit")

  gnss_poses = zero_start_pose_stream(gnss_poses_from_measurements(data["gnss"], data["poses"][0]))
  gnss_display_poses, gnss_display_path, gnss_pose_scale = normalize_poses(gnss_poses)
  print(f"[*] GNSS pose scale: {gnss_pose_scale:.6f} display units per GNSS unit")

  vo_display_poses = []
  predicted_poses = []
  predicted_display_poses = []
  ekf = PoseEKF(
    ODOMETRY_DT,
    ODOMETRY_WHEELBASE_M,
    ODOMETRY_MAX_STEER_DEG,
    IMU_GRAVITY_MPS2,
    IMU_ACCEL_MAX_MPS2,
    gravity_direction,
  )

  if VO_ENABLED:
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if video_width <= 0 or video_height <= 0:
      video_width, video_height = IMG_WIDTH, IMG_HEIGHT
    fx, fy, cx, cy = camera_intrinsics(video_width, video_height, data["camera_calibration"]["fov_deg"])
    camera_matrix = np.array([
      [fx, 0.0, cx],
      [0.0, fy, cy],
      [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    vo = VisualOdometry(
      camera_matrix,
      image_scale=VO_IMAGE_SCALE,
      max_features=VO_MAX_FEATURES,
      ratio=VO_MATCH_RATIO,
      max_hamming_distance=VO_MAX_HAMMING_DISTANCE,
      min_inliers=VO_MIN_INLIERS,
      ransac_threshold=VO_RANSAC_THRESHOLD,
    )
    print("[*] Visual odometry enabled")

  display_3d = None
  if RENDER:
    display_3d = Display3D(DISPLAY_3D_W, DISPLAY_3D_H, max_frames=total_frames)

  progress = trange(total_frames, desc="Post-process", unit="frame")
  try:
    for frame_idx in progress:
      ret, frame = cap.read()
      if not ret:
        print(f"[!] Video ended at frame {frame_idx}")
        break

      if PRINT_FRAME_DATA:
        print_frame_data(frame_idx, data)

      if VO_ENABLED:
        speed = None if frame_idx == 0 else data["speeds"][frame_idx - 1]
        vo_camera_pose, vo_debug = vo.step(frame, speed_mps=speed, dt=ODOMETRY_DT)
        vo_pose = camera_pose_to_vehicle_pose(vo_camera_pose, data["camera_calibration"])
        vo_display_poses.append(pose_to_display_transform(vo_pose, pose_scale))
        frame = draw_optical_flow(frame, vo_debug["flow_prev"], vo_debug["flow_curr"], line_color=(255, 0, 0), point_color=(0, 255, 255))
        frame = draw_keypoints(frame, vo_debug["keypoints"], color=(0, 255, 255), radius=2)

      if frame_idx > 0:
        ekf.predict(data["steers"][frame_idx - 1], data["speeds"][frame_idx - 1], data["imu"][frame_idx])
      ekf.update_gnss(gnss_poses[frame_idx])
      if VO_ENABLED and vo_debug["inliers"] >= VO_MIN_INLIERS:
        ekf.update_visual_odometry(vo_pose)
      predicted_pose = ekf.pose()
      predicted_poses.append(predicted_pose)
      predicted_display_poses.append(pose_to_display_transform(predicted_pose, pose_scale))

      predicted_error_m = float(np.linalg.norm(predicted_pose[:3] - ground_truth_poses[frame_idx, :3]))
      progress.set_postfix(
        vo_inliers=vo_debug["inliers"] if VO_ENABLED else 0,
        pred_err=f"{predicted_error_m:.2f}m",
      )

      if display_3d is not None:
        display_3d.draw(display_poses, display_path, frame_idx, stream_id="ground_truth")
        display_3d.draw(odometry_display_poses, path=None, frame_idx=frame_idx, color=(0.0, 0.4, 1.0), stream_id="odometry")
        display_3d.draw(imu_display_poses, path=None, frame_idx=frame_idx, color=(1.0, 0.0, 1.0), stream_id="imu")
        display_3d.draw(gnss_display_poses, path=None, frame_idx=frame_idx, color=(1.0, 1.0, 0.0), stream_id="gnss")
        if vo_display_poses:
          display_3d.draw(np.asarray(vo_display_poses), path=None, frame_idx=frame_idx, color=(0.0, 1.0, 1.0), stream_id="visual_odometry")
        if predicted_display_poses:
          display_3d.draw(np.asarray(predicted_display_poses), path=None, frame_idx=frame_idx, color=(1.0, 0.0, 0.0), stream_id="predicted")

      if RENDER:
        cv2.imshow("DISPLAY 2D", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
          break

  finally:
    progress.close()
    cap.release()
    cv2.destroyAllWindows()

  predicted_poses = np.asarray(predicted_poses, dtype=np.float32)
  metrics = compute_pose_metrics(predicted_poses, ground_truth_poses)
  predicted_path = os.path.join(DATA_PATH, "predicted_poses.npy")
  metrics_path = os.path.join(DATA_PATH, "pose_metrics.json")
  metadata_path = os.path.join(DATA_PATH, "predicted_poses.json")
  if prediction_source_fingerprints(DATA_PATH) != source_fingerprints:
    raise RuntimeError("Recording inputs changed during post-processing; predictions were not saved")
  if os.path.exists(metadata_path):
    os.remove(metadata_path)
  np.save(predicted_path, predicted_poses)
  digest = file_sha256(predicted_path)
  with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump({"version": 2, "frame": "initial_vehicle_carla", "rotation": "carla_rpy_deg", "sha256": digest, "sources": source_fingerprints}, f, indent=2)
  with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

  print(f"[+] Predicted poses: {predicted_path}")
  print(f"[+] Pose metrics: {metrics_path}")
  if metrics["frames"] > 0:
    print("[*] Pose metrics summary")
    print(f"translation_rmse_m: {metrics['translation_rmse_m']:.6f}")
    print(f"translation_mae_m: {metrics['translation_mae_m']:.6f}")
    print(f"final_translation_error_m: {metrics['final_translation_error_m']:.6f}")
    print(f"yaw_rmse_deg: {metrics['yaw_rmse_deg']:.6f}")
