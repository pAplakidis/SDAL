import json
import hashlib
import math
from pathlib import Path
import cv2
import numpy as np

import carla

try:
  from .carla_config import (
    CAMERA_FOV_DEG,
    CAMERA_MOUNT_RPY_DEG,
    CAMERA_MOUNT_XYZ_M,
  )
except ImportError:
  from carla_config import (
    CAMERA_FOV_DEG,
    CAMERA_MOUNT_RPY_DEG,
    CAMERA_MOUNT_XYZ_M,
  )


# Historical SDAL clips were recorded with these camera settings before
# per-recording calibration metadata was written.
DEFAULT_CAMERA_CALIBRATION = {
  "fov_deg": 70.0,
  "mount_xyz_m": (1.8, 0.0, 1.7),
  "mount_rpy_deg": (0.0, 0.0, 0.0),
}


def load_camera_calibration(data_path):
  """Load a recording's camera calibration, or legacy SDAL defaults."""
  calibration_path = Path(data_path) / "camera_calibration.json"
  if not calibration_path.exists():
    return dict(DEFAULT_CAMERA_CALIBRATION)

  with calibration_path.open("r", encoding="utf-8") as calibration_file:
    metadata = json.load(calibration_file)

  def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
      raise ValueError("expected a finite number")
    return float(value)

  def vector(value, length):
    if not isinstance(value, list) or len(value) != length:
      raise ValueError(f"expected an array of {length} numbers")
    return tuple(number(item) for item in value)

  try:
    if not isinstance(metadata, dict) or not isinstance(metadata.get("vehicle_relative_mount"), dict):
      raise ValueError("expected an object with vehicle_relative_mount")
    mount = metadata["vehicle_relative_mount"]
    fov = number(metadata["horizontal_fov_deg"])
    if not 0.0 < fov < 180.0:
      raise ValueError("horizontal_fov_deg must be between 0 and 180")
    translation = vector(mount["translation_m"], 3)
    rotation = vector(mount["rotation_rpy_deg"], 3)
    if "resolution" in metadata:
      resolution = metadata["resolution"]
      if not isinstance(resolution, dict):
        raise ValueError("resolution must be an object")
      for key in ("width", "height"):
        value = resolution[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
          raise ValueError(f"resolution {key} must be a positive integer")
    if "intrinsic_matrix" in metadata:
      matrix = metadata["intrinsic_matrix"]
      if not isinstance(matrix, list) or len(matrix) != 3:
        raise ValueError("intrinsic_matrix must have three rows")
      matrix = [vector(row, 3) for row in matrix]
      if matrix[0][0] <= 0 or matrix[1][1] <= 0:
        raise ValueError("intrinsic focal lengths must be positive")
  except (KeyError, ValueError, TypeError) as error:
    raise ValueError(f"Invalid camera calibration {calibration_path}: {error}") from error

  return {"fov_deg": fov, "mount_xyz_m": translation, "mount_rpy_deg": rotation}


def file_sha256(path):
  digest = hashlib.sha256()
  with Path(path).open("rb") as source:
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def prediction_source_fingerprints(data_path):
  """Fingerprint every recording input used to produce predictions."""
  path = Path(data_path)
  names = ("poses.npy", "steering_angles.npy", "speeds.npy", "imu.npy", "gnss.npy", "video.hevc")
  fingerprints = {name: file_sha256(path / name) for name in names}
  calibration = path / "camera_calibration.json"
  fingerprints[calibration.name] = file_sha256(calibration) if calibration.exists() else None
  return fingerprints


DESIRE = {
  0: "forward",
  1: "right",
  2: "left"
}

# in carla.LightState enum, the 4th and 5th bit represent the blinkers (on/off)
RIGHT_BLINKER_POS = 4
LEFT_BLINKER_POS = 5

"""
Town01  A small, simple town with a river and several bridges.
Town02	A small simple town with a mixture of residential and commercial buildings.
Town03	A larger, urban map with a roundabout and large junctions.
Town04	A small town embedded in the mountains with a special "figure of 8" infinite highway.
Town05	Squared-grid town with cross junctions and a bridge. It has multiple lanes per direction. Useful to perform lane changes.
Town06	Long many lane highways with many highway entrances and exits. It also has a Michigan left.
Town07	A rural environment with narrow roads, corn, barns and hardly any traffic lights.

NOTE: maps >7 not found
Town08	Secret "unseen" town used for the Leaderboard challenge
Town09	Secret "unseen" town used for the Leaderboard challenge
Town10	A downtown urban environment with skyscrapers, residential buildings and an ocean promenade.
Town11	A Large Map that is undecorated. Serves as a proof of concept for the Large Maps feature.
Town12	A Large Map with numerous different regions, including high-rise, residential and rural environments.
"""
MAPS = [
  "Town01_Opt",
  "Town02_Opt",
  "Town03_Opt",
  "Town04_Opt",
  "Town05_Opt",
  "Town06_Opt",
  "Town07_Opt"
]

WEATHERS = {
  "ClearNoon": carla.WeatherParameters.ClearNoon,
  "CloudyNoon": carla.WeatherParameters.CloudyNoon,
  "WetNoon": carla.WeatherParameters.WetNoon,
  "WetCloudyNoon": carla.WeatherParameters.WetCloudyNoon,
  "MidRainyNoon": carla.WeatherParameters.MidRainyNoon,
  "HardRainNoon": carla.WeatherParameters.HardRainNoon,
  "SoftRainNoon": carla.WeatherParameters.SoftRainNoon,
  "ClearSunset": carla.WeatherParameters.ClearSunset,
  "CloudySunset": carla.WeatherParameters.CloudySunset,
  "WetSunset": carla.WeatherParameters.WetSunset,
  "WetCloudySunset": carla.WeatherParameters.WetCloudySunset,
  "MidRainSunset": carla.WeatherParameters.MidRainSunset,
  "HardRainSunset": carla.WeatherParameters.HardRainSunset,
  "SoftRainSunset": carla.WeatherParameters.SoftRainSunset,
  "ClearNight": carla.WeatherParameters(cloudiness=0.0,
                                   precipitation=0.0,
                                   sun_altitude_angle=-20.0),
  "CloudyNight": carla.WeatherParameters(cloudiness=80.0,
                                   precipitation=0.0,
                                   sun_altitude_angle=-20.0),
  "HardRainNight": carla.WeatherParameters(cloudiness=80.0,
                                   precipitation=50.0,
                                   sun_altitude_angle=-20.0),
  "SoftRainNight": carla.WeatherParameters(cloudiness=80.0,
                                   precipitation=25.0,
                                   sun_altitude_angle=-20.0)
}


def carla_image_to_bgr(image):
  array = np.frombuffer(image.raw_data, dtype=np.uint8)
  array = array.reshape((image.height, image.width, 4))
  return array[:, :, :3].copy() # CARLA RGB camera actually gives BGRA byte order.

def render_img(img):
  cv2.imshow("CARLA Collector", img)
  if cv2.waitKey(1) & 0xFF == 27:
    raise KeyboardInterrupt


def euler_to_rotation_matrix(roll_deg, pitch_deg, yaw_deg):
  """Standard Rz(yaw) Ry(pitch) Rx(roll), with angles in degrees."""
  roll = math.radians(float(roll_deg))
  pitch = math.radians(float(pitch_deg))
  yaw = math.radians(float(yaw_deg))

  cr, sr = math.cos(roll), math.sin(roll)
  cp, sp = math.cos(pitch), math.sin(pitch)
  cy, sy = math.cos(yaw), math.sin(yaw)

  rx = np.array([
    [1.0, 0.0, 0.0],
    [0.0, cr, -sr],
    [0.0, sr, cr],
  ])
  ry = np.array([
    [cp, 0.0, sp],
    [0.0, 1.0, 0.0],
    [-sp, 0.0, cp],
  ])
  rz = np.array([
    [cy, -sy, 0.0],
    [sy, cy, 0.0],
    [0.0, 0.0, 1.0],
  ])
  return rz @ ry @ rx


def carla_euler_to_rotation_matrix(roll_deg, pitch_deg, yaw_deg):
  """CARLA RPY in degrees: Rz(yaw) Ry(-pitch) Rx(-roll)."""
  return euler_to_rotation_matrix(-float(roll_deg), -float(pitch_deg), yaw_deg)


def rotation_matrix_to_carla_rpy(rotation):
  rotation = np.asarray(rotation, dtype=np.float64)
  pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
  if abs(math.cos(pitch)) > 1e-8:
    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
  else:
    roll = 0.0
    yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
  return np.degrees([-roll, -pitch, yaw])


def display_rotation(rotation):
  # Frustum geometry faces -Z, with +Y up and +X right.
  world_to_display = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
  frustum_to_vehicle = np.array([[0., 0., -1.], [1., 0., 0.], [0., 1., 0.]])
  return world_to_display @ rotation @ frustum_to_vehicle


DISPLAY_3D_W = 960
DISPLAY_3D_H = 540
TARGET_PATH_EXTENT = 50.0
DEFAULT_LOOKAHEAD = 200
CAMERA_OFFSET_CARLA = np.asarray(CAMERA_MOUNT_XYZ_M, dtype=np.float64)


def normalize_poses(raw_poses, target_extent=TARGET_PATH_EXTENT):
  positions = raw_poses[:, :3].astype(np.float64)
  relative = positions - positions[0]

  # CARLA/UE x,y,z -> display x,z,y. Invert y so forward motion looks right-handed.
  display_path = np.column_stack((relative[:, 0], relative[:, 2], -relative[:, 1]))
  extent = np.ptp(display_path, axis=0).max()
  scale = 1.0 if extent <= 0 else target_extent / extent
  display_path *= scale

  display_poses = []
  for pose_row, position in zip(raw_poses, display_path):
    transform = np.eye(4)
    transform[:3, :3] = display_rotation(carla_euler_to_rotation_matrix(pose_row[3], pose_row[4], pose_row[5]))
    transform[:3, 3] = position
    display_poses.append(transform)

  return np.asarray(display_poses), display_path, scale

# CARLA semantic segmentation label colors, BGR for OpenCV display.
CITYSCAPES_PALETTE_BGR = np.array([
  [0, 0, 0],        # 0 None
  [70, 70, 70],     # 1 Building
  [40, 40, 100],    # 2 Fence
  [80, 90, 55],     # 3 Other
  [60, 20, 220],    # 4 Pedestrian
  [153, 153, 153],  # 5 Pole
  [50, 234, 157],   # 6 RoadLine
  [128, 64, 128],   # 7 Road
  [232, 35, 244],   # 8 SideWalk
  [35, 142, 107],   # 9 Vegetation
  [142, 0, 0],      # 10 Vehicles
  [156, 102, 102],  # 11 Wall
  [0, 220, 220],    # 12 TrafficSign
  [180, 130, 70],   # 13 Sky
  [81, 0, 81],      # 14 Ground
  [100, 100, 150],  # 15 Bridge
  [140, 150, 230],  # 16 RailTrack
  [180, 165, 180],  # 17 GuardRail
  [30, 170, 250],   # 18 TrafficLight
  [160, 190, 110],  # 19 Static
  [50, 120, 170],   # 20 Dynamic
  [150, 60, 45],    # 21 Water
  [100, 170, 145],  # 22 Terrain
  [255, 255, 255],  # 23 Any
  [142, 0, 0],      # 24 Car
  [70, 0, 0],       # 25 Truck
  [100, 60, 0],     # 26 Bus
  [90, 0, 0],       # 27 Train
  [110, 0, 0],      # 28 Motorcycle
  [100, 80, 0],     # 29 Bicycle
], dtype=np.uint8)


def colorize_segmentation(labels):
  labels = np.asarray(labels, dtype=np.uint8)
  output = np.zeros(labels.shape + (3,), dtype=np.uint8)
  known = labels < len(CITYSCAPES_PALETTE_BGR)
  output[known] = CITYSCAPES_PALETTE_BGR[labels[known]]
  if np.any(~known):
    unknown = labels[~known]
    output[~known] = np.stack(
      ((unknown * 97) % 255, (unknown * 17) % 255, (unknown * 37) % 255),
      axis=1,
    )
  return output


def camera_intrinsics(width, height, fov_deg):
  focal = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
  return focal, focal, width / 2.0, height / 2.0

def frame_count(cap, arrays):
  counts = [len(value) for value in arrays.values() if isinstance(value, (list, tuple, np.ndarray))]
  video_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  if video_count > 0:
    counts.append(video_count)
  return min(counts)

def wrap_angle_deg(angle_deg):
  return (float(angle_deg) + 180.0) % 360.0 - 180.0
