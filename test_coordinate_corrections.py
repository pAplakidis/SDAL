"""Deterministic geometry checks; no CARLA server or recorded clip required."""

import importlib.util
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import h5py


# The simulation scripts use sibling imports when run from sim/.
SIM_DIR = str(Path(__file__).resolve().parent / "sim")
if SIM_DIR not in sys.path:
  sys.path.insert(0, SIM_DIR)

# helpers imports CARLA for weather presets even when only geometry is used.
# Keep geometry tests runnable without CARLA; the oracle test requires the real API.
HAS_CARLA = importlib.util.find_spec("carla") is not None
if HAS_CARLA:
  import carla
  import helpers
  import post_process_clip
  import replay
else:
  class _Weather:
    def __init__(self, **kwargs):
      pass

  for _name in ("ClearNoon", "CloudyNoon", "WetNoon", "WetCloudyNoon",
                "MidRainyNoon", "HardRainNoon", "SoftRainNoon", "ClearSunset",
                "CloudySunset", "WetSunset", "WetCloudySunset", "MidRainSunset",
                "HardRainSunset", "SoftRainSunset"):
    setattr(_Weather, _name, object())
  with patch.dict(sys.modules, {"carla": types.SimpleNamespace(WeatherParameters=_Weather)}):
    import helpers
    import post_process_clip
    import replay

from sensor_fusion.ekf import PoseEKF, euler_to_rotation_matrix_rad, pose_to_measurement
from utils.coordinates import LocalCoord
from visual_odometry.monocular import pose_row_from_cv_pose


def carla_rotation(roll, pitch, yaw):
  """Independent CARLA rotation formula, with angles in degrees."""
  r, p, y = np.deg2rad([roll, pitch, yaw])
  cr, sr = np.cos(r), np.sin(r)
  cp, sp = np.cos(p), np.sin(p)
  cy, sy = np.cos(y), np.sin(y)
  return np.array([
    [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
    [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
    [sp, -cp * sr, cp * cr],
  ])


class RotationTests(unittest.TestCase):
  def test_rotation_matches_carla_convention(self):
    for rpy in [(0, 0, 0), (0, 30, 0), (45, 0, 0), (0, 0, 90), (23, -17, 61)]:
      with self.subTest(rpy=rpy):
        expected = carla_rotation(*rpy)
        np.testing.assert_allclose(helpers.carla_euler_to_rotation_matrix(*rpy), expected, atol=1e-12)
        measurement = pose_to_measurement([0, 0, 0, *rpy])
        np.testing.assert_allclose(euler_to_rotation_matrix_rad(*measurement[3:]), expected, atol=1e-12)

  @unittest.skipUnless(HAS_CARLA, "CARLA Python API unavailable")
  def test_rotation_matches_carla_transform(self):
    for roll, pitch, yaw in [(0, 30, 0), (45, 0, 0), (0, 0, 90), (23, -17, 61)]:
      with self.subTest(roll=roll, pitch=pitch, yaw=yaw):
        transform = carla.Transform(carla.Location(), carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
        expected = np.asarray(transform.get_matrix(), dtype=float)[:3, :3]
        np.testing.assert_allclose(helpers.carla_euler_to_rotation_matrix(roll, pitch, yaw), expected, atol=2e-6)

  def test_standard_euler_rotation_uses_right_handed_axes(self):
    for rpy in [(90, 0, 0), (0, 90, 0), (23, -17, 61)]:
      with self.subTest(rpy=rpy):
        expected = carla_rotation(-rpy[0], -rpy[1], rpy[2])
        np.testing.assert_allclose(helpers.euler_to_rotation_matrix(*rpy), expected, atol=1e-12)


class ProjectionTests(unittest.TestCase):
  def test_downward_pitched_camera_projects_level_path_above_center(self):
    calibration = {"fov_deg": 90.0, "mount_xyz_m": (0, 0, 0), "mount_rpy_deg": (0, -30, 0)}
    poses = np.array([[0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0]], dtype=float)
    points = replay.project_path_to_image(poses, 0, 2, (400, 400, 3), calibration)
    np.testing.assert_array_equal(points, [[200, int(200 - 200 * math.tan(math.pi / 6))]])

  def test_predicted_path_uses_reference_camera_pose(self):
    calibration = {"fov_deg": 90.0, "mount_xyz_m": (0, 0, 0), "mount_rpy_deg": (0, 0, 0)}
    predicted = np.array([[10, 2, 0, 0, 0, 90]], dtype=float)
    reference = np.array([0, 0, 0, 0, 0, 0], dtype=float)
    points = replay.project_path_to_image(predicted, 0, 1, (400, 400, 3), calibration, camera_pose=reference)
    np.testing.assert_array_equal(points, [[240, 200]])


class PoseStreamTests(unittest.TestCase):
  def test_zero_start_and_reconstruction_use_rigid_rotations(self):
    poses = np.array([[12, -8, 3, 20, -15, 70],
                      [18, -3, 5, -12, 25, -160],
                      [10, -1, 4, 33, 5, 178]], dtype=np.float64)
    local = post_process_clip.zero_start_pose_stream(poses)
    np.testing.assert_allclose(local[0], np.zeros(6), atol=1e-5)
    initial_rotation = carla_rotation(*poses[0, 3:])
    for i in range(len(poses)):
      with self.subTest(frame=i):
        np.testing.assert_allclose(local[i, :3], initial_rotation.T @ (poses[i, :3] - poses[0, :3]), atol=2e-5)
        np.testing.assert_allclose(carla_rotation(*local[i, 3:]), initial_rotation.T @ carla_rotation(*poses[i, 3:]), atol=2e-6)
    reconstructed = replay.pose_stream_from_zero_start(local, poses)
    np.testing.assert_allclose(reconstructed[:, :3], poses[:, :3], atol=2e-5)
    for actual, expected in zip(reconstructed, poses):
      np.testing.assert_allclose(carla_rotation(*actual[3:]), carla_rotation(*expected[3:]), atol=2e-6)


class GNSSTests(unittest.TestCase):
  def test_north_east_down_maps_to_carla_south_east_up(self):
    converter = LocalCoord.from_geodetic([37.0, -122.0, 15.0])
    ned = np.array([[0, 0, 0], [10, 0, 0], [0, 20, 0], [0, 0, -5]], dtype=float)
    measurements = converter.ned2geodetic(ned)
    reference = np.array([3, 4, 5, 7, -8, 90], dtype=float)
    actual = post_process_clip.gnss_poses_from_measurements(measurements, reference)
    np.testing.assert_allclose(actual[:, :3], [[0, 0, 0], [0, -10, 0], [20, 0, 0], [0, 0, 5]], atol=2e-3)
    np.testing.assert_allclose(actual[:, 3:], np.tile(reference[3:], (4, 1)), atol=1e-6)


class StationaryIMUTests(unittest.TestCase):
  def test_tilted_stationary_pose_does_not_accelerate(self):
    pose = np.array([3, -2, 1, 23, -17, 61], dtype=float)
    body_gravity = carla_rotation(*pose[3:]).T @ np.array([0, 0, 9.81])
    imu = np.r_[body_gravity, [0, 0, 0]]
    actual, velocity = post_process_clip.imu_pose_from_measurement(pose, np.zeros(3), imu, 0.1)
    np.testing.assert_allclose(actual, pose, atol=2e-6)
    np.testing.assert_allclose(velocity, np.zeros(3), atol=1e-12)

    ekf = PoseEKF(dt=0.1, wheelbase_m=2.875, max_steer_deg=35,
                  gravity_mps2=9.81, accel_max_mps2=100)
    ekf.x[:6] = pose_to_measurement(pose)
    for _ in range(10):
      ekf.predict(0, 0, imu)
    np.testing.assert_allclose(ekf.pose(), pose, atol=2e-6)
    np.testing.assert_allclose(ekf.x[6:9], np.zeros(3), atol=1e-12)

  def test_tilted_initial_frame_gravity_compensation(self):
    gravity_direction = carla_rotation(23, -17, 61).T @ np.array([0., 0., 1.])
    imu = np.r_[9.81 * gravity_direction, [0, 0, 0]]
    stream = post_process_clip.imu_poses_from_measurements(np.tile(imu, (11, 1)), 0.1, gravity_direction)
    np.testing.assert_allclose(stream, np.zeros((11, 6)), atol=1e-6)

    ekf = PoseEKF(dt=0.1, wheelbase_m=2.875, max_steer_deg=35,
                  gravity_mps2=9.81, accel_max_mps2=100, gravity_direction=gravity_direction)
    for _ in range(10):
      ekf.predict(0, 0, imu)
    np.testing.assert_allclose(ekf.x, np.zeros(9), atol=1e-12)

  def test_rotating_tilted_sensor_uses_current_accelerometer_orientation(self):
    pose = np.array([3, -2, 1, 23, -17, 61], dtype=float)
    initial_rotation = carla_rotation(*pose[3:])
    ekf = PoseEKF(dt=0.1, wheelbase_m=2.875, max_steer_deg=35,
                  gravity_mps2=9.81, accel_max_mps2=100)
    ekf.x[:6] = pose_to_measurement(pose)
    velocity = np.zeros(3)
    for frame in range(1, 11):
      angle = frame * 0.1 * 0.4
      c, s = math.cos(angle), math.sin(angle)
      rotation = initial_rotation @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
      body_gravity = rotation.T @ np.array([0., 0., 9.81])
      imu = np.r_[body_gravity, [0.4, 0, 0]]
      pose, velocity = post_process_clip.imu_pose_from_measurement(pose, velocity, imu, 0.1)
      ekf.predict(0, 0, imu)
    np.testing.assert_allclose(velocity, np.zeros(3), atol=2e-6)
    np.testing.assert_allclose(pose[:3], [3, -2, 1], atol=2e-6)
    np.testing.assert_allclose(ekf.x[:3], [3, -2, 1], atol=1e-10)
    np.testing.assert_allclose(ekf.x[6:9], np.zeros(3), atol=1e-10)
    np.testing.assert_allclose(carla_rotation(*pose[3:]), rotation, atol=2e-7)


class EKFPredictionTests(unittest.TestCase):
  def test_bicycle_turn_uses_world_vertical_with_tilted_initial_frame(self):
    initial_world = carla_rotation(50, -40, 35)
    gravity_direction = initial_world.T @ np.array([0., 0., 1.])
    speed, steer, dt = 6.0, 0.6, 0.2
    yaw_rate = speed / 2.875 * math.tan(steer * math.radians(35))
    for gyro_scale, expected_scale in ((0.0, 0.5), (1.0, 1.0)):
      with self.subTest(gyro_scale=gyro_scale):
        ekf = PoseEKF(dt=dt, wheelbase_m=2.875, max_steer_deg=35,
                      gravity_mps2=9.81, accel_max_mps2=100,
                      gravity_direction=gravity_direction)
        angle = expected_scale * yaw_rate * dt
        c, s = math.cos(angle), math.sin(angle)
        world_yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        expected = initial_world.T @ world_yaw @ initial_world
        accel = expected.T @ (9.81 * gravity_direction)
        ekf.predict(steer, speed, np.r_[accel, gyro_scale * yaw_rate * gravity_direction])
        actual = euler_to_rotation_matrix_rad(*ekf.x[3:6])
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        np.testing.assert_allclose(actual @ gravity_direction, gravity_direction, atol=1e-12)
        self.assertAlmostEqual(ekf.x[8], 0.0, places=12)

  def test_vertical_forward_direction_falls_back_to_gyro(self):
    ekf = PoseEKF(dt=0.1, wheelbase_m=2.875, max_steer_deg=35,
                  gravity_mps2=9.81, accel_max_mps2=100,
                  gravity_direction=[1, 0, 0])
    ekf.predict(0.5, 5, [9.81, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(ekf.x[3:6], 0, atol=1e-12)

  def test_tilted_speed_projection_and_yaw_blend(self):
    ekf = PoseEKF(dt=0.2, wheelbase_m=2.875, max_steer_deg=35,
                  gravity_mps2=9.81, accel_max_mps2=100)
    roll, pitch, yaw = 0.5, -0.3, 0.8
    speed, steer, gyro_y = 6.0, 0.4, 0.7
    ekf.x[3:6] = [roll, pitch, yaw]
    start = carla_rotation(*np.rad2deg([-roll, -pitch, yaw]))
    angle = gyro_y * ekf.dt
    c, s = math.cos(angle), math.sin(angle)
    gyro_rotation = start @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    gyro_yaw = math.atan2(gyro_rotation[1, 0], gyro_rotation[0, 0])
    odom_rate = speed / 2.875 * math.tan(steer * math.radians(35))
    expected_yaw = yaw + 0.5 * (gyro_yaw - yaw + odom_rate * ekf.dt)
    ekf.predict(steer, speed, [0, 0, 9.81, 0, gyro_y, 0])
    np.testing.assert_allclose(ekf.x[:2], speed * start[:2, 0] * ekf.dt, atol=1e-12)
    self.assertAlmostEqual(ekf.x[5], expected_yaw, places=12)
    np.testing.assert_allclose(ekf.x[6:8], speed * math.cos(ekf.x[4]) *
                               np.array([math.cos(expected_yaw), math.sin(expected_yaw)]), atol=1e-12)


class EKFJacobianTests(unittest.TestCase):
  def test_covariance_matches_analytic_jacobian_with_zero_gyro(self):
    for yaw in (0.7, math.pi - 3e-7):
      with self.subTest(yaw=yaw):
        ekf = PoseEKF(dt=0.1, wheelbase_m=2.875, max_steer_deg=35,
                      gravity_mps2=9.81, accel_max_mps2=100)
        roll, pitch, speed = 0.3, -0.4, 5.0
        ekf.x = np.array([1., 2., 3., roll, pitch, yaw, 1., 2., 0.5])
        ekf.P = np.diag([0.3, 0.4, 0.5, 0.06, 0.07, 0.08, 0.9, 1., 1.1])
        accel = np.array([1.2, -0.7, 9.0])
        dt = ekf.dt
        jacobian = np.zeros((9, 9))
        jacobian[0, 0] = jacobian[1, 1] = jacobian[2, 2] = jacobian[8, 8] = 1
        jacobian[2, 8] = dt
        jacobian[3, 3] = jacobian[4, 4] = jacobian[5, 5] = 1
        jacobian[0, 4] = -speed * math.sin(pitch) * math.cos(yaw) * dt
        jacobian[1, 4] = -speed * math.sin(pitch) * math.sin(yaw) * dt
        jacobian[0, 5] = -speed * math.cos(pitch) * math.sin(yaw) * dt
        jacobian[1, 5] = speed * math.cos(pitch) * math.cos(yaw) * dt
        jacobian[6, 4] = -speed * math.sin(pitch) * math.cos(yaw)
        jacobian[7, 4] = -speed * math.sin(pitch) * math.sin(yaw)
        jacobian[6, 5] = -speed * math.cos(pitch) * math.sin(yaw)
        jacobian[7, 5] = speed * math.cos(pitch) * math.cos(yaw)
        jacobian[8, 3] = dt * math.cos(pitch) * (math.cos(roll) * accel[1] - math.sin(roll) * accel[2])
        jacobian[8, 4] = dt * (-math.cos(pitch) * accel[0] - math.sin(pitch) * (math.sin(roll) * accel[1] + math.cos(roll) * accel[2]))
        expected = jacobian @ ekf.P @ jacobian.T + ekf.Q
        ekf.predict(0, speed, np.r_[accel, [0, 0, 0]])
        np.testing.assert_allclose(ekf.P, expected, rtol=2e-7, atol=2e-9)

  def test_covariance_matches_independent_state_perturbations(self):
    for yaw, accel in ((0.8, [1.2, -0.7, 9.0]), (math.pi - 3e-7, [float("nan"), 0, 0])):
      with self.subTest(yaw=yaw, accel=accel):
        def make_filter(state):
          instance = PoseEKF(dt=0.1, wheelbase_m=2.875, max_steer_deg=35,
                             gravity_mps2=9.81, accel_max_mps2=100,
                             gravity_direction=carla_rotation(50, -40, 35).T @ np.array([0., 0., 1.]))
          instance.x = state.copy()
          return instance

        state = np.array([1., -2., 3., 0.3, -0.4, yaw, 1., -2., 0.5])
        imu = np.r_[accel, [0.3, -0.2, 0.4]]
        speed, steer = 5.0, 0.35
        step = 2e-5
        jacobian = np.zeros((9, 9))
        for i in range(9):
          delta = np.zeros(9)
          delta[i] = step
          plus, minus = make_filter(state + delta), make_filter(state - delta)
          plus.predict(steer, speed, imu)
          minus.predict(steer, speed, imu)
          difference = plus.x - minus.x
          difference[3:6] = (difference[3:6] + math.pi) % (2 * math.pi) - math.pi
          jacobian[:, i] = difference / (2 * step)
        ekf = make_filter(state)
        factor = np.eye(9) + 0.04 * np.arange(81).reshape(9, 9) / 81
        ekf.P = factor @ factor.T
        expected = jacobian @ ekf.P @ jacobian.T + ekf.Q
        ekf.predict(steer, speed, imu)
        np.testing.assert_allclose(ekf.P, expected, rtol=2e-6, atol=2e-8)


class ReplayMetadataTests(unittest.TestCase):
  def setUp(self):
    self.temp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp_dir.cleanup)
    self.path = Path(self.temp_dir.name)
    for name in ("poses", "desires", "steering_angles", "throttles", "speeds", "imu", "gnss"):
      np.save(self.path / f"{name}.npy", np.zeros((2, 6), dtype=np.float32))
    (self.path / "video.hevc").write_bytes(b"deterministic video fixture")
    with h5py.File(self.path / "segmentation.h5", "w") as segmentation:
      segmentation.create_dataset("labels", data=np.zeros((2, 1, 1), dtype=np.uint8))

  def load_dataset(self):
    dataset = replay.load_dataset(self.path)
    self.addCleanup(dataset["segmentation_file"].close)
    return dataset

  def write_predictions(self):
    prediction = np.array([[0, 0, 0, 0, 0, 0], [1, 2, 3, 10, 20, 30]], dtype=np.float32)
    path = self.path / "predicted_poses.npy"
    np.save(path, prediction)
    names = ("poses.npy", "steering_angles.npy", "speeds.npy", "imu.npy", "gnss.npy", "video.hevc")
    sources = {name: hashlib.sha256((self.path / name).read_bytes()).hexdigest() for name in names}
    calibration = self.path / "camera_calibration.json"
    sources[calibration.name] = hashlib.sha256(calibration.read_bytes()).hexdigest() if calibration.exists() else None
    return prediction, {"version": 2, "frame": "initial_vehicle_carla", "rotation": "carla_rpy_deg",
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "sources": sources}

  def write_metadata(self, metadata):
    (self.path / "predicted_poses.json").write_text(json.dumps(metadata), encoding="utf-8")

  def test_legacy_recording_uses_default_camera_calibration(self):
    dataset = self.load_dataset()
    self.assertIsNone(dataset["predicted_poses"])
    self.assertEqual(dataset["camera_calibration"], helpers.DEFAULT_CAMERA_CALIBRATION)

  def test_valid_prediction_and_camera_metadata_loaded(self):
    calibration = {"horizontal_fov_deg": 90, "vehicle_relative_mount": {
      "translation_m": [1, 2, 3], "rotation_rpy_deg": [4, -5, 6]}}
    (self.path / "camera_calibration.json").write_text(json.dumps(calibration), encoding="utf-8")
    prediction, metadata = self.write_predictions()
    self.write_metadata(metadata)
    dataset = self.load_dataset()
    np.testing.assert_array_equal(dataset["predicted_poses"], prediction)
    self.assertEqual(dataset["camera_calibration"], {"fov_deg": 90.0,
                     "mount_xyz_m": (1, 2, 3), "mount_rpy_deg": (4, -5, 6)})

  def test_invalid_camera_calibration_rejected_by_loader_and_replay(self):
    mount = {"translation_m": [1, 2, 3], "rotation_rpy_deg": [4, -5, 6]}
    valid = {"horizontal_fov_deg": 90, "vehicle_relative_mount": mount}
    invalid_cases = [
      {}, {**valid, "horizontal_fov_deg": 0}, {**valid, "horizontal_fov_deg": 180},
      {**valid, "horizontal_fov_deg": float("nan")}, {**valid, "horizontal_fov_deg": True},
      {**valid, "vehicle_relative_mount": {**mount, "translation_m": [1, 2]}},
      {**valid, "vehicle_relative_mount": {**mount, "rotation_rpy_deg": [0, float("inf"), 0]}},
      {**valid, "resolution": {"width": 0, "height": 100}},
      {**valid, "resolution": {"width": True, "height": 100}},
      {**valid, "intrinsic_matrix": [[0, 0, 0], [0, 1, 0], [0, 0, 1]]},
      {**valid, "intrinsic_matrix": [[1, 0], [0, 1], [0, 0]]},
    ]
    for metadata in invalid_cases:
      with self.subTest(metadata=metadata):
        (self.path / "camera_calibration.json").write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid camera calibration"):
          helpers.load_camera_calibration(self.path)
        with self.assertRaisesRegex(ValueError, "Invalid camera calibration"):
          replay.load_dataset(self.path)

  def test_missing_or_mismatched_prediction_metadata_rejected(self):
    _, metadata = self.write_predictions()
    with self.assertRaisesRegex(ValueError, "Unlabeled legacy predictions"):
      replay.load_dataset(self.path)
    for key, invalid in (("version", 1), ("frame", "world"), ("rotation", "other"), ("sha256", "0" * 64), ("sources", {})):
      with self.subTest(field=key):
        self.write_metadata({**metadata, key: invalid})
        with self.assertRaisesRegex(ValueError, "Invalid or mismatched prediction metadata"):
          replay.load_dataset(self.path)
    self.write_metadata(metadata)
    np.save(self.path / "predicted_poses.npy", np.ones((2, 6), dtype=np.float32))
    with self.assertRaisesRegex(ValueError, "Invalid or mismatched prediction metadata"):
      replay.load_dataset(self.path)

  def test_source_changes_invalidate_predictions(self):
    _, metadata = self.write_predictions()
    self.write_metadata(metadata)
    for name in ("poses.npy", "steering_angles.npy", "speeds.npy", "imu.npy", "gnss.npy", "video.hevc"):
      with self.subTest(source=name):
        source = self.path / name
        original = source.read_bytes()
        source.write_bytes(original + b"changed")
        try:
          with self.assertRaisesRegex(ValueError, "Invalid or mismatched prediction metadata"):
            replay.load_dataset(self.path)
        finally:
          source.write_bytes(original)
    calibration = self.path / "camera_calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    with self.assertRaisesRegex(ValueError, "Invalid or mismatched prediction metadata"):
      replay.load_dataset(self.path)
    _, metadata = self.write_predictions()
    self.write_metadata(metadata)
    calibration.write_text('{"horizontal_fov_deg": 80}', encoding="utf-8")
    with self.assertRaisesRegex(ValueError, "Invalid or mismatched prediction metadata"):
      replay.load_dataset(self.path)
    calibration.unlink()
    with self.assertRaisesRegex(ValueError, "Invalid or mismatched prediction metadata"):
      replay.load_dataset(self.path)


class VisualOdometryExtrinsicsTests(unittest.TestCase):
  def test_cv_up_stays_up_through_identity_mount(self):
    camera_pose = pose_row_from_cv_pose(np.array([0., -2., 0.]), np.eye(3))
    calibration = {"mount_xyz_m": (0, 0, 0), "mount_rpy_deg": (0, 0, 0)}
    actual = post_process_clip.camera_pose_to_vehicle_pose(camera_pose, calibration)
    np.testing.assert_allclose(actual, [0, 0, 2, 0, 0, 0], atol=1e-6)

  def test_mount_rotation_rotates_translation(self):
    calibration = {"mount_xyz_m": (0, 0, 0), "mount_rpy_deg": (0, 0, 90)}
    actual = post_process_clip.camera_pose_to_vehicle_pose([3, 0, 0, 0, 0, 0], calibration)
    np.testing.assert_allclose(actual, [0, 3, 0, 0, 0, 0], atol=1e-6)

  def test_camera_offset_induces_vehicle_translation_during_yaw(self):
    calibration = {"mount_xyz_m": (1, 0, 0), "mount_rpy_deg": (0, 0, 0)}
    actual = post_process_clip.camera_pose_to_vehicle_pose([0, 0, 0, 0, 0, 90], calibration)
    np.testing.assert_allclose(actual[:3], [1, -1, 0], atol=1e-6)
    np.testing.assert_allclose(carla_rotation(*actual[3:]), carla_rotation(0, 0, 90), atol=1e-6)


if __name__ == "__main__":
  unittest.main()
