import math

import numpy as np


def wrap_angle_rad(angle_rad):
  return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


def wrap_angle_deg(angle_deg):
  return (float(angle_deg) + 180.0) % 360.0 - 180.0


def euler_to_rotation_matrix_rad(roll, pitch, yaw):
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


def integrate_body_rotation(rotation, gyro, dt):
  """Integrate body-frame angular velocity as an SO(3) increment."""
  vector = np.asarray(gyro, dtype=np.float64) * dt
  angle = np.linalg.norm(vector)
  if angle < 1e-12:
    return rotation.copy()
  x, y, z = vector / angle
  skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
  return rotation @ (np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew))


def rotation_to_euler_rad(rotation):
  pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
  if abs(math.cos(pitch)) > 1e-8:
    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
  else:
    roll = 0.0
    yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
  return np.array([roll, pitch, yaw])


def pose_to_measurement(pose_row):
  pose_row = np.asarray(pose_row, dtype=np.float64)
  return np.array([
    pose_row[0],
    pose_row[1],
    pose_row[2],
    -math.radians(float(pose_row[3])),
    -math.radians(float(pose_row[4])),
    math.radians(float(pose_row[5])),
  ], dtype=np.float64)


def pose_to_display_transform(pose_row, scale):
  pose_row = np.asarray(pose_row, dtype=np.float64)
  transform = np.eye(4, dtype=np.float64)
  rotation = euler_to_rotation_matrix_rad(
    -math.radians(float(pose_row[3])),
    -math.radians(float(pose_row[4])),
    math.radians(float(pose_row[5])),
  )
  transform[:3, :3] = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]) @ rotation @ np.array([[0., 0., -1.], [1., 0., 0.], [0., 1., 0.]])
  transform[:3, 3] = np.array([
    pose_row[0],
    pose_row[2],
    -pose_row[1],
  ], dtype=np.float64) * float(scale)
  return transform


class PoseEKF:
  def __init__(
    self,
    dt,
    wheelbase_m,
    max_steer_deg,
    gravity_mps2,
    accel_max_mps2,
    gravity_direction=None,
  ):
    self.dt = float(dt)
    self.wheelbase_m = float(wheelbase_m)
    self.max_steer_rad = math.radians(float(max_steer_deg))
    self.gravity_mps2 = float(gravity_mps2)
    self.gravity_direction = np.array([0., 0., 1.]) if gravity_direction is None else np.asarray(gravity_direction, dtype=np.float64)
    gravity_norm = np.linalg.norm(self.gravity_direction)
    if self.gravity_direction.shape != (3,) or not np.isfinite(gravity_norm) or gravity_norm < 1e-12:
      raise ValueError("gravity_direction must be a finite nonzero 3-vector")
    self.gravity_direction = self.gravity_direction / gravity_norm
    self.accel_max_mps2 = float(accel_max_mps2)

    self.x = np.zeros(9, dtype=np.float64)
    self.P = np.diag([
      1.0, 1.0, 1.0,
      math.radians(5.0) ** 2,
      math.radians(5.0) ** 2,
      math.radians(5.0) ** 2,
      1.0, 1.0, 1.0,
    ])
    self.Q = np.diag([
      0.10 ** 2, 0.10 ** 2, 0.15 ** 2,
      math.radians(0.5) ** 2,
      math.radians(0.5) ** 2,
      math.radians(0.5) ** 2,
      0.30 ** 2, 0.30 ** 2, 0.50 ** 2,
    ])
    self.R_gnss = np.diag([2.0 ** 2, 2.0 ** 2, 4.0 ** 2])
    self.R_vo = np.diag([
      1.5 ** 2, 1.5 ** 2, 2.0 ** 2,
      math.radians(8.0) ** 2,
      math.radians(8.0) ** 2,
      math.radians(8.0) ** 2,
    ])

  def _wrap_state_angles(self):
    self.x[3] = wrap_angle_rad(self.x[3])
    self.x[4] = wrap_angle_rad(self.x[4])
    self.x[5] = wrap_angle_rad(self.x[5])

  def _transition(self, state, speed, gyro, accel_body, accel_valid, odom_yaw_rate):
    dt = self.dt
    result = state.copy()
    rotation = euler_to_rotation_matrix_rad(*state[3:6])
    result[:2] += speed * rotation[:2, 0] * dt
    result[2] += state[8] * dt
    current_rotation = integrate_body_rotation(rotation, gyro, dt)
    # Compare heading changes in the plane normal to world vertical, expressed
    # in the initial vehicle frame. Apply the odometry correction about that
    # same vertical; initial-frame Euler yaw is not world yaw on a slope.
    up = self.gravity_direction
    forward_before = rotation[:, 0] - up * np.dot(up, rotation[:, 0])
    forward_after = current_rotation[:, 0] - up * np.dot(up, current_rotation[:, 0])
    if np.linalg.norm(forward_before) > 1e-6 and np.linalg.norm(forward_after) > 1e-6:
      gyro_heading_delta = math.atan2(np.dot(up, np.cross(forward_before, forward_after)),
                                      np.dot(forward_before, forward_after))
      correction = 0.5 * wrap_angle_rad(odom_yaw_rate * dt - gyro_heading_delta)
      current_rotation = integrate_body_rotation(np.eye(3), up, correction) @ current_rotation
    # Near vertical forward direction, heading is undefined; keep gyro rotation.
    result[3:6] = rotation_to_euler_rad(current_rotation)
    if accel_valid:
      result[8] += (current_rotation @ accel_body - self.gravity_mps2 * self.gravity_direction)[2] * dt
    result[6:8] = speed * current_rotation[:2, 0]
    return result

  def predict(self, steering_angle, speed_mps, imu_row):
    speed = max(float(speed_mps), 0.0)
    steer = np.clip(float(steering_angle), -1.0, 1.0) * self.max_steer_rad

    imu_row = np.asarray(imu_row, dtype=np.float64)
    accel_body = imu_row[:3]
    gyro = imu_row[3:6]
    accel_valid = np.isfinite(accel_body).all() and np.linalg.norm(accel_body) <= self.accel_max_mps2

    odom_yaw_rate = 0.0
    if abs(steer) > 1e-6:
      odom_yaw_rate = speed / self.wheelbase_m * math.tan(steer)
    # Exact linear terms plus central differences for nonlinear angle terms.
    # Angular output differences must wrap across the +/-pi branch cut.
    F = np.zeros((9, 9), dtype=np.float64)
    F[0, 0] = F[1, 1] = F[2, 2] = F[8, 8] = 1.0
    F[2, 8] = self.dt
    epsilon = 1e-6
    for i in range(3, 6):
      plus, minus = self.x.copy(), self.x.copy()
      plus[i] += epsilon
      minus[i] -= epsilon
      difference = (self._transition(plus, speed, gyro, accel_body, accel_valid, odom_yaw_rate)
                    - self._transition(minus, speed, gyro, accel_body, accel_valid, odom_yaw_rate))
      difference[3:6] = (difference[3:6] + math.pi) % (2.0 * math.pi) - math.pi
      F[:, i] = difference / (2.0 * epsilon)

    self.x = self._transition(self.x, speed, gyro, accel_body, accel_valid, odom_yaw_rate)

    self._wrap_state_angles()
    self.P = F @ self.P @ F.T + self.Q

  def _update(self, measurement, H, R, angle_measurement_indices=()):
    z = np.asarray(measurement, dtype=np.float64)
    y = z - H @ self.x
    for measurement_idx in angle_measurement_indices:
      y[measurement_idx] = wrap_angle_rad(y[measurement_idx])

    S = H @ self.P @ H.T + R
    K = self.P @ H.T @ np.linalg.inv(S)
    self.x = self.x + K @ y
    I = np.eye(len(self.x), dtype=np.float64)
    self.P = (I - K @ H) @ self.P
    self._wrap_state_angles()

  def update_gnss(self, gnss_pose):
    H = np.zeros((3, 9), dtype=np.float64)
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    H[2, 2] = 1.0
    self._update(np.asarray(gnss_pose[:3], dtype=np.float64), H, self.R_gnss)

  def update_visual_odometry(self, vo_pose):
    H = np.zeros((6, 9), dtype=np.float64)
    for i in range(6):
      H[i, i] = 1.0
    self._update(pose_to_measurement(vo_pose), H, self.R_vo, angle_measurement_indices=(3, 4, 5))

  def pose(self):
    return np.array([
      self.x[0],
      self.x[1],
      self.x[2],
      -math.degrees(self.x[3]),
      -math.degrees(self.x[4]),
      math.degrees(self.x[5]),
    ], dtype=np.float32)


def compute_pose_metrics(predicted_poses, ground_truth_poses):
  predicted = np.asarray(predicted_poses, dtype=np.float64)
  ground_truth = np.asarray(ground_truth_poses, dtype=np.float64)
  count = min(len(predicted), len(ground_truth))
  if count == 0:
    return {"frames": 0}
  predicted = predicted[:count]
  ground_truth = ground_truth[:count]

  translation_delta = predicted[:, :3] - ground_truth[:, :3]
  translation_errors = np.linalg.norm(translation_delta, axis=1)
  orientation_delta = np.vectorize(wrap_angle_deg)(predicted[:, 3:6] - ground_truth[:, 3:6])

  return {
    "frames": int(count),
    "translation_rmse_m": float(np.sqrt(np.mean(translation_errors ** 2))),
    "translation_mae_m": float(np.mean(translation_errors)),
    "translation_max_m": float(np.max(translation_errors)),
    "final_translation_error_m": float(translation_errors[-1]),
    "x_rmse_m": float(np.sqrt(np.mean(translation_delta[:, 0] ** 2))),
    "y_rmse_m": float(np.sqrt(np.mean(translation_delta[:, 1] ** 2))),
    "z_rmse_m": float(np.sqrt(np.mean(translation_delta[:, 2] ** 2))),
    "roll_rmse_deg": float(np.sqrt(np.mean(orientation_delta[:, 0] ** 2))),
    "pitch_rmse_deg": float(np.sqrt(np.mean(orientation_delta[:, 1] ** 2))),
    "yaw_rmse_deg": float(np.sqrt(np.mean(orientation_delta[:, 2] ** 2))),
  }
