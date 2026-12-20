import json
import math
import os
import random
import sys
import uuid
from contextlib import ExitStack
from datetime import datetime, timezone
from tqdm import trange
from queue import Queue, Empty

import carla
import cv2
import h5py
import numpy as np

from carla_config import *
from helpers import *
from hevc_writer import HEVCWriter
try:
  from scenario_targeting import EpisodeMeasurements, SCENARIOS, motorway_roads, waypoint_at
except ModuleNotFoundError as error:
  if error.name != "scenario_targeting":
    raise
  from sim.scenario_targeting import EpisodeMeasurements, SCENARIOS, motorway_roads, waypoint_at


OUT_PATH = os.getenv("OUT_PATH")
if OUT_PATH is None:
  print("Usage: OUT_PATH=<output_path> MAP=<map_idx> python carla_collector.py")
  raise SystemExit(1)
os.makedirs(OUT_PATH, exist_ok=True)

RENDER = int(os.getenv("RENDER", 0))

MAP_NAME = os.getenv("MAP_NAME")
MAP = int(os.getenv("MAP", 0)) if not MAP_NAME else None
curr_map = MAP_NAME or MAPS[MAP]
HIGHWAY_MODE = os.getenv("HIGHWAY_MODE", "0") == "1"
EDGE_SCENARIO = os.getenv("EDGE_SCENARIO", "none").lower()
if EDGE_SCENARIO not in SCENARIOS:
  raise ValueError(f"Unknown EDGE_SCENARIO: {EDGE_SCENARIO}")
if HIGHWAY_MODE and curr_map.rsplit("/", 1)[-1] not in ("Town04", "Town06", "Town04_Opt", "Town06_Opt"):
  raise ValueError("HIGHWAY_MODE=1 requires Town04 or Town06")

WEATHER_KEY = os.getenv("WEATHER", "CloudyNoon")
WEATHER = WEATHERS[WEATHER_KEY]

VIDEO_ENCODER = os.getenv("VIDEO_ENCODER", "libx265")
VIDEO_CRF = int(os.getenv("VIDEO_CRF", 18))
VIDEO_PRESET = os.getenv("VIDEO_PRESET", "medium")
COLOR_SAMPLE_INTERVAL = int(os.getenv("COLOR_SAMPLE_INTERVAL", 0))
COLOR_SAMPLE_MAX = int(os.getenv("COLOR_SAMPLE_MAX", 6))
if COLOR_SAMPLE_INTERVAL < 0 or COLOR_SAMPLE_MAX < 0:
  raise ValueError("COLOR_SAMPLE_INTERVAL and COLOR_SAMPLE_MAX must be non-negative")
SEED = int(os.getenv("SEED", 0))
EDGE_MODE = os.getenv("EDGE_MODE", "false").lower() in ("1", "true", "yes", "on")
COMMANDS = {"LaneFollow": 0, "Left": 1, "Straight": 2, "Right": 3,
            "ChangeLaneLeft": 4, "ChangeLaneRight": 5, "Unknown": 255}
STATE_FIELDS = {
  "frame_id": ("u8", "CARLA simulation frame"), "timestamp": ("f8", "s, simulation elapsed"),
  "imu_timestamp": ("f8", "s, simulation elapsed"), "gnss_timestamp": ("f8", "s, simulation elapsed"),
  "throttle": ("f8", "0..1"), "pedal_acceleration": ("f8", "-1..1, throttle minus brake"),
  "steer": ("f8", "-1..1"), "brake": ("f8", "0..1"),
  "hand_brake": ("?", "boolean"), "reverse": ("?", "boolean"),
  "manual_gear_shift": ("?", "boolean"), "gear": ("i4", "gear index"),
  "speed_limit": ("f8", "km/h"), "speed": ("f8", "m/s"),
  "ego_x": ("f8", "m, CARLA world"), "ego_y": ("f8", "m, CARLA world"), "ego_z": ("f8", "m, CARLA world"),
  "ego_roll": ("f8", "degrees, CARLA world"), "ego_pitch": ("f8", "degrees, CARLA world"),
  "ego_yaw": ("f8", "degrees, CARLA world"),
  "velocity_x": ("f8", "m/s, CARLA world"), "velocity_y": ("f8", "m/s, CARLA world"),
  "velocity_z": ("f8", "m/s, CARLA world"),
  "acceleration_x": ("f8", "m/s^2, IMU sensor frame"), "acceleration_y": ("f8", "m/s^2, IMU sensor frame"),
  "acceleration_z": ("f8", "m/s^2, IMU sensor frame"),
  "rotation_rate_x": ("f8", "rad/s, IMU sensor frame"), "rotation_rate_y": ("f8", "rad/s, IMU sensor frame"),
  "rotation_rate_z": ("f8", "rad/s, IMU sensor frame"), "compass": ("f8", "rad, CARLA IMU compass"),
  "gnss_latitude": ("f8", "degrees"), "gnss_longitude": ("f8", "degrees"), "gnss_altitude": ("f8", "m"),
  "ego_latitude": ("f8", "degrees, map projection"), "ego_longitude": ("f8", "degrees, map projection"),
  "ego_altitude": ("f8", "m, map projection"),
  "waypoint_x": ("f8", "m, CARLA world"), "waypoint_y": ("f8", "m, CARLA world"),
  "waypoint_z": ("f8", "m, CARLA world"), "waypoint_roll": ("f8", "degrees"),
  "waypoint_pitch": ("f8", "degrees"), "waypoint_yaw": ("f8", "degrees"),
  "waypoint_latitude": ("f8", "degrees, map projection"),
  "waypoint_longitude": ("f8", "degrees, map projection"), "waypoint_altitude": ("f8", "m, map projection"),
  "waypoint_bearing": ("f8", "degrees clockwise from north, initial geodesic bearing"),
  "waypoint_geodesic_distance": ("f8", "m, spherical surface distance"),
  "waypoint_distance": ("f8", "m, 3D Euclidean"),
  "waypoint_heading_error": ("f8", "degrees, waypoint yaw minus ego yaw, wrapped"),
  "waypoint_road_id": ("i8", "CARLA road ID; -1 unavailable"),
  "waypoint_lane_id": ("i8", "CARLA lane ID; 0 unavailable"),
  "waypoint_is_junction": ("i1", "boolean; -1 unavailable"),
}


CAMERA_CALIBRATION_PATH = os.path.join(OUT_PATH, "camera_calibration.json")


actor_list = []
vehicles = []
walkers = []
walker_controllers = []
traffic_requested = None


def get_sensor_for_frame(queue, target_frame, timeout=5.0):
  while True:
    # print(f"waiting target={target_frame}, qsize={queue.qsize()}")

    try:
      data = queue.get(timeout=timeout)
    except Empty:
      raise RuntimeError(f"Timed out waiting for sensor frame {target_frame}")

    # print(f"target={target_frame}, received={data.frame}, timestamp={data.timestamp}")

    if data.frame == target_frame:
      return data

    if data.frame > target_frame:
      raise RuntimeError(f"Sensor jumped past requested frame {target_frame} -> {data.frame}")


def carla_segmentation_to_labels(image):
  array = np.frombuffer(image.raw_data, dtype=np.uint8)
  array = array.reshape((image.height, image.width, 4))
  return array[:, :, 2].copy()

def spawn_traffic(world, traffic_manager):
  global traffic_requested
  bp_lib = world.get_blueprint_library()
  spawn_points = world.get_map().get_spawn_points()

  random.shuffle(spawn_points)

  traffic_requested = int(len(spawn_points) * TRAFFIC_SPAWN_FRACTION)
  for spawn_point in spawn_points[:traffic_requested]:
    bp = random.choice(bp_lib.filter("vehicle.*"))

    vehicle = world.try_spawn_actor(bp, spawn_point)

    if vehicle is None:
      continue

    vehicles.append(vehicle)
    actor_list.append(vehicle)
    vehicle.set_autopilot(
      True,
      traffic_manager.get_port(),
    )

    traffic_manager.vehicle_percentage_speed_difference(vehicle, random.uniform(-20, 20))
    traffic_manager.random_left_lanechange_percentage(vehicle, 0.1)
    traffic_manager.random_right_lanechange_percentage(vehicle, 0.1)
    ignore_percent = 10.0 if EDGE_MODE else 0.0
    traffic_manager.ignore_lights_percentage(vehicle, ignore_percent)
    traffic_manager.ignore_signs_percentage(vehicle, ignore_percent)

  print(f"[*] Spawned {len(vehicles)} traffic vehicles")


def spawn_pedestrians(client, world):
  blueprint_library = world.get_blueprint_library()
  walker_blueprints = blueprint_library.filter("walker.pedestrian.*")
  # Allows some pedestrians to cross roads.
  world.set_pedestrians_cross_factor(0.4)

  walker_spawn_points = []
  for _ in range(N_PEDESTRIANS):
    location = world.get_random_location_from_navigation()
    if location is None:
      continue
    walker_spawn_points.append(carla.Transform(location))

  # Register each actor before another spawn or tick can fail.
  spawned_walkers = []
  for spawn_point in walker_spawn_points:
    bp = random.choice(walker_blueprints)
    if bp.has_attribute("is_invincible"):
      bp.set_attribute("is_invincible", "false")
    speeds = bp.get_attribute("speed").recommended_values if bp.has_attribute("speed") else []
    index = 2 if random.random() < 0.3 else 1
    try:
      speed = float(speeds[index]) if len(speeds) > index else 1.4
    except (ValueError, TypeError):
      speed = 1.4
    walker = world.try_spawn_actor(bp, spawn_point)
    if walker is None:
      print("[!] Walker spawn failed")
      continue
    actor_list.append(walker)
    walkers.append(walker)
    spawned_walkers.append((walker, speed))

  # Allow newly spawned walkers to become available.
  world.tick()

  # Spawn and register controllers before ticking or starting any of them.
  controller_bp = blueprint_library.find("controller.ai.walker")
  spawned_controllers = []
  for walker, speed in spawned_walkers:
    controller = world.try_spawn_actor(controller_bp, carla.Transform(), attach_to=walker)
    if controller is None:
      print("[!] Walker controller spawn failed")
      continue
    actor_list.append(controller)
    walker_controllers.append(controller)
    spawned_controllers.append((controller, speed))

  world.tick()

  for controller, speed in spawned_controllers:
    controller.start()
    destination = world.get_random_location_from_navigation()
    if destination is not None:
      controller.go_to_location(destination)
    controller.set_max_speed(speed)

  print(f"[*] Spawned {len(walkers)} pedestrians with {len(walker_controllers)} controllers")


def configure_vehicle_physics(vehicle):
  physics_control = vehicle.get_physics_control()

  physics_control.mass = 2326

  # Do NOT replace the WheelPhysicsControl objects completely.
  # Keep their existing radius, damping, brake values, etc.
  for wheel in physics_control.wheels:
    wheel.friction_force_multiplier = 5.0

  physics_control.torque_curve = [
    carla.Vector2D(20.0, 500.0),
    carla.Vector2D(5000.0, 500.0),
  ]
  physics_control.gear_change_time = 0.0
  vehicle.apply_physics_control(physics_control)


def spawn_ego_vehicle(world, traffic_manager):
  bp_lib = world.get_blueprint_library()
  try:
    vehicle_bp = bp_lib.find("vehicle.tesla.model3")
  except RuntimeError:
    vehicle_bp = random.choice(bp_lib.filter("vehicle.tesla.*"))

  spawn_points = world.get_map().get_spawn_points()
  if HIGHWAY_MODE:
    carla_map = world.get_map()
    roads = motorway_roads(carla_map)
    if not roads:
      raise RuntimeError("Highway targeting unavailable: no fully motorway-labelled OpenDRIVE roads")
    spawn_points = [point for point in spawn_points
                    if (wp := waypoint_at(carla_map, point.location)) is not None and wp.road_id in roads]
    if not spawn_points:
      raise RuntimeError("Highway targeting unavailable: no spawn point on labelled motorway")
  random.shuffle(spawn_points)

  vehicle = None
  for spawn_point in spawn_points:
    vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
    if vehicle is not None:
      break

  if vehicle is None:
    raise RuntimeError("Could not spawn ego vehicle")

  actor_list.append(vehicle)
  configure_vehicle_physics(vehicle)
  vehicle.set_autopilot(True, traffic_manager.get_port())
  traffic_manager.ignore_lights_percentage(vehicle, 0.0)
  traffic_manager.ignore_signs_percentage(vehicle, 0.0)
  traffic_manager.update_vehicle_lights(vehicle, True)
  traffic_manager.vehicle_percentage_speed_difference(vehicle, random.uniform(-25, 10))
  traffic_manager.random_left_lanechange_percentage(vehicle, 5.0)
  traffic_manager.random_right_lanechange_percentage(vehicle, 5.0)
  print("[*] Ego vehicle spawned")
  return vehicle


def spawn_sensors(world, vehicle):
  bp_lib = world.get_blueprint_library()

  camera_queue = Queue()
  segmentation_queue = Queue()
  imu_queue = Queue()
  gnss_queue = Queue()

  camera_transform = carla.Transform(
    carla.Location(
      x=CAMERA_MOUNT_XYZ_M[0],
      y=CAMERA_MOUNT_XYZ_M[1],
      z=CAMERA_MOUNT_XYZ_M[2],
    ),
    carla.Rotation(
      roll=CAMERA_MOUNT_RPY_DEG[0],
      pitch=CAMERA_MOUNT_RPY_DEG[1],
      yaw=CAMERA_MOUNT_RPY_DEG[2],
    ),
  )

  aux_transform = carla.Transform(
    carla.Location(
      x=0.8,
      z=1.13,
    )
  )

  # Camera
  camera_bp = bp_lib.find("sensor.camera.rgb")
  camera_bp.set_attribute("image_size_x", str(IMG_WIDTH))
  camera_bp.set_attribute("image_size_y", str(IMG_HEIGHT))
  camera_bp.set_attribute("fov", str(CAMERA_FOV_DEG))
  # camera_bp.set_attribute("sensor_tick", str(FIXED_DELTA_SECONDS))
  camera_bp.set_attribute("sensor_tick", "0.0")
  camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)
  actor_list.append(camera)
  camera.listen(camera_queue.put)
  print("[*] Camera spawned")

  # Semantic segmentation camera, aligned with RGB camera.
  segmentation_bp = bp_lib.find("sensor.camera.semantic_segmentation")
  segmentation_bp.set_attribute("image_size_x", str(IMG_WIDTH))
  segmentation_bp.set_attribute("image_size_y", str(IMG_HEIGHT))
  segmentation_bp.set_attribute("fov", str(CAMERA_FOV_DEG))
  segmentation_bp.set_attribute("sensor_tick", "0.0")
  segmentation_camera = world.spawn_actor(segmentation_bp, camera_transform, attach_to=vehicle)
  actor_list.append(segmentation_camera)
  segmentation_camera.listen(segmentation_queue.put)
  print("[*] Segmentation camera spawned")

  view_queues = {"front": (camera_queue, segmentation_queue)}
  for view in ("left", "right"):
    transform = carla.Transform(
      carla.Location(x=CAMERA_MOUNT_XYZ_M[0], y=CAMERA_MOUNT_XYZ_M[1], z=CAMERA_MOUNT_XYZ_M[2]),
      carla.Rotation(roll=CAMERA_MOUNT_RPY_DEG[0], pitch=CAMERA_MOUNT_RPY_DEG[1],
                     yaw=CAMERA_YAWS_DEG[view]),
    )
    queues = (Queue(), Queue())
    for blueprint, queue in zip((camera_bp, segmentation_bp), queues):
      sensor = world.spawn_actor(blueprint, transform, attach_to=vehicle)
      actor_list.append(sensor)
      sensor.listen(queue.put)
    view_queues[view] = queues

  calibration = {
    "resolution": {"width": IMG_WIDTH, "height": IMG_HEIGHT},
    "horizontal_fov_deg": CAMERA_FOV_DEG,
    "intrinsic_matrix": [
      [CAMERA_FOCAL_LENGTH_PX, 0.0, IMG_WIDTH / 2.0],
      [0.0, CAMERA_FOCAL_LENGTH_PX, IMG_HEIGHT / 2.0],
      [0.0, 0.0, 1.0],
    ],
    "vehicle_relative_mount": {
      "translation_m": list(CAMERA_MOUNT_XYZ_M),
      "rotation_rpy_deg": list(CAMERA_MOUNT_RPY_DEG),
    },
  }
  with open(CAMERA_CALIBRATION_PATH, "w", encoding="utf-8") as calibration_file:
    json.dump(calibration, calibration_file, indent=2)
    calibration_file.write("\n")

  # IMU
  imu_bp = bp_lib.find("sensor.other.imu")
  # imu_bp.set_attribute("sensor_tick", str(FIXED_DELTA_SECONDS))
  imu_bp.set_attribute("sensor_tick", "0.0")
  imu = world.spawn_actor(imu_bp, aux_transform, attach_to=vehicle)
  actor_list.append(imu)
  imu.listen(imu_queue.put)
  print("[*] IMU spawned")

  # GNSS
  gnss_bp = bp_lib.find("sensor.other.gnss")
  # gnss_bp.set_attribute("sensor_tick", str(FIXED_DELTA_SECONDS))
  gnss_bp.set_attribute("sensor_tick", "0.0")
  gnss = world.spawn_actor(gnss_bp, aux_transform, attach_to=vehicle)
  actor_list.append(gnss)
  gnss.listen(gnss_queue.put)
  print("[*] GNSS spawned")

  return (
    camera,
    segmentation_camera,
    imu,
    gnss,
    camera_queue,
    segmentation_queue,
    imu_queue,
    gnss_queue,
    view_queues,
  )


def init_carla():
  client = carla.Client("localhost", 2000)
  client.set_timeout(10.0)
  print(f"[+] Client connected")

  print(f"[*] Loading map: {curr_map}")
  world = client.load_world(curr_map)
  world.set_weather(WEATHER)

  original_settings = world.get_settings()

  traffic_manager = None
  try:
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.no_rendering_mode = False
    settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
    world.apply_settings(settings)

    for _ in range(math.ceil(7.0 / FIXED_DELTA_SECONDS)):
      world.tick()

    traffic_manager = client.get_trafficmanager()
    traffic_manager.set_synchronous_mode(True)
    traffic_manager.set_global_distance_to_leading_vehicle(4.0)
    random.seed(SEED)
    traffic_manager.set_random_device_seed(SEED)
    world.set_pedestrians_seed(SEED)
    print("[*] Synchronous simulation enabled")

    spawn_traffic(world, traffic_manager)
    spawn_pedestrians(client, world)
    vehicle = spawn_ego_vehicle(world, traffic_manager)
    sensors = spawn_sensors(world, vehicle)
  except BaseException:
    try:
      if traffic_manager is not None:
        cleanup(world, traffic_manager, original_settings)
      else:
        world.apply_settings(original_settings)
    except Exception as error:
      print(f"[!] Error cleaning up after initialization failure: {error}", file=sys.stderr)
    raise

  return (
    client,
    world,
    traffic_manager,
    vehicle,
    original_settings,
    sensors,
  )


def get_desire(vehicle):
  light_state = vehicle.get_light_state()
  right_blinker = bool(light_state & (1 << RIGHT_BLINKER_POS))
  left_blinker = bool(light_state & (1 << LEFT_BLINKER_POS))

  if right_blinker and not left_blinker:
    return 1
  if left_blinker and not right_blinker:
    return 2
  return 0


def get_speed(vehicle):
  velocity = vehicle.get_velocity()
  # m/s
  return np.sqrt(
    velocity.x ** 2 +
    velocity.y ** 2 +
    velocity.z ** 2
  )


def command_and_waypoint(traffic_manager, vehicle):
  try:
    action = traffic_manager.get_next_action(vehicle)
  except (AttributeError, RuntimeError):
    return 255, None
  if not isinstance(action, (tuple, list)) or len(action) != 2:
    return 255, None
  option, waypoint = action
  name = getattr(option, "name", str(option).split(".")[-1])
  transform = getattr(waypoint, "transform", None)
  if transform is None or not hasattr(transform, "location") or not hasattr(transform, "rotation"):
    waypoint = None
  return COMMANDS.get(name, 255), waypoint


def project_location(carla_map, location):
  try:
    geo = carla_map.transform_to_geolocation(location)
    return geo.latitude, geo.longitude, geo.altitude
  except (AttributeError, RuntimeError):
    return np.nan, np.nan, np.nan


def geodesic(lat1, lon1, lat2, lon2):
  lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
  dlat, dlon = lat2 - lat1, lon2 - lon1
  a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
  distance = 6371000.0 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, a)))) if math.isfinite(a) else np.nan
  y = math.sin(dlon) * math.cos(lat2)
  x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
  bearing = math.degrees(math.atan2(y, x)) % 360 if distance > 0 else np.nan
  return bearing, distance


class ColorSampler:
  def __init__(self, path, interval, maximum):
    self.path = path
    self.interval = interval
    self.maximum = maximum
    self.samples = []
    self.manifest_path = os.path.join(path, "manifest.json")
    with open(self.manifest_path, "x", encoding="utf-8") as file:
      json.dump({"samples": self.samples}, file, indent=2)
      file.write("\n")

  def save(self, view, frame_index, image, frame):
    if frame_index % self.interval or frame_index // self.interval >= self.maximum:
      return
    filename = f"{view}_{frame_index:06d}.npy"
    with open(os.path.join(self.path, filename), "xb") as file:
      np.save(file, frame, allow_pickle=False)
    self.samples.append({"view": view, "frame_index": frame_index, "carla_frame_id": image.frame,
                         "sensor_timestamp": image.timestamp, "filename": filename})
    with open(self.manifest_path, "w", encoding="utf-8") as file:
      json.dump({"samples": self.samples}, file, indent=2, allow_nan=False)
      file.write("\n")


def mainloop(world, vehicle, traffic_manager, view_queues, imu_queue, gnss_queue, writers, progress):
  records = {name: [] for name in ("poses", "desires", "steering_angles", "throttles", "speeds", "imu", "gnss", "commands")}
  with ExitStack() as stack:
    labels = {}
    for view in CAMERA_YAWS_DEG:
      name = "segmentation.h5" if view == "front" else f"segmentation_{view}.h5"
      file = stack.enter_context(h5py.File(os.path.join(OUT_PATH, name), "w"))
      labels[view] = file.create_dataset("labels", shape=(0, IMG_HEIGHT, IMG_WIDTH),
        maxshape=(None, IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8,
        chunks=(1, IMG_HEIGHT, IMG_WIDTH), compression="gzip", compression_opts=4, shuffle=True)
    state_file = stack.enter_context(h5py.File(os.path.join(OUT_PATH, "state.h5"), "w"))
    # Float64 retains CARLA's reported precision; missing waypoint values are NaN.
    datasets = {}
    for name, (dtype, units) in STATE_FIELDS.items():
      dataset = state_file.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype,
                                           chunks=True, compression="gzip", compression_opts=4, shuffle=True)
      dataset.attrs["units"] = units
      datasets[name] = dataset
    carla_map = world.get_map()
    try:
      for frame_index in (t := trange(int(REC_TIME / FIXED_DELTA_SECONDS))):
        if "measurements" in progress:
          progress["measurements"].act(frame_index, vehicle, vehicles, walkers, walker_controllers, traffic_manager)
        carla_frame = world.tick()
        images = {view: tuple(get_sensor_for_frame(q, carla_frame) for q in queues)
                  for view, queues in view_queues.items()}
        imu = get_sensor_for_frame(imu_queue, carla_frame)
        gnss = get_sensor_for_frame(gnss_queue, carla_frame)
        snapshot = world.get_snapshot()
        if snapshot.frame != carla_frame:
          raise RuntimeError("World snapshot does not match sensor frame")
        transform = vehicle.get_transform()
        location, rotation = transform.location, transform.rotation
        control = vehicle.get_control()
        velocity = vehicle.get_velocity()
        desire, speed = get_desire(vehicle), get_speed(vehicle)
        command, waypoint = command_and_waypoint(traffic_manager, vehicle)
        ego_geo = project_location(carla_map, location)
        row = {name: np.nan for name, (dtype, _) in STATE_FIELDS.items() if dtype == "f8"}
        row.update(frame_id=carla_frame, timestamp=snapshot.timestamp.elapsed_seconds,
                   imu_timestamp=imu.timestamp, gnss_timestamp=gnss.timestamp,
                   throttle=control.throttle, steer=control.steer, brake=control.brake,
                   pedal_acceleration=control.throttle - control.brake,
                   hand_brake=control.hand_brake, reverse=control.reverse,
                   manual_gear_shift=control.manual_gear_shift, gear=control.gear,
                   speed_limit=vehicle.get_speed_limit(), speed=speed,
                   ego_x=location.x, ego_y=location.y, ego_z=location.z,
                   ego_roll=rotation.roll, ego_pitch=rotation.pitch, ego_yaw=rotation.yaw,
                   velocity_x=velocity.x, velocity_y=velocity.y, velocity_z=velocity.z,
                   acceleration_x=imu.accelerometer.x, acceleration_y=imu.accelerometer.y, acceleration_z=imu.accelerometer.z,
                   rotation_rate_x=imu.gyroscope.x, rotation_rate_y=imu.gyroscope.y, rotation_rate_z=imu.gyroscope.z,
                   compass=imu.compass, gnss_latitude=gnss.latitude, gnss_longitude=gnss.longitude,
                   gnss_altitude=gnss.altitude, ego_latitude=ego_geo[0], ego_longitude=ego_geo[1], ego_altitude=ego_geo[2],
                   waypoint_road_id=-1, waypoint_lane_id=0, waypoint_is_junction=-1)
        if waypoint is not None:
          wp = waypoint.transform
          wp_geo = project_location(carla_map, wp.location)
          bearing, distance = geodesic(ego_geo[0], ego_geo[1], wp_geo[0], wp_geo[1])
          row.update(waypoint_x=wp.location.x, waypoint_y=wp.location.y, waypoint_z=wp.location.z,
                     waypoint_roll=wp.rotation.roll, waypoint_pitch=wp.rotation.pitch, waypoint_yaw=wp.rotation.yaw,
                     waypoint_latitude=wp_geo[0], waypoint_longitude=wp_geo[1], waypoint_altitude=wp_geo[2],
                     waypoint_bearing=bearing, waypoint_geodesic_distance=distance,
                     waypoint_distance=math.sqrt((wp.location.x-location.x)**2 + (wp.location.y-location.y)**2 + (wp.location.z-location.z)**2),
                     waypoint_heading_error=(wp.rotation.yaw-rotation.yaw+180) % 360-180,
                     waypoint_road_id=getattr(waypoint, "road_id", -1), waypoint_lane_id=getattr(waypoint, "lane_id", 0),
                     waypoint_is_junction=int(waypoint.is_junction) if hasattr(waypoint, "is_junction") else -1)
        for view, (image, segmentation) in images.items():
          frame = carla_image_to_bgr(image)
          writers[view].write(frame)
          if "color_sampler" in progress:
            progress["color_sampler"].save(view, frame_index, image, frame)
          labels[view].resize(frame_index + 1, axis=0)
          labels[view][frame_index] = carla_segmentation_to_labels(segmentation)
        if RENDER:
          render_img(carla_image_to_bgr(images["front"][0]))
        for name, dataset in datasets.items():
          dataset.resize(frame_index + 1, axis=0)
          dataset[frame_index] = row[name]
        records["poses"].append([location.x, location.y, location.z, rotation.roll, rotation.pitch, rotation.yaw])
        records["desires"].append(desire)
        records["steering_angles"].append(control.steer)
        records["throttles"].append(control.throttle)
        records["speeds"].append(speed)
        records["imu"].append([imu.accelerometer.x, imu.accelerometer.y, imu.accelerometer.z,
                               imu.gyroscope.x, imu.gyroscope.y, imu.gyroscope.z, imu.compass])
        records["gnss"].append([gnss.latitude, gnss.longitude, gnss.altitude])
        records["commands"].append(command)
        if "measurements" in progress:
          progress["measurements"].observe(frame_index, vehicle, speed, traffic_manager)
        progress["frame_count"] += 1
        if frame_index % FPS == 0:
          t.set_description(f"CARLA frame {carla_frame} | speed={speed:.2f} m/s | desire={DESIRE[desire]}")
    finally:
      for dataset in list(labels.values()) + list(datasets.values()):
        dataset.resize(progress["frame_count"], axis=0)
      for name, values in records.items():
        dtype = np.uint8 if name in ("desires", "commands") else np.float64 if name == "gnss" else np.float32
        np.save(os.path.join(OUT_PATH, f"{name}.npy"), np.asarray(values[:progress["frame_count"]], dtype=dtype))


def cleanup(world, traffic_manager, original_settings):
  print("[*] Cleaning up CARLA actors")

  # Stop walker AI before destroying controllers.
  for controller in walker_controllers:
    try:
      if controller.is_alive:
        controller.stop()
    except RuntimeError:
      pass

  # Stop sensors before destruction.
  for actor in actor_list:
    try:
      if actor.is_alive and actor.type_id.startswith("sensor."):
        actor.stop()
    except RuntimeError:
      pass

  for actor in reversed(actor_list):
    try:
      if actor.is_alive:
        actor.destroy()
    except RuntimeError:
      pass

  try:
    traffic_manager.set_synchronous_mode(False)
  except RuntimeError:
    pass

  try:
    world.apply_settings(original_settings)
  except RuntimeError:
    pass

  if RENDER:
    cv2.destroyAllWindows()

  print("[+] Done")


def carla_main():
  print(f"[*] Weather: {WEATHER_KEY}")
  print(f"[*] Output: {OUT_PATH}")

  client = None
  world = None
  traffic_manager = None
  original_settings = None
  writers = {}
  progress = {"frame_count": 0}
  weather_fields = ("cloudiness", "precipitation", "precipitation_deposits", "wind_intensity",
                    "sun_azimuth_angle", "sun_altitude_angle", "fog_density", "fog_distance",
                    "fog_falloff", "wetness", "scattering_intensity", "mie_scattering_scale",
                    "rayleigh_scattering_scale", "dust_storm")
  def weather_values(weather):
    return {name: float(getattr(weather, name)) for name in weather_fields if hasattr(weather, name)}

  outputs = {"video_front": "video.hevc", "video_left": "video_left.hevc", "video_right": "video_right.hevc",
             "segmentation_front": "segmentation.h5", "segmentation_left": "segmentation_left.h5",
             "segmentation_right": "segmentation_right.h5", "state": "state.h5",
             "camera_calibration": "camera_calibration.json", "metadata": "metadata.json"}
  outputs.update({name: f"{name}.npy" for name in
                  ("poses", "desires", "steering_angles", "throttles", "speeds", "imu", "gnss", "commands")})
  if COLOR_SAMPLE_INTERVAL:
    outputs["color_samples"] = "color_samples"
  metadata = {
    "schema_version": 1, "status": "in_progress", "streams_aligned": False, "episode_id": str(uuid.uuid4()),
    "created_utc": datetime.now(timezone.utc).isoformat(), "map": curr_map, "weather": WEATHER_KEY,
    "requested_weather_parameters": weather_values(WEATHER), "weather_parameters": None,
    "seed": SEED, "edge_mode": EDGE_MODE, "fps": FPS, "requested_duration_s": REC_TIME,
    "fixed_delta_seconds": FIXED_DELTA_SECONDS, "frame_count": 0,
    "commands": COMMANDS, "carla_version": None, "output_paths_relative_to_metadata": outputs,
    "hdf5_schema": {
      "state": {name: {"dtype": dtype, "units": units} for name, (dtype, units) in STATE_FIELDS.items()},
      "segmentation": {"labels": {"dtype": "uint8", "units": "CARLA semantic class ID",
                                  "shape": ["frame", IMG_HEIGHT, IMG_WIDTH]}},
      "compression": "gzip lossless", "missing_float_values": "NaN",
    },
    "video": {"codec": "HEVC", "container": "raw HEVC elementary stream", "pixel_format": "yuv420p",
              "sensor_pixel_format": "BGRA8", "encoder_input_pixel_format": "BGR24",
              "encoder": VIDEO_ENCODER, "crf": VIDEO_CRF, "preset": VIDEO_PRESET},
    "color_sampling": {"interval": COLOR_SAMPLE_INTERVAL, "max_per_view": COLOR_SAMPLE_MAX},
    "traffic_configuration_requested": {"spawn_fraction": TRAFFIC_SPAWN_FRACTION, "following_distance_m": 4.0,
                "npc_speed_difference_percent": [-20, 20], "ego_speed_difference_percent": [-25, 10],
                "npc_lane_change_percent_per_direction": 0.1, "ego_lane_change_percent_per_direction": 5.0,
                "npc_ignore_signs_lights_percent": 10.0 if EDGE_MODE else 0.0,
                "pedestrians_requested": N_PEDESTRIANS, "pedestrian_running_fraction": 0.3,
                "pedestrian_crossing_factor": 0.4},
    "cameras": {view: {"resolution": {"width": IMG_WIDTH, "height": IMG_HEIGHT},
                         "horizontal_fov_deg": CAMERA_FOV_DEG,
                         "intrinsic_matrix": [[CAMERA_FOCAL_LENGTH_PX, 0.0, IMG_WIDTH / 2.0],
                                              [0.0, CAMERA_FOCAL_LENGTH_PX, IMG_HEIGHT / 2.0], [0.0, 0.0, 1.0]],
                         "vehicle_relative_mount": {"translation_m": list(CAMERA_MOUNT_XYZ_M),
                           "rotation_rpy_deg": [CAMERA_MOUNT_RPY_DEG[0], CAMERA_MOUNT_RPY_DEG[1], yaw]}}
                for view, yaw in CAMERA_YAWS_DEG.items()},
  }
  def write_metadata(exclusive=False):
    metadata["frame_count"] = progress["frame_count"]
    metadata["recorded_duration_s"] = progress["frame_count"] / FPS
    metadata["streams_aligned"] = metadata["status"] == "complete"
    metadata["actor_counts"] = {"traffic_vehicles": len(vehicles), "walkers": len(walkers),
                                "walker_controllers": len(walker_controllers),
                                "traffic_vehicles_requested": traffic_requested}
    metadata["targeting"] = {"highway_mode": HIGHWAY_MODE, "edge_scenario": EDGE_SCENARIO,
                             "measurements": progress["measurements"].report() if "measurements" in progress else None}
    with open(os.path.join(OUT_PATH, "metadata.json"), "x" if exclusive else "w", encoding="utf-8") as file:
      json.dump(metadata, file, indent=2, allow_nan=False)
      file.write("\n")

  existing = [name for name in outputs.values() if os.path.lexists(os.path.join(OUT_PATH, name))]
  if existing:
    raise FileExistsError(f"Collector output already exists in {OUT_PATH}: {', '.join(existing)}")
  # Exclusive creation claims this episode before any CARLA or encoder work.
  write_metadata(exclusive=True)

  try:
    # Reserve every output exclusively, so races cannot overwrite another file.
    for name in outputs.values():
      if name != "metadata.json":
        if name == "color_samples":
          os.mkdir(os.path.join(OUT_PATH, name))
          progress["color_sampler"] = ColorSampler(os.path.join(OUT_PATH, name), COLOR_SAMPLE_INTERVAL, COLOR_SAMPLE_MAX)
        else:
          with open(os.path.join(OUT_PATH, name), "xb"):
            pass
    (
      client,
      world,
      traffic_manager,
      vehicle,
      original_settings,
      sensors,
    ) = init_carla()
    metadata["weather_parameters"] = weather_values(world.get_weather())
    loaded_map = getattr(world.get_map(), "name", None)
    metadata["loaded_map"] = loaded_map if isinstance(loaded_map, str) else None
    progress["measurements"] = EpisodeMeasurements(world.get_map(), EDGE_SCENARIO, FIXED_DELTA_SECONDS, carla,
                                                    10.0 if EDGE_MODE else 0.0)

    (
      camera,
      segmentation_camera,
      imu,
      gnss,
      camera_queue,
      segmentation_queue,
      imu_queue,
      gnss_queue,
      view_queues,
    ) = sensors

    try:
      metadata["carla_version"] = client.get_server_version()
    except (AttributeError, RuntimeError):
      pass

    # One initialization frame lets all attached sensors become active.
    # world.tick()
    init_frame = world.tick()
    print(f"[*] Initializing sensors at frame {init_frame}")
    for queues in view_queues.values():
      for queue in queues:
        get_sensor_for_frame(queue, init_frame)
    get_sensor_for_frame(imu_queue, init_frame)
    get_sensor_for_frame(gnss_queue, init_frame)
    print("[*] Sensors synchronized")

    for view in CAMERA_YAWS_DEG:
      name = "video.hevc" if view == "front" else f"video_{view}.hevc"
      writers[view] = HEVCWriter(os.path.join(OUT_PATH, name), IMG_WIDTH, IMG_HEIGHT, FPS,
                                 encoder=VIDEO_ENCODER, crf=VIDEO_CRF, preset=VIDEO_PRESET)
    mainloop(world, vehicle, traffic_manager, view_queues, imu_queue, gnss_queue, writers, progress)
    metadata["status"] = "complete"

  except KeyboardInterrupt:
    print("[~] Recording interrupted")
    metadata["status"] = "interrupted"
    raise

  except BaseException:
    metadata["status"] = "failed"
    raise

  finally:
    active_exception = sys.exc_info()[1]
    close_errors = []
    if "measurements" in progress and traffic_manager is not None:
      progress["measurements"].release(traffic_manager)
    for view, writer in writers.items():
      try:
        writer.close()
      except Exception as e:
        close_errors.append(f"{view}: {e}")
        try:
          if writer.process is not None:
            writer.process.wait()
        except Exception as wait_error:
          close_errors.append(f"{view} wait: {wait_error}")
    if close_errors:
      if metadata["status"] != "interrupted":
        metadata["status"] = "failed"
      metadata["encoder_errors"] = close_errors

    if (
      world is not None
      and traffic_manager is not None
      and original_settings is not None
    ):
      try:
        cleanup(world, traffic_manager, original_settings)
      except Exception as error:
        close_errors.append(f"cleanup: {error}")
        if metadata["status"] != "interrupted":
          metadata["status"] = "failed"
        metadata["cleanup_error"] = str(error)
    try:
      write_metadata()
    except Exception as error:
      if active_exception is None and not close_errors:
        raise
      print(f"[!] Error writing metadata: {error}", file=sys.stderr)
    if close_errors and active_exception is None:
      raise RuntimeError("Error closing video writers: " + "; ".join(close_errors))
    if close_errors:
      print("[!] Cleanup errors: " + "; ".join(close_errors), file=sys.stderr)


if __name__ == "__main__":
  carla_main()
