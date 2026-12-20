"""Conservative CARLA targeting and frame-based, explicitly qualified measurements."""
import math
import xml.etree.ElementTree as ET


SCENARIOS = {"none", "pedestrian_crossing", "sudden_braking", "cut_in_merge", "rule_violation"}


def road_classes(carla_map):
  """Classify uniform road types only; mixed/unknown roads remain unavailable."""
  try:
    root = ET.fromstring(carla_map.to_opendrive())
    roads = root.findall("road")
    typed = [(int(road.attrib["id"]), [t.get("type") for t in road.findall("type")]) for road in roads]
    if not any(types for _, types in typed):
      return None
    return {road_id: (None if not types or len(set(types)) != 1 or types[0] is None
                      else types[0] == "motorway") for road_id, types in typed}
  except (AttributeError, RuntimeError, TypeError, ValueError, ET.ParseError, KeyError):
    return None


def motorway_roads(carla_map):
  classes = road_classes(carla_map)
  return None if classes is None else {road_id for road_id, is_motorway in classes.items() if is_motorway is True}


def waypoint_at(carla_map, location):
  try:
    return carla_map.get_waypoint(location)
  except (AttributeError, RuntimeError, TypeError):
    return None


def relative(ego, actor):
  e, a = ego.get_transform(), actor.get_transform()
  yaw = math.radians(e.rotation.yaw)
  dx, dy = a.location.x - e.location.x, a.location.y - e.location.y
  return dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)


def speed(actor):
  v = actor.get_velocity()
  return math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)


class EpisodeMeasurements:
  def __init__(self, carla_map, scenario, delta, carla_api, npc_ignore_percent=0.0):
    self.map, self.scenario, self.delta, self.carla = carla_map, scenario, delta, carla_api
    self.npc_ignore_percent = npc_ignore_percent
    self.classes = road_classes(carla_map)
    self.roads = None if self.classes is None else {r for r, value in self.classes.items() if value is True}
    self.frames = self.moving = self.speed_samples = self.known = self.motorway = 0
    self.actor = None
    self.controller = None
    self.action_frame = None
    self.initial = None
    self.previous_speed = None
    self.previous_speed_frame = None
    self.observations = []
    self.observation_samples = 0
    self.attempt = {"status": "not_attempted", "reason": "no eligible nearby actor"}
    self.released = False
    self.release_error = None

  def act(self, frame, ego, vehicles, walkers, controllers, tm):
    if self.scenario == "none" or self.action_frame is not None:
      return
    eligible = []
    candidates = controllers if self.scenario == "pedestrian_crossing" else vehicles
    # Stale actors and controllers must not suppress other candidates.
    for candidate in candidates:
      try:
        controller = candidate if self.scenario == "pedestrian_crossing" else None
        if controller is not None and not controller.is_alive:
          continue
        actor = controller.parent if controller is not None else candidate
        if actor is None or not actor.is_alive:
          continue
        location = actor.get_location()
        if abs(location.z - ego.get_location().z) > 3:
          continue
        if self.scenario == "rule_violation" and (not actor.is_at_traffic_light()
            or actor.get_traffic_light_state() != self.carla.TrafficLightState.Red):
          continue
        x, lateral = relative(ego, actor)
        if not (20 <= x <= 35 and abs(lateral) <= (12 if controller is not None else 7)):
          continue
        wp = waypoint_at(self.map, location)
        actor_speed = speed(actor)
        if not math.isfinite(actor_speed):
          continue
        if self.scenario in ("sudden_braking", "cut_in_merge"):
          ego_wp = waypoint_at(self.map, ego.get_location())
          if wp is None or ego_wp is None or wp.road_id != ego_wp.road_id:
            continue
          if self.scenario == "sudden_braking" and (wp.lane_id != ego_wp.lane_id or actor_speed < 3):
            continue
          if self.scenario == "cut_in_merge":
            if wp.lane_id == ego_wp.lane_id or abs(lateral) < 2:
              continue
            adjacent = wp.get_right_lane() if lateral < 0 else wp.get_left_lane()
            if (adjacent is None or adjacent.road_id != ego_wp.road_id or adjacent.lane_id != ego_wp.lane_id
                or wp.lane_id * ego_wp.lane_id <= 0 or wp.is_junction or ego_wp.is_junction):
              continue
        initial = {"lateral": lateral, "lane": getattr(wp, "lane_id", None), "speed": actor_speed}
        if self.scenario == "pedestrian_crossing":
          if wp is None:
            continue
          center = wp.transform.location
          yaw = math.radians(wp.transform.rotation.yaw)
          crossing_lateral = -(location.x - center.x) * math.sin(yaw) + (location.y - center.y) * math.cos(yaw)
          if not all(math.isfinite(value) for value in (center.x, center.y, center.z, yaw, crossing_lateral)) or abs(crossing_lateral) < 0.1:
            continue
          initial.update(crossing_axis=(center.x, center.y, yaw), crossing_lateral=crossing_lateral,
                         crossing_z=center.z)
        eligible.append((x, actor.id, actor, controller, lateral, initial))
      except (AttributeError, RuntimeError, TypeError, ValueError):
        continue
    if not eligible:
      return
    _, _, actor, controller, lateral, initial = min(eligible, key=lambda item: (item[0], item[1]))
    self.actor, self.controller, self.initial = actor, controller, initial
    self.previous_speed = initial["speed"]
    self.previous_speed_frame = frame - 1
    self.action_frame = frame
    self.attempt = {"status": "attempted", "actor_id": actor.id, "frame": frame}
    try:
      if self.scenario == "sudden_braking":
        actor.set_autopilot(False, tm.get_port())
        actor.apply_control(self.carla.VehicleControl(throttle=0.0, brake=1.0))
      elif self.scenario == "cut_in_merge":
        tm.force_lane_change(actor, lateral < 0)
      elif self.scenario == "rule_violation":
        tm.ignore_lights_percentage(actor, 100.0)
        tm.ignore_signs_percentage(actor, 100.0)
      else:
        # Send existing AI walker across the road, without teleportation.
        cx, cy, yaw = self.initial["crossing_axis"]
        sign = -1 if self.initial["crossing_lateral"] > 0 else 1
        controller.go_to_location(self.carla.Location(x=cx - sign * 6 * math.sin(yaw),
                                                       y=cy + sign * 6 * math.cos(yaw), z=self.initial["crossing_z"]))
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
      self.attempt = {"status": "failed", "reason": str(error), "frame": frame}
      # Do not retry failed control changes indefinitely.
      self.action_frame = frame
      self.release(tm)

  def release(self, tm):
    if self.actor is None or self.released:
      return
    try:
      if self.scenario == "sudden_braking":
        self.actor.set_autopilot(True, tm.get_port())
      elif self.scenario == "rule_violation":
        tm.ignore_lights_percentage(self.actor, self.npc_ignore_percent)
        tm.ignore_signs_percentage(self.actor, self.npc_ignore_percent)
    except (AttributeError, RuntimeError) as error:
      self.release_error = str(error)
    self.released = True

  def observe(self, frame, ego, ego_speed, tm):
    self.frames += 1
    if math.isfinite(ego_speed):
      self.speed_samples += 1
      self.moving += int(ego_speed >= 0.5)
    wp = waypoint_at(self.map, ego.get_location())
    if self.classes is not None and wp is not None and self.classes.get(wp.road_id) is not None:
      self.known += 1
      self.motorway += self.classes[wp.road_id]
    if self.actor is None or self.action_frame is None:
      return
    if (frame - self.action_frame) * self.delta >= 2.0:
      self.release(tm)
    if self.attempt["status"] != "attempted" or (frame - self.action_frame) * self.delta > 10.0:
      return
    try:
      x, y = relative(ego, self.actor)
      actor_speed = speed(self.actor)
      if not all(math.isfinite(value) for value in (x, y, actor_speed)):
        return
      awp = waypoint_at(self.map, self.actor.get_location())
      near = -5 <= x <= 40 and abs(y) <= 12
      consecutive_speed = self.previous_speed is not None and self.previous_speed_frame == frame - 1
      if ((self.scenario == "sudden_braking" and consecutive_speed)
          or self.scenario == "pedestrian_crossing"
          or (self.scenario == "cut_in_merge" and wp is not None and awp is not None)):
        self.observation_samples += 1
      event = False
      if self.scenario == "sudden_braking" and consecutive_speed:
        event = near and (self.previous_speed - actor_speed) / self.delta >= 3.0
      elif self.scenario == "cut_in_merge" and awp is not None:
        event = near and awp.lane_id != self.initial["lane"] and wp is not None and awp.road_id == wp.road_id and awp.lane_id == wp.lane_id
      elif self.scenario == "pedestrian_crossing":
        cx, cy, yaw = self.initial["crossing_axis"]
        pos = self.actor.get_location()
        lateral = -(pos.x - cx) * math.sin(yaw) + (pos.y - cy) * math.cos(yaw)
        initial = self.initial["crossing_lateral"]
        event = near and lateral * initial < 0 and abs(initial - lateral) >= 3
      # Traffic-light/sign compliance cannot be established from ignore settings.
      if event and not self.observations:
        self.observations.append({"frame": frame, "actor_id": self.actor.id, "longitudinal_m": x, "lateral_m": y})
      self.previous_speed = actor_speed
      self.previous_speed_frame = frame
    except (AttributeError, RuntimeError, TypeError, ValueError):
      pass

  def report(self):
    return {
      "movement": {"speed_threshold_m_s": 0.5, "valid_frames": self.speed_samples,
                   "moving_fraction": self.moving / self.speed_samples if self.speed_samples else None,
                   "stopped_fraction": 1 - self.moving / self.speed_samples if self.speed_samples else None},
      "highway": {"definition": "uniform OpenDRIVE road types; mixed/untyped roads excluded; frame fraction, not road-network coverage",
                  "targeting_limitation": "motorway spawn only; no motorway route is assigned or verified",
                  "classification_available": self.roads is not None, "motorway_road_count": len(self.roads) if self.roads is not None else None,
                  "valid_frames": self.known, "motorway_frames": self.motorway,
                  "motorway_fraction": self.motorway / self.known if self.known else None, "total_frames": self.frames},
      "scenario": {"requested": self.scenario, "frame_reference": "zero-based recorded frame index", "action": self.attempt,
                   "control_release_error": self.release_error,
                   "observation_definition": {"sudden_braking": "near actor speed decrease >= 3 m/s² over one frame",
                     "cut_in_merge": "near actor changed lane into ego lane on same road",
                      "pedestrian_crossing": "near walker crossed fixed initial walker-projected driving lane centerline by >= 3 m",
                     "rule_violation": "unavailable: signal and stop-line crossing not measured"}.get(self.scenario),
                   "observation_available": self.observation_samples > 0 and self.scenario != "rule_violation",
                   "observation_samples": self.observation_samples, "observations": self.observations}}
