"""Offline targeting and measurement tests; no CARLA server required."""
import math
import types
import unittest
from unittest.mock import MagicMock

from sim.scenario_targeting import EpisodeMeasurements, motorway_roads

NS = types.SimpleNamespace


def actor(actor_id, x, y, velocity=0, lane=1):
  a = MagicMock()
  a.id, a.is_alive, a.lane = actor_id, True, lane
  a.location = NS(x=x, y=y, z=0)
  a.get_location.side_effect = lambda: a.location
  a.get_transform.side_effect = lambda: NS(location=a.location, rotation=NS(yaw=0))
  a.velocity = velocity
  a.get_velocity.side_effect = lambda: NS(x=a.velocity, y=0, z=0)
  return a


class TargetingTests(unittest.TestCase):
  def setUp(self):
    self.map = MagicMock()
    self.map.to_opendrive.return_value = ('<OpenDRIVE><road id="1"><type type="motorway"/></road>'
      '<road id="2"><type type="town"/></road><road id="3"><type type="motorway"/>'
      '<type type="town"/></road></OpenDRIVE>')
    self.map.get_waypoint.side_effect = lambda p: NS(road_id=1 if p.x < 100 else 2, lane_id=1,
      transform=NS(location=NS(x=p.x, y=0, z=p.z), rotation=NS(yaw=0)))
    self.api = NS(VehicleControl=lambda **kwargs: NS(**kwargs), Location=lambda **kwargs: NS(**kwargs))
    self.ego = actor(1, 0, 0)
    self.tm = MagicMock()

  def test_motorway_unknown_and_mixed_types(self):
    self.assertEqual(motorway_roads(self.map), {1})
    self.map.to_opendrive.return_value = '<OpenDRIVE><road id="1"/></OpenDRIVE>'
    self.assertIsNone(motorway_roads(self.map))
    self.map.to_opendrive.return_value = 'bad xml'
    self.assertIsNone(motorway_roads(self.map))

  def test_frame_fractions_and_missing_samples(self):
    m = EpisodeMeasurements(self.map, 'none', 0.1, self.api)
    m.observe(1, self.ego, 0.1, self.tm)
    self.ego.location.x = 110
    m.observe(2, self.ego, 5, self.tm)
    m.observe(3, self.ego, math.nan, self.tm)
    report = m.report()
    self.assertEqual(report['movement']['moving_fraction'], 0.5)
    self.assertEqual(report['movement']['valid_frames'], 2)
    self.assertAlmostEqual(report['highway']['motorway_fraction'], 1/3)
    self.assertFalse(report['scenario']['observation_available'])

  def test_braking_attempt_is_not_observation_and_release(self):
    lead = actor(2, 25, 0, 8)
    m = EpisodeMeasurements(self.map, 'sudden_braking', 0.1, self.api)
    m.act(0, self.ego, [lead], [], [], self.tm)
    self.assertEqual(m.report()['scenario']['action']['status'], 'attempted')
    self.assertEqual(m.report()['scenario']['observations'], [])
    m.observe(0, self.ego, 8, self.tm)
    lead.velocity = 7.5
    m.observe(1, self.ego, 8, self.tm)
    self.assertEqual(m.report()['scenario']['observations'][0]['frame'], 1)
    m.observe(20, self.ego, 8, self.tm)
    lead.set_autopilot.assert_any_call(True, self.tm.get_port.return_value)

  def test_no_candidate_and_rule_violation_not_claimed(self):
    m = EpisodeMeasurements(self.map, 'rule_violation', 0.1, self.api)
    m.act(0, self.ego, [], [], [], self.tm)
    self.assertEqual(m.report()['scenario']['action']['status'], 'not_attempted')
    self.assertFalse(m.report()['scenario']['observation_available'])

  def test_control_failure_recorded_and_restored(self):
    lead = actor(2, 25, 0, 8)
    lead.apply_control.side_effect = RuntimeError('control failed')
    m = EpisodeMeasurements(self.map, 'sudden_braking', 0.1, self.api)
    m.act(0, self.ego, [lead], [], [], self.tm)
    self.assertEqual(m.report()['scenario']['action']['status'], 'failed')
    m.release(self.tm)
    lead.set_autopilot.assert_any_call(True, self.tm.get_port.return_value)

  def test_pedestrian_crossing_requires_measured_motion(self):
    walker = actor(3, 25, 4, 1)
    controller = MagicMock()
    controller.parent = walker
    m = EpisodeMeasurements(self.map, 'pedestrian_crossing', 0.1, self.api)
    m.act(0, self.ego, [], [walker], [controller], self.tm)
    controller.go_to_location.assert_called_once()
    destination = controller.go_to_location.call_args.args[0]
    self.assertEqual((destination.x, destination.y), (25, -6))
    m.observe(0, self.ego, 5, self.tm)
    self.assertFalse(m.report()['scenario']['observations'])
    walker.location.y = -1
    m.observe(1, self.ego, 5, self.tm)
    self.assertEqual(len(m.report()['scenario']['observations']), 1)

  def test_merge_requires_adjacent_lane_and_observed_lane_change(self):
    other = actor(2, 25, 4, 8, lane=2)
    ego_wp = NS(road_id=1, lane_id=1, is_junction=False)
    other_wp = NS(road_id=1, lane_id=2, is_junction=False, get_left_lane=lambda: ego_wp)
    self.map.get_waypoint.side_effect = lambda p: other_wp if p is other.location and other.lane == 2 else ego_wp
    m = EpisodeMeasurements(self.map, 'cut_in_merge', 0.1, self.api)
    m.act(0, self.ego, [other], [], [], self.tm)
    self.tm.force_lane_change.assert_called_once_with(other, False)
    m.observe(0, self.ego, 5, self.tm)
    self.assertEqual(m.report()['scenario']['observations'], [])
    other.lane = 1
    m.observe(1, self.ego, 5, self.tm)
    self.assertEqual(len(m.report()['scenario']['observations']), 1)

  def test_rule_target_restores_previous_traffic_policy(self):
    self.api.TrafficLightState = NS(Red='red')
    other = actor(2, 25, 0, 3)
    other.is_at_traffic_light.return_value = True
    other.get_traffic_light_state.return_value = 'red'
    m = EpisodeMeasurements(self.map, 'rule_violation', 0.1, self.api, 10.0)
    m.act(0, self.ego, [other], [], [], self.tm)
    self.tm.ignore_lights_percentage.assert_called_with(other, 100.0)
    m.observe(20, self.ego, 5, self.tm)
    self.tm.ignore_lights_percentage.assert_called_with(other, 10.0)
    self.assertFalse(m.report()['scenario']['observation_available'])

  def test_braking_selects_nearest_eligible_actor(self):
    slow = actor(2, 21, 0, 1)
    wrong_lane = actor(3, 23, 3, 8)
    lead = actor(4, 25, 0, 8)
    self.map.get_waypoint.side_effect = lambda p: NS(road_id=1, lane_id=2 if p is wrong_lane.location else 1)
    m = EpisodeMeasurements(self.map, 'sudden_braking', 0.1, self.api)
    m.act(0, self.ego, [slow, wrong_lane, lead], [], [], self.tm)
    self.assertEqual(m.report()['scenario']['action']['actor_id'], 4)
    slow.apply_control.assert_not_called()
    lead.apply_control.assert_called_once()

  def test_merge_skips_nearer_ineligible_candidate(self):
    same_lane = actor(2, 21, 0, 8)
    merge = actor(3, 25, 4, 8)
    ego_wp = NS(road_id=1, lane_id=1, is_junction=False)
    merge_wp = NS(road_id=1, lane_id=2, is_junction=False, get_left_lane=lambda: ego_wp)
    self.map.get_waypoint.side_effect = lambda p: merge_wp if p is merge.location else ego_wp
    m = EpisodeMeasurements(self.map, 'cut_in_merge', 0.1, self.api)
    m.act(0, self.ego, [same_lane, merge], [], [], self.tm)
    self.tm.force_lane_change.assert_called_once_with(merge, False)

  def test_first_post_action_braking_sample_and_gap(self):
    lead = actor(2, 25, 0, 8)
    m = EpisodeMeasurements(self.map, 'sudden_braking', 0.1, self.api)
    m.act(4, self.ego, [lead], [], [], self.tm)
    lead.velocity = 7.5
    m.observe(4, self.ego, 8, self.tm)
    self.assertEqual(m.report()['scenario']['observations'][0]['frame'], 4)
    m2 = EpisodeMeasurements(self.map, 'sudden_braking', 0.1, self.api)
    m2.act(4, self.ego, [lead], [], [], self.tm)
    lead.velocity = 1
    m2.observe(6, self.ego, 8, self.tm)
    self.assertEqual(m2.report()['scenario']['observations'], [])
    self.assertFalse(m2.report()['scenario']['observation_available'])

  def test_invalid_controllers_do_not_block_valid_walker(self):
    class BrokenController:
      is_alive = True

      @property
      def parent(self):
        raise RuntimeError('destroyed')

    dead = MagicMock()
    dead.is_alive = False
    walker = actor(3, 27, 4, 1)
    valid = MagicMock()
    valid.is_alive = True
    valid.parent = walker
    m = EpisodeMeasurements(self.map, 'pedestrian_crossing', 0.1, self.api)
    m.act(0, self.ego, [], [walker], [BrokenController(), dead, valid], self.tm)
    self.assertEqual(m.report()['scenario']['action']['actor_id'], walker.id)
    valid.go_to_location.assert_called_once()

  def test_walker_uses_local_curved_road_waypoint(self):
    walker = actor(3, 25, 4, 1)
    controller = MagicMock()
    controller.is_alive, controller.parent = True, walker
    # Local road runs north at x=22; ego road runs east.
    self.map.get_waypoint.side_effect = lambda p: NS(road_id=1, lane_id=1,
      transform=NS(location=NS(x=22, y=4, z=0), rotation=NS(yaw=90)))
    m = EpisodeMeasurements(self.map, 'pedestrian_crossing', 0.1, self.api)
    m.act(0, self.ego, [], [walker], [controller], self.tm)
    destination = controller.go_to_location.call_args.args[0]
    self.assertAlmostEqual(destination.x, 16)
    self.assertAlmostEqual(destination.y, 4)

  def test_report_explicitly_marks_unverified_routing_and_violation(self):
    report = EpisodeMeasurements(self.map, 'rule_violation', 0.1, self.api).report()
    self.assertIn('no motorway route', report['highway']['targeting_limitation'])
    self.assertIn('unavailable', report['scenario']['observation_definition'])
    self.assertFalse(report['scenario']['observation_available'])


if __name__ == '__main__':
  unittest.main()
