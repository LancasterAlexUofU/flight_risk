"""Exercise flight state decisions with a fake link; not a SITL flight."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import pymavlink  # noqa: F401
except ImportError:
    fake = types.ModuleType('pymavlink')
    fake.mavutil = SimpleNamespace(mavlink=SimpleNamespace(
        MAV_CMD_SET_MESSAGE_INTERVAL=1, MAVLINK_MSG_ID_LOCAL_POSITION_NED=2,
        MAV_CMD_REQUEST_MESSAGE=3, MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN=4,
        MAV_CMD_NAV_TAKEOFF=5, MAV_CMD_DO_CHANGE_SPEED=6, MAV_FRAME_LOCAL_NED=7))
    sys.modules['pymavlink'] = fake

import city_sitl_flight as flight


class Link:
    def __init__(self):
        self.target_system = self.target_component = 1
        self.flightmode = 'GUIDED'
        self.mav = self
        self.t = 0
        self.x = self.y = 0
        self.targets = 0
        self.modes = []
    def wait_heartbeat(self, **kwargs): return True
    def command_long_send(self, *args): pass
    def set_mode(self, mode): self.flightmode = mode; self.modes.append(mode)
    def arducopter_arm(self): pass
    def motors_armed(self): return True
    def recv_match(self, type=None, **kwargs):
        if type == 'GPS_GLOBAL_ORIGIN':
            return SimpleNamespace(latitude=round(flight.LAT*1e7), longitude=round(flight.LON*1e7))
        if type == 'LOCAL_POSITION_NED':
            self.t += 500
            return SimpleNamespace(x=self.x, y=self.y, z=-3, vx=0, vy=0, time_boot_ms=self.t)
        return None
    def set_position_target_local_ned_send(self, *args):
        self.targets += 1
        self.x, self.y = args[5], args[6]


class FlightDecisions(unittest.TestCase):
    def test_turn_protocol_returns_to_original_heading(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            init = {'selected_line': 0, 'anchor_yaw_rad': 0., 'verified_map_wall_ids': [],
                    'map_matches': [], 'evidence': [{'supporting_views': 0}]}
            (folder / 'check-init.json').write_text(json.dumps(init))
            for side in ('left', 'right'):
                (folder / f'check-{side}.json').write_text(json.dumps({'vote': 'sensor'}))
            link = Link()
            turns = []
            def command(_link, _cmd, angle, *args):
                turns.append(angle)
                (folder / 'pose.json').write_text(json.dumps({'yaw': angle * 3.141592653589793 / 180,
                    'yaw_rate_rad_s': 0, 'monotonic': flight.time.monotonic()}))
            flight.mavutil.mavlink.MAV_CMD_CONDITION_YAW = 8
            with patch.object(flight, 'command', command):
                result = flight.verify_obstacle(link, folder, SimpleNamespace(x=0, y=0, z=-3))
            self.assertEqual(result['decision'], 'sensor_fixed_suspect')
            self.assertEqual(turns, [335., 25., 0.])
            self.assertEqual(result['geometric_index'], .25)

    def run_case(self, detection, verdict, action):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / 'receiving').touch()
            if detection:
                (folder / 'brake.json').write_text(json.dumps({'obstacle_ahead_m': 3.,
                    'position_ne_m': [0., 0.], 'direction_ne': [1., 0.], 'scan_speed_mps': 0.}))
            link = Link()
            with patch.dict(flight.COURSES, {'west-east-test': [('leg', 5, 0, 1, 0, 0)]}), \
                 patch.object(flight, 'verify_obstacle', return_value={'decision': verdict}):
                meta = flight.fly(link, folder, 'west-east-test', action)
            return meta, link
    def test_clean_goes_to_target(self):
        meta, link = self.run_case(False, 'unknown', 'resume')
        self.assertFalse(meta['stopped_for_obstacle'])
        self.assertTrue(meta['reached_final_target'])
        self.assertGreater(link.targets, 0)
    def test_unknown_or_world_consistent_stays_stopped(self):
        for verdict in ('unknown', 'world_consistent'):
            with self.subTest(verdict=verdict):
                meta, link = self.run_case(True, verdict, 'resume')
                self.assertTrue(meta['stopped_for_obstacle'])
                self.assertFalse(meta['resume_requested'])
                self.assertEqual(link.flightmode, 'BRAKE')
    def test_suspect_resume_and_stop_flag(self):
        resumed, link = self.run_case(True, 'sensor_fixed_suspect', 'resume')
        self.assertTrue(resumed['stopped_for_obstacle'])
        self.assertTrue(resumed['resume_requested'])
        self.assertTrue(resumed['reached_final_target'])
        stopped, link = self.run_case(True, 'sensor_fixed_suspect', 'stop')
        self.assertFalse(stopped['resume_requested'])
        self.assertEqual(link.flightmode, 'BRAKE')

if __name__ == '__main__':
    unittest.main()
