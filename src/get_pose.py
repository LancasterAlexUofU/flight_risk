import numpy as np
from pymavlink import mavutil
from scipy.spatial.transform import RigidTransform as Tf
from scipy.spatial.transform import Rotation


class PoseClient:
    def __init__(self, endpoint: str = "udp:127.0.0.1:14553", hz: float = 50.0):
        self.master: mavutil.mavfile = mavutil.mavlink_connection(endpoint)
        self.master.wait_heartbeat()

        # pymavlink adds prefix MAVLINK_MSG_ID
        # https://mavlink.io/en/messages/common.html#ATTITUDE_QUATERNION
        self._set_msg_rate(mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE_QUATERNION, hz)

        # https://mavlink.io/en/messages/common.html#LOCAL_POSITION_NED
        self._set_msg_rate(mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED, hz)

        self._set_msg_rate(
            mavutil.mavlink.MAVLINK_MSG_ID_OBSTACLE_DISTANCE,
            10,
        )
        self._set_msg_rate(
            mavutil.mavlink.MAVLINK_MSG_ID_DISTANCE_SENSOR,
            10,
        )

        # `*_n_b` reads TO navigation frame FROM body frame
        self.translation_n_b = np.zeros(3, dtype=np.float64)
        self.rotation_n_b = Rotation.identity()

    def _set_msg_rate(self, msg_id: int, hz: float):
        # Mavlink expects its frequencies in microseconds
        interval_microseconds = int(1e6 / hz)

        # Find parameter settings here:
        # https://mavlink.io/en/messages/common.html#MAV_CMD_SET_MESSAGE_INTERVAL
        self.master.mav.command_long_send(
            self.master.target_system,
            self.master.target_component,
            mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
            0,
            msg_id,
            interval_microseconds,
            0,
            0,
            0,
            0,
            0,
        )

    def update(self):
        """Drain queued MAVLink packets to refresh the latest translation
        and rotation."""
        while True:
            # msg = self.master.recv_match(
            #     type=["ATTITUDE_QUATERNION", "LOCAL_POSITION_NED"],
            #     blocking=False,
            # )
            msg = self.master.recv_match(blocking=False)
            if msg is None:
                break

            msg_type = msg.get_type()

            if msg.get_type() in {"OBSTACLE_DISTANCE", "DISTANCE_SENSOR"}:
                print(msg.get_type(), msg.to_dict())

            if msg_type == "ATTITUDE_QUATERNION":
                # Scipy expects `[x, y, z, w]`, while MAVLink return `[w, x, y, z]`
                # Invert to get Body -> NED
                rot_b_n = Rotation.from_quat([msg.q2, msg.q3, msg.q4, msg.q1])
                self.rotation_n_b = rot_b_n.inv()

            elif msg_type == "LOCAL_POSITION_NED":
                self.translation_n_b = np.array([msg.x, msg.y, msg.z], dtype=np.float64)

    def get_body_pose(self) -> Tf:
        """Return transformation matrix from Body (FRD) -> Local NED."""
        self.update()
        return Tf.from_components(self.translation_n_b, self.rotation_n_b)

    def get_sensor_pose(self, tf_b_s: Tf) -> Tf:
        self.update()
        return Tf.from_components(self.translation_n_b, self.rotation_n_b) * tf_b_s
