import numpy as np
from scipy.spatial.transform import RigidTransform as Tf
from scipy.spatial.transform import Rotation

from get_pose import PoseClient


class EgocentricMap:
    def __init__(
        self,
        pose_client: PoseClient,
        max_sensor_range: float,
        resolution: float,
        acceptable_plane_tilt: float,
        tf_b_s: Tf,
        normal_sensor: np.ndarray | None = None,
    ):
        """
        pose_client : Client used to get current pose of drove over MAVLink
        max_sensor_range : Maximum range of the sensor, in meters
        resolution : Meters per cell in the map
            Ex: 0.05 resolutions means each cell in the map represents
            a 5 cm x 5cm square in the real world
        acceptable_plane_shift : Amount the current plane can shift from
            the reference plane to still be considered the same plane, 
            in degrees.
        tf_b_s : The fixed transformation to the body frame from the sensor frame.
        normal_sensor : Normal plane that the sensor lies on.
            Defaults to [0, 0, 1], as sensors are typically alligned
            with the drones normal. A drone's normal is typically the
            yaw angle, where a drone can rotate on the yaw angle and will
            still be in the same plane slice.
        """
        self.pose_client = pose_client
        self.max_lidar_range = max_sensor_range
        self.resolution = resolution

        # Added padding by doubling internal map size so the the map can
        # keep track of out-of-range points before removing them instead
        # of points being immediately removed.
        length = int(np.ceil(self.max_lidar_range / self.resolution)) * 2
        self.map = np.zeros((length, length), dtype=bool)

        self.acceptable_plane_tilt = acceptable_plane_tilt
        self.tf_b_s = tf_b_s

        self.points_navigation = np.empty(0)

        if normal_sensor is None:
            normal_sensor = np.ndarray([0, 0, 1])
        self.normal_sensor = normal_sensor

        self.normal_reference_ned: Rotation
        self.update_normal_reference()

    def update_normal_reference(self):
        rotation_n_s = self.pose_client.get_sensor_pose(self.tf_b_s).rotation
        self.normal_reference_ned = rotation_n_s.apply(self.normal_sensor)

    def set_normal_reference(self, tf_n_s: Tf):
        self.normal_reference_ned = tf_n_s.rotation.apply(self.normal_sensor)

    def add_points_navigation(self, points_navigation: np.ndarray):
        self.points_navigation = np.append(self.points_navigation, points_navigation)

    def remove_points_navigation(self, points_navigation_indicies: np.ndarray):
        self.points_navigation = np.delete(
            self.points_navigation, points_navigation_indicies
        )

    def compute_plane_error(self, tf_n_s: Tf):
        normal_current_ned = tf_n_s.rotation.apply(self.normal_sensor)
        plane_error_rad = np.arctan2(
            np.linalg.norm(
                np.cross(self.normal_reference_ned.as_matrix(), normal_current_ned)
            ),
            np.dot(self.normal_reference_ned.as_matrix(), normal_current_ned),
        )
        return plane_error_rad

    def check_sensor_plane_tilt(self, tf_n_s: Tf):
        plane_error_rad = self.compute_plane_error(tf_n_s)

        if plane_error_rad > np.deg2rad(self.acceptable_plane_tilt):
            reset_map()

    def reset_map(self):

