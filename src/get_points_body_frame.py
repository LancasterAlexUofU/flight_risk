import numpy as np
from scipy.spatial.transform import RigidTransform as Tf
from scipy.spatial.transform import Rotation

from get_pose import PoseClient


class PointTransformer:
    def __init__(self, pose_client: PoseClient, tf_b_s: Tf):
        """
        Parameters
        ----------
        pose_client : Client used to get current pose of drove over MAVLink
        tf_b_s : The fixed transformation to the body frame from the sensor frame.
        """
        self.pose_client = pose_client
        self.tf_b_s = tf_b_s
        self.points_navigation = np.empty(0)
        self.tf_n_s: Tf
        self.update_current_pose()

    def update_points_navigation(self, points_navigation: np.ndarray):
        self.points_navigation = points_navigation

    def get_points_to_navigation_from_sensor(
        self, points_sensor: np.ndarray
    ) -> np.ndarray:
        return self.tf_n_s.apply(points_sensor)

    def get_points_to_sensor_from_navigation(self) -> np.ndarray:
        return self.tf_n_s.inv().apply(self.points_navigation)

    def set_current_pose(self, tf_n_s: Tf):
        """Sets the pose that coorelates with the time in which the sensor reading took place"""
        self.tf_n_s = tf_n_s

    def update_current_pose(self):
        self.tf_n_s = self.pose_client.get_sensor_pose(self.tf_b_s)
