import numpy as np
from scipy.spatial.transform import RigidTransform as Tf
from scipy.spatial.transform import Rotation

from get_pose import PoseClient


class PointTransformer:
    def __init__(
        self, pose_client: PoseClient, tf_s_b: Tf, points_navigation: np.ndarray
    ):
        self.pose_client = pose_client
        self.tf_s_b = tf_s_b
        self.points_navigation = points_navigation
        self.tf_n_s: Tf
        self.update_current_pose()

    def update_points_navigation(self, points_navigation: np.ndarray):
        self.points_navigation = points_navigation

    def get_points_to_body_from_sensor(self, points_sensor: np.ndarray):

    def update_current_pose(self):
        tf_n_b: Tf = self.pose_client.get_pose()
        self.tf_n_s = tf_n_b * self.tf_s_b

    def get_rotation_to_sensor_from_navigation(self) -> Rotation:
        return self.tf_n_s.rotation.inv()

    def get_translation_to_navigation_from_sensor(self) -> np.ndarray:
        return self.tf_n_s.translation
