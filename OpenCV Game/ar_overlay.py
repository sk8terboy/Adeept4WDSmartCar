import sys
import math
import threading
from pathlib import Path

import cv2
import numpy as np


AR_PROJECT = Path(__file__).with_name("Augmented-Reality")
AR_DATA = AR_PROJECT / "data"
sys.path.insert(0, str(AR_PROJECT))

# Translation is in the rotated mesh axes: vertical, marker normal, horizontal.
MODEL_CONFIGS = {
    "fox": {
        "label": "Renard",
        "model_path": (
            AR_DATA / "3d_objects" / "fox" / "low-poly-fox-by-pixelmannen.obj"
        ),
        "texture_path": AR_DATA / "3d_objects" / "fox" / "texture.png",
        "scale": 4,
        "translation": (0.0, -72.0, 0.0),
        "side_view": True,
        "yaw_degrees": 45,
    },
    "armored-truck": {
        "label": "Camion blindé",
        "model_path": (
            AR_DATA / "3d_objects" / "armored-truck" / "armored-truck_simplified.obj"
        ),
        "texture_path": (
            AR_DATA / "3d_objects" / "armored-truck" / "armored-truck_body_basecolor.jpg"
        ),
        "scale": 60,
        "translation": (0.0, -3.5, 0.0),
        "side_view": True,
        "yaw_degrees": 45,
        "texture_mapping": True,
    },
    "tata-signa-cargo-truck": {
        "label": "Camion Tata Signa Cargo",
        "model_path": (
            AR_DATA
            / "3d_objects"
            / "tata-signa-cargo-truck-low-poly-game-ready-pbr"
            / "Truck_low_poly.fbx"
        ),
        "texture_path": None,
        "scale": 0.3,
        "translation": (0.0, 0.0, 0.0),
        "side_view": True,
        "yaw_degrees": 45,
        "texture_mapping": True,
    },
}
ACTIVE_MODEL = "fox"

import aruco_module
from my_constants import A as CALIBRATED_CAMERA_MATRIX
from my_constants import FREQUENCY as MARKER_REDETECTION_INTERVAL
from my_constants import feature_params, lk_params
from object_module import augment, three_d_object
from utils import get_extended_RT


class AugmentedReality:
    CALIBRATION_SIZE = (1280, 720)
    HOMOGRAPHY_SMOOTHING = 0.35
    MIN_TRACKED_POINTS = 6

    def __init__(self, frame_size):
        self._previous_homography = None
        self._homography = None
        self._previous_gray = None
        self._tracking_points = None
        self._frames_since_detection = MARKER_REDETECTION_INTERVAL
        marker_image = cv2.imread(str(AR_DATA / "m1.png"))
        if marker_image is None:
            raise FileNotFoundError(f"Marqueur AR introuvable : {AR_DATA / 'm1.png'}")
        marker_image = cv2.resize(
            marker_image,
            (480, 480),
            interpolation=cv2.INTER_CUBIC,
        )
        self.marker = cv2.cvtColor(marker_image, cv2.COLOR_BGR2GRAY)
        height, width = self.marker.shape
        self._marker_features = cv2.goodFeaturesToTrack(
            self.marker,
            **feature_params,
        )
        if (
            self._marker_features is None
            or len(self._marker_features) < self.MIN_TRACKED_POINTS
        ):
            raise RuntimeError("Le marqueur ne contient pas assez de points à suivre.")

        marker_corners = (
            np.array([[0, 0], [0, width], [height, width], [height, 0]])
            .reshape(4, 1, 2)
        )
        self.marker_signatures = [
            aruco_module.get_bit_sig(
                self.marker,
                np.roll(marker_corners, -rotation, axis=0),
            )
            for rotation in range(4)
        ]

        self._model_lock = threading.Lock()
        self._model_update_lock = threading.Lock()
        self._model_state = self._build_model(ACTIVE_MODEL)

        frame_width, frame_height = frame_size
        scale_x = frame_width / self.CALIBRATION_SIZE[0]
        scale_y = frame_height / self.CALIBRATION_SIZE[1]
        scale_matrix = np.diag([scale_x, scale_y, 1.0])
        self.camera_matrix = scale_matrix @ np.asarray(
            CALIBRATED_CAMERA_MATRIX,
            dtype=np.float64,
        )

    @staticmethod
    def available_models():
        return [
            {"id": model_id, "label": config["label"]}
            for model_id, config in MODEL_CONFIGS.items()
        ]

    @property
    def active_model(self):
        with self._model_lock:
            return self._model_state[0]

    def select_model(self, model_id):
        if model_id not in MODEL_CONFIGS:
            raise ValueError(f"Modèle inconnu : {model_id}")

        with self._model_update_lock:
            with self._model_lock:
                if self._model_state[0] == model_id:
                    return model_id
            model_state = self._build_model(model_id)
            with self._model_lock:
                self._model_state = model_state
        return model_id

    @staticmethod
    def _build_model(model_id):
        model_config = MODEL_CONFIGS[model_id]
        texture_path = model_config["texture_path"]
        model = three_d_object(
            str(model_config["model_path"]),
            str(texture_path) if texture_path is not None else None,
        )
        model.use_texture_mapping = model_config.get("texture_mapping", False)
        original_vertices = np.asarray(model.vertices, dtype=np.float32)
        cos_yaw = math.cos(math.radians(model_config["yaw_degrees"]))
        sin_yaw = math.sin(math.radians(model_config["yaw_degrees"]))
        translation = np.asarray(model_config["translation"], dtype=np.float32)

        def rotate_yaw(vertices):
            oriented = np.empty_like(vertices)
            oriented[:, 0] = vertices[:, 0]
            oriented[:, 1] = cos_yaw * vertices[:, 1] - sin_yaw * vertices[:, 2]
            oriented[:, 2] = sin_yaw * vertices[:, 1] + cos_yaw * vertices[:, 2]
            return oriented

        def rotate_180_around_marker_normal(vertices):
            oriented = vertices.copy()
            oriented[:, 0] *= -1
            oriented[:, 2] *= -1
            return oriented

        if model_config["side_view"]:
            model_vertices = np.column_stack(
                (
                    original_vertices[:, 1],
                    -original_vertices[:, 0],
                    original_vertices[:, 2],
                )
            )
            min_x, min_y, min_z = original_vertices.min(axis=0)
            max_x, _, max_z = original_vertices.max(axis=0)
            ground_plane = np.array(
                [
                    [min_y, -min_x, min_z],
                    [min_y, -max_x, min_z],
                    [min_y, -max_x, max_z],
                    [min_y, -min_x, max_z],
                ],
                dtype=np.float32,
            )
            model.ground_plane = (
                rotate_180_around_marker_normal(rotate_yaw(ground_plane))
                + translation
            ).tolist()
        else:
            model_vertices = np.column_stack(
                (
                    -original_vertices[:, 0],
                    -original_vertices[:, 1],
                    original_vertices[:, 2],
                )
            )
        model.vertices = (
            rotate_180_around_marker_normal(rotate_yaw(model_vertices))
            + translation
        ).tolist()
        return model_id, model, model_config["scale"]

    @staticmethod
    def _normalize_homography(homography):
        homography = np.asarray(homography, dtype=np.float64)
        if abs(homography[2, 2]) > 1e-9:
            homography = homography / homography[2, 2]
        return homography

    def _reset_tracking(self, gray, homography):
        self._homography = self._normalize_homography(homography)
        self._previous_gray = gray
        self._tracking_points = cv2.perspectiveTransform(
            self._marker_features,
            self._homography,
        )

    def _track_marker(self, gray):
        previous_gray = self._previous_gray
        previous_points = self._tracking_points
        self._previous_gray = gray
        if previous_gray is None or previous_points is None:
            return None

        current_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            gray,
            previous_points,
            None,
            **lk_params,
        )
        if current_points is None or forward_status is None:
            self._tracking_points = None
            self._homography = None
            return None

        returned_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            previous_gray,
            current_points,
            None,
            **lk_params,
        )
        if returned_points is None or backward_status is None:
            self._tracking_points = None
            self._homography = None
            return None

        forward_backward_error = np.linalg.norm(
            previous_points - returned_points,
            axis=2,
        ).reshape(-1)
        valid = (
            (forward_status.reshape(-1) == 1)
            & (backward_status.reshape(-1) == 1)
            & (forward_backward_error < 1.0)
        )
        previous_points = previous_points[valid]
        current_points = current_points[valid]
        if len(current_points) < self.MIN_TRACKED_POINTS:
            self._tracking_points = None
            self._homography = None
            return None

        frame_transform, inliers = cv2.findHomography(
            previous_points,
            current_points,
            cv2.RANSAC,
            3.0,
        )
        if frame_transform is None or inliers is None:
            self._tracking_points = None
            self._homography = None
            return None

        inliers = inliers.reshape(-1).astype(bool)
        if np.count_nonzero(inliers) < self.MIN_TRACKED_POINTS:
            self._tracking_points = None
            self._homography = None
            return None

        self._homography = self._normalize_homography(
            frame_transform @ self._homography
        )
        self._tracking_points = current_points[inliers].reshape(-1, 1, 2)
        return self._homography

    def apply(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        homography = self._track_marker(gray)
        self._frames_since_detection += 1

        should_reacquire = (
            homography is None
            or self._frames_since_detection >= MARKER_REDETECTION_INTERVAL
        )
        if should_reacquire:
            found, detected_homography = aruco_module.find_homography_aruco(
                frame,
                self.marker,
                self.marker_signatures,
            )
            self._frames_since_detection = 0
            if found and detected_homography is not None:
                self._reset_tracking(gray, detected_homography)
                homography = self._homography
            elif self._homography is None:
                self._previous_homography = None
                return frame

        if homography is None:
            homography = self._homography
        if homography is None:
            return frame

        if self._previous_homography is None:
            self._previous_homography = homography.copy()
        else:
            homography = (
                (1 - self.HOMOGRAPHY_SMOOTHING) * self._previous_homography
                + self.HOMOGRAPHY_SMOOTHING * homography
            )
            homography = self._normalize_homography(homography)
            self._previous_homography = homography

        rotation_translation = get_extended_RT(self.camera_matrix, homography)
        projection = self.camera_matrix @ rotation_translation
        with self._model_lock:
            _, model, model_scale = self._model_state
        return augment(frame, model, projection, self.marker, scale=model_scale)
