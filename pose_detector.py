from __future__ import annotations
from typing import List, Optional
import cv2
import mediapipe as mp
import numpy as np
from config import (
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_HIP, RIGHT_HIP,
)


class Landmark:
    __slots__ = ("x", "y", "z", "visibility")

    def __init__(self, x: float, y: float, z: float, visibility: float) -> None:
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility

    def __repr__(self) -> str:
        return (f"Landmark(x={self.x:.3f}, y={self.y:.3f}, "
                f"z={self.z:.3f}, vis={self.visibility:.2f})")


class PoseDetector:
    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._mp_pose = mp.solutions.pose
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._pose = self._mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=smooth_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._results: Optional[object] = None
        self._landmarks: Optional[List[Landmark]] = None

    def process(self, bgr_frame: np.ndarray) -> Optional[List[Landmark]]:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        self._results = self._pose.process(rgb)
        rgb.flags.writeable = True
        if self._results.pose_landmarks is None:
            self._landmarks = None
            return None
        self._landmarks = [
            Landmark(lm.x, lm.y, lm.z, lm.visibility)
            for lm in self._results.pose_landmarks.landmark
        ]
        return self._landmarks

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if self._results and self._results.pose_landmarks:
            self._mp_draw.draw_landmarks(
                frame,
                self._results.pose_landmarks,
                self._mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self._mp_styles.get_default_pose_landmarks_style(),
            )
        return frame

    def get_landmark(self, idx: int) -> Optional[Landmark]:
        if self._landmarks is None or idx >= len(self._landmarks):
            return None
        return self._landmarks[idx]

    def shoulder_x_distance(self) -> Optional[float]:
        left = self.get_landmark(LEFT_SHOULDER)
        right = self.get_landmark(RIGHT_SHOULDER)
        if left is None or right is None:
            return None
        return abs(left.x - right.x)

    def hip_x_distance(self) -> Optional[float]:
        left = self.get_landmark(LEFT_HIP)
        right = self.get_landmark(RIGHT_HIP)
        if left is None or right is None:
            return None
        return abs(left.x - right.x)

    def close(self) -> None:
        self._pose.close()

    def __enter__(self) -> "PoseDetector":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
