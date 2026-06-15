from __future__ import annotations
import math
from collections import deque
from typing import Deque, List, Optional, Tuple
import numpy as np
from config import Config, ExerciseEntry, RepState
from config import (
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_HIP, RIGHT_HIP,
    LEFT_KNEE, RIGHT_KNEE,
)
from pose_detector import Landmark, PoseDetector


class ExerciseAnalyzer:
    _SIDE_MAX_SHOULDER_DX: float = 0.10
    _FRONT_MIN_SHOULDER_DX: float = 0.05

    def __init__(self, smoothing_window: int = 5) -> None:
        self._smoothing_window: int = smoothing_window
        self._angle_buffer_left: Deque[float] = deque(maxlen=smoothing_window)
        self._angle_buffer_right: Deque[float] = deque(maxlen=smoothing_window)
        self._buffered_exercise_key: Optional[int] = None

    def update(
        self,
        detector: PoseDetector,
        config: Config,
    ) -> Tuple[Optional[float], Optional[float]]:
        config.warnings.clear()
        config.form_feedback.clear()
        exercise = config.exercise

        if self._buffered_exercise_key != config.current_key:
            self._angle_buffer_left.clear()
            self._angle_buffer_right.clear()
            self._buffered_exercise_key = config.current_key

        if not self._check_visibility(detector, exercise, config):
            return None, None

        if not self._check_perspective(detector, exercise, config):
            return None, None

        raw_left = self._compute_angle(detector, exercise.landmarks_left)
        raw_right = self._compute_angle(detector, exercise.landmarks_right)
        if raw_left is None and raw_right is None:
            config.warnings.append("UYARI: Aci hesaplanamadi")
            return None, None

        smoothed_left: Optional[float] = None
        smoothed_right: Optional[float] = None
        if raw_left is not None:
            self._angle_buffer_left.append(raw_left)
            smoothed_left = self._moving_average(self._angle_buffer_left)
        if raw_right is not None:
            self._angle_buffer_right.append(raw_right)
            smoothed_right = self._moving_average(self._angle_buffer_right)

        primary_angle = self._pick_primary(smoothed_left, smoothed_right)
        if primary_angle is None:
            return smoothed_left, smoothed_right

        self._update_state_machine(primary_angle, config)
        self._check_form(detector, config)
        return smoothed_left, smoothed_right

    @staticmethod
    def _compute_angle(
        detector: PoseDetector,
        landmarks: Tuple[int, int, int],
    ) -> Optional[float]:
        a_lm = detector.get_landmark(landmarks[0])
        b_lm = detector.get_landmark(landmarks[1])
        c_lm = detector.get_landmark(landmarks[2])
        if a_lm is None or b_lm is None or c_lm is None:
            return None
        ba = np.array([a_lm.x - b_lm.x, a_lm.y - b_lm.y])
        bc = np.array([c_lm.x - b_lm.x, c_lm.y - b_lm.y])
        angle_rad = math.atan2(bc[1], bc[0]) - math.atan2(ba[1], ba[0])
        angle_deg = abs(math.degrees(angle_rad))
        if angle_deg > 180.0:
            angle_deg = 360.0 - angle_deg
        return angle_deg

    @staticmethod
    def _moving_average(buffer: Deque[float]) -> float:
        return sum(buffer) / len(buffer)

    @staticmethod
    def _pick_primary(
        left: Optional[float],
        right: Optional[float],
    ) -> Optional[float]:
        if left is not None and right is not None:
            return (left + right) / 2.0
        return left if left is not None else right

    @staticmethod
    def _check_visibility(
        detector: PoseDetector,
        exercise: ExerciseEntry,
        config: Config,
    ) -> bool:
        def _side_visible(triplet: Tuple[int, int, int]) -> bool:
            for idx in triplet:
                lm = detector.get_landmark(idx)
                if lm is None or lm.visibility < 0.5:
                    return False
            return True

        left_ok = _side_visible(exercise.landmarks_left)
        right_ok = _side_visible(exercise.landmarks_right)
        if not left_ok and not right_ok:
            config.warnings.append("UYARI: Eklem noktalari net gorunmuyor")
            return False
        return True

    @staticmethod
    def _check_perspective(
        detector: PoseDetector,
        exercise: ExerciseEntry,
        config: Config,
    ) -> bool:
        dx = detector.shoulder_x_distance()
        if dx is None:
            return True
        if exercise.perspective == "side" and dx > ExerciseAnalyzer._SIDE_MAX_SHOULDER_DX:
            config.warnings.append("UYARI: Lutfen kameraya yan donun")
            return False
        if exercise.perspective == "front" and dx < ExerciseAnalyzer._FRONT_MIN_SHOULDER_DX:
            config.warnings.append("UYARI: Lutfen kameraya cepheden bakin")
            return False
        return True

    @staticmethod
    def _update_state_machine(angle: float, config: Config) -> None:
        exercise = config.exercise
        up_thresh = exercise.angle_up
        down_thresh = exercise.angle_down
        if config.state == RepState.IDLE:
            if angle >= up_thresh:
                config.state = RepState.UP
            elif angle <= down_thresh:
                config.state = RepState.DOWN
        elif config.state == RepState.UP:
            if angle <= down_thresh:
                config.state = RepState.DOWN
                if not exercise.count_on_up:
                    config.rep_count += 1
        elif config.state == RepState.DOWN:
            if angle >= up_thresh:
                config.state = RepState.UP
                if exercise.count_on_up:
                    config.rep_count += 1

    @staticmethod
    def _check_form(detector: PoseDetector, config: Config) -> None:
        try:
            key = config.current_key
            if key == 1:
                ExerciseAnalyzer._check_curl_elbow(detector, config)
            elif key == 3:
                ExerciseAnalyzer._check_pushup_alignment(detector, config)
            elif key == 2:
                ExerciseAnalyzer._check_squat_torso(detector, config)
        except Exception:
            pass

    @staticmethod
    def _check_curl_elbow(detector: PoseDetector, config: Config) -> None:
        _ELBOW_DRIFT_THRESH = 0.15
        for s_idx, e_idx in [
            (LEFT_SHOULDER, LEFT_ELBOW),
            (RIGHT_SHOULDER, RIGHT_ELBOW),
        ]:
            s = detector.get_landmark(s_idx)
            e = detector.get_landmark(e_idx)
            if s is None or e is None:
                continue
            if s.visibility < 0.5 or e.visibility < 0.5:
                continue
            if abs(s.x - e.x) > _ELBOW_DRIFT_THRESH:
                config.form_feedback.append("UYARI: Dirseklerini sabit tut!")
                return

    @staticmethod
    def _check_pushup_alignment(detector: PoseDetector, config: Config) -> None:
        _BODY_LINE_THRESH = 160.0
        for s_idx, h_idx, k_idx in [
            (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
            (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE),
        ]:
            s = detector.get_landmark(s_idx)
            h = detector.get_landmark(h_idx)
            k = detector.get_landmark(k_idx)
            if s is None or h is None or k is None:
                continue
            if s.visibility < 0.5 or h.visibility < 0.5 or k.visibility < 0.5:
                continue
            angle = ExerciseAnalyzer._compute_angle(
                detector, (s_idx, h_idx, k_idx)
            )
            if angle is not None and angle < _BODY_LINE_THRESH:
                config.form_feedback.append("UYARI: Vucudunu duz tut!")
                return

    @staticmethod
    def _check_squat_torso(detector: PoseDetector, config: Config) -> None:
        _TORSO_LEAN_THRESH = 45.0
        for s_idx, h_idx in [
            (LEFT_SHOULDER, LEFT_HIP),
            (RIGHT_SHOULDER, RIGHT_HIP),
        ]:
            s = detector.get_landmark(s_idx)
            h = detector.get_landmark(h_idx)
            if s is None or h is None:
                continue
            if s.visibility < 0.5 or h.visibility < 0.5:
                continue
            dx = s.x - h.x
            dy = s.y - h.y
            angle_rad = math.atan2(abs(dx), abs(dy))
            angle_deg = math.degrees(angle_rad)
            if angle_deg > _TORSO_LEAN_THRESH:
                config.form_feedback.append("UYARI: Sirtini dik tut!")
                return
