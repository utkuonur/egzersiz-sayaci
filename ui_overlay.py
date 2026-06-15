from __future__ import annotations
from typing import List, Optional, Tuple
import cv2
import numpy as np
from config import Config, EXERCISE_CONFIG, RepState
from pose_detector import PoseDetector

_COL_BG         = (30, 30, 30)
_COL_BG_WARN    = (0, 0, 180)
_COL_WHITE      = (255, 255, 255)
_COL_GREEN      = (0, 230, 118)
_COL_CYAN       = (230, 216, 0)
_COL_YELLOW     = (0, 220, 255)
_COL_RED        = (60, 60, 255)
_COL_PURPLE     = (200, 100, 220)
_COL_ACCENT     = (255, 180, 0)
_COL_DIM        = (140, 140, 140)
_COL_BAR_BG     = (60, 60, 60)
_COL_BAR_FILL   = (0, 200, 120)
_FONT           = cv2.FONT_HERSHEY_SIMPLEX
_FONT_BOLD      = cv2.FONT_HERSHEY_DUPLEX


class UIOverlay:
    def render(
        self,
        frame: np.ndarray,
        config: Config,
        detector: PoseDetector,
        angle_left: Optional[float],
        angle_right: Optional[float],
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        detector.draw(frame)
        self._draw_angle_at_joint(frame, detector, config, angle_left, angle_right)
        self._draw_info_panel(frame, config, w, h)
        self._draw_rep_counter(frame, config, w, h)
        if config.form_feedback:
            self._draw_form_feedback(frame, config, w, h)
        self._draw_progress_bar(frame, config, angle_left, angle_right, w, h)
        if config.warnings:
            self._draw_warnings(frame, config.warnings, w, h)
        self._draw_exercise_selector(frame, config, w, h)
        return frame

    @staticmethod
    def _draw_rounded_rect(
        frame: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        alpha: float = 0.75,
        radius: int = 12,
    ) -> None:
        overlay = frame.copy()
        x1, y1 = pt1
        x2, y2 = pt2
        r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
        cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(overlay, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(overlay, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(overlay, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(overlay, (x2 - r, y2 - r), r, color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    def _draw_info_panel(
        self,
        frame: np.ndarray,
        config: Config,
        w: int,
        h: int,
    ) -> None:
        panel_w, panel_h = 310, 115
        margin = 15
        self._draw_rounded_rect(
            frame,
            (margin, margin),
            (margin + panel_w, margin + panel_h),
            _COL_BG,
            alpha=0.80,
        )
        cv2.putText(
            frame, "AI FITNESS ANTRENORU",
            (margin + 12, margin + 30),
            _FONT_BOLD, 0.6, _COL_ACCENT, 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, f"Egzersiz: {config.exercise.name}",
            (margin + 12, margin + 58),
            _FONT, 0.55, _COL_WHITE, 1, cv2.LINE_AA,
        )
        persp = "YAN" if config.exercise.perspective == "side" else "ON"
        cv2.putText(
            frame, f"Kamera: {persp} gorunum",
            (margin + 12, margin + 82),
            _FONT, 0.45, _COL_DIM, 1, cv2.LINE_AA,
        )
        _state_tr = {"IDLE": "BEKLEME", "UP": "YUKARI", "DOWN": "ASAGI"}
        state_str = _state_tr.get(config.state.name, config.state.name)
        state_col = _COL_GREEN if config.state == RepState.UP else (
            _COL_RED if config.state == RepState.DOWN else _COL_DIM
        )
        cv2.putText(
            frame, f"DURUM: {state_str}",
            (margin + 12, margin + 105),
            _FONT, 0.45, state_col, 1, cv2.LINE_AA,
        )

    def _draw_rep_counter(
        self,
        frame: np.ndarray,
        config: Config,
        w: int,
        h: int,
    ) -> None:
        box_w, box_h = 160, 95
        margin = 15
        x1 = w - margin - box_w
        y1 = margin
        self._draw_rounded_rect(frame, (x1, y1), (x1 + box_w, y1 + box_h), _COL_BG, 0.80)
        cv2.putText(
            frame, "TEKRAR",
            (x1 + 15, y1 + 28),
            _FONT_BOLD, 0.55, _COL_CYAN, 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, str(config.rep_count),
            (x1 + 15, y1 + 78),
            _FONT_BOLD, 1.8, _COL_WHITE, 2, cv2.LINE_AA,
        )

    def _draw_form_feedback(
        self,
        frame: np.ndarray,
        config: Config,
        w: int,
        h: int,
    ) -> None:
        margin = 15
        box_w = 320
        line_h = 28
        n = len(config.form_feedback)
        panel_h = n * line_h + 16
        x1 = w - margin - box_w
        y1 = margin + 95 + 10
        self._draw_rounded_rect(
            frame,
            (x1, y1),
            (x1 + box_w, y1 + panel_h),
            _COL_BG, 0.80, radius=8,
        )
        for i, msg in enumerate(config.form_feedback):
            ty = y1 + 20 + i * line_h
            cv2.putText(
                frame, msg,
                (x1 + 10, ty),
                _FONT, 0.48, _COL_RED, 1, cv2.LINE_AA,
            )

    @staticmethod
    def _draw_angle_at_joint(
        frame: np.ndarray,
        detector: PoseDetector,
        config: Config,
        angle_left: Optional[float],
        angle_right: Optional[float],
    ) -> None:
        h, w = frame.shape[:2]
        exercise = config.exercise
        for angle, triplet, label in [
            (angle_left, exercise.landmarks_left, "L"),
            (angle_right, exercise.landmarks_right, "R"),
        ]:
            if angle is None:
                continue
            vertex_lm = detector.get_landmark(triplet[1])
            if vertex_lm is None:
                continue
            px = int(vertex_lm.x * w)
            py = int(vertex_lm.y * h)
            text = f"{int(angle)} derece"
            (tw, th), _ = cv2.getTextSize(text, _FONT, 0.5, 1)
            cv2.rectangle(
                frame,
                (px + 10, py - th - 6),
                (px + 10 + tw + 10, py + 6),
                _COL_BG, -1,
            )
            cv2.putText(
                frame, text,
                (px + 15, py),
                _FONT, 0.5, _COL_YELLOW, 1, cv2.LINE_AA,
            )

    def _draw_progress_bar(
        self,
        frame: np.ndarray,
        config: Config,
        angle_left: Optional[float],
        angle_right: Optional[float],
        w: int,
        h: int,
    ) -> None:
        angle = None
        if angle_left is not None and angle_right is not None:
            angle = (angle_left + angle_right) / 2.0
        elif angle_left is not None:
            angle = angle_left
        elif angle_right is not None:
            angle = angle_right
        if angle is None:
            return
        exercise = config.exercise
        lo, hi = exercise.angle_down, exercise.angle_up
        pct = max(0.0, min(1.0, (angle - lo) / (hi - lo))) if hi != lo else 0.5
        bar_h = 18
        margin = 15
        bar_y = h - margin - bar_h - 40
        bar_x1 = margin + 10
        bar_x2 = w - margin - 10
        bar_w = bar_x2 - bar_x1
        self._draw_rounded_rect(
            frame,
            (bar_x1 - 5, bar_y - 5),
            (bar_x2 + 5, bar_y + bar_h + 5),
            _COL_BG, 0.65, radius=8,
        )
        cv2.rectangle(frame, (bar_x1, bar_y), (bar_x2, bar_y + bar_h), _COL_BAR_BG, -1)
        fill_x = int(bar_x1 + pct * bar_w)
        if fill_x > bar_x1:
            cv2.rectangle(frame, (bar_x1, bar_y), (fill_x, bar_y + bar_h), _COL_BAR_FILL, -1)
        pct_text = f"{int(pct * 100)}%"
        cv2.putText(
            frame, pct_text,
            (fill_x + 5, bar_y + bar_h - 3),
            _FONT, 0.4, _COL_WHITE, 1, cv2.LINE_AA,
        )

    @staticmethod
    def _draw_warnings(
        frame: np.ndarray,
        warnings: List[str],
        w: int,
        h: int,
    ) -> None:
        banner_h = 40 * len(warnings) + 20
        y_start = h // 2 - banner_h // 2
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (40, y_start),
            (w - 40, y_start + banner_h),
            _COL_BG_WARN, -1,
        )
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        for i, msg in enumerate(warnings):
            (tw, _), _ = cv2.getTextSize(msg, _FONT_BOLD, 0.7, 2)
            tx = (w - tw) // 2
            ty = y_start + 35 + i * 40
            cv2.putText(
                frame, msg,
                (tx, ty),
                _FONT_BOLD, 0.7, _COL_WHITE, 2, cv2.LINE_AA,
            )

    def _draw_exercise_selector(
        self,
        frame: np.ndarray,
        config: Config,
        w: int,
        h: int,
    ) -> None:
        strip_h = 35
        margin = 15
        y1 = h - margin - strip_h
        y2 = h - margin
        self._draw_rounded_rect(frame, (margin, y1), (w - margin, y2), _COL_BG, 0.75, radius=8)
        num = len(EXERCISE_CONFIG)
        slot_w = (w - 2 * margin) // num
        for i, (key, entry) in enumerate(EXERCISE_CONFIG.items()):
            cx = margin + i * slot_w + slot_w // 2
            cy = y1 + strip_h // 2 + 5
            label = f"[{key}] {entry.name}"
            col = _COL_ACCENT if key == config.current_key else _COL_DIM
            scale = 0.34 if key == config.current_key else 0.30
            thickness = 1
            (tw, _), _ = cv2.getTextSize(label, _FONT, scale, thickness)
            cv2.putText(
                frame, label,
                (cx - tw // 2, cy),
                _FONT, scale, col, thickness, cv2.LINE_AA,
            )
        hint = "R=Sifirla  Q=Cikis"
        cv2.putText(
            frame, hint,
            (w - 195, 130),
            _FONT, 0.4, _COL_DIM, 1, cv2.LINE_AA,
        )