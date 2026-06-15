from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Literal, Tuple

import mediapipe as mp

_lm = mp.solutions.pose.PoseLandmark

LEFT_SHOULDER: int = _lm.LEFT_SHOULDER
RIGHT_SHOULDER: int = _lm.RIGHT_SHOULDER
LEFT_ELBOW: int = _lm.LEFT_ELBOW
RIGHT_ELBOW: int = _lm.RIGHT_ELBOW
LEFT_WRIST: int = _lm.LEFT_WRIST
RIGHT_WRIST: int = _lm.RIGHT_WRIST
LEFT_HIP: int = _lm.LEFT_HIP
RIGHT_HIP: int = _lm.RIGHT_HIP
LEFT_KNEE: int = _lm.LEFT_KNEE
RIGHT_KNEE: int = _lm.RIGHT_KNEE
LEFT_ANKLE: int = _lm.LEFT_ANKLE
RIGHT_ANKLE: int = _lm.RIGHT_ANKLE


class RepState(Enum):
    IDLE = auto()
    UP = auto()
    DOWN = auto()


@dataclass(frozen=True)
class ExerciseEntry:
    name: str
    landmarks_left: Tuple[int, int, int]
    landmarks_right: Tuple[int, int, int]
    angle_up: float
    angle_down: float
    perspective: Literal["side", "front"]
    count_on_up: bool = True


EXERCISE_CONFIG: Dict[int, ExerciseEntry] = {
    1: ExerciseEntry(
        name="Biceps Curl",
        landmarks_left=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        landmarks_right=(RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
        angle_up=160.0,
        angle_down=40.0,
        perspective="front",
        count_on_up=True,
    ),
    2: ExerciseEntry(
        name="Squat",
        landmarks_left=(LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
        landmarks_right=(RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
        angle_up=170.0,
        angle_down=115.0,
        perspective="side",
        count_on_up=True,
    ),
    3: ExerciseEntry(
        name="Sinav",
        landmarks_left=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        landmarks_right=(RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
        angle_up=160.0,
        angle_down=80.0,
        perspective="side",
        count_on_up=True,
    ),
    4: ExerciseEntry(
        name="Dips",
        landmarks_left=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        landmarks_right=(RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
        angle_up=160.0,
        angle_down=70.0,
        perspective="side",
        count_on_up=True,
    ),
    5: ExerciseEntry(
        name="Bench Press",
        landmarks_left=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        landmarks_right=(RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
        angle_up=160.0,
        angle_down=80.0,
        perspective="side",
        count_on_up=True,
    ),
    6: ExerciseEntry(
        name="Deadlift",
        landmarks_left=(LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
        landmarks_right=(RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE),
        angle_up=160.0,
        angle_down=100.0,
        perspective="side",
        count_on_up=True,
    ),
    7: ExerciseEntry(
        name="Mekik",
        landmarks_left=(LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
        landmarks_right=(RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE),
        angle_up=105.0,
        angle_down=60.0,
        perspective="side",
        count_on_up=True,
    ),
}


@dataclass
class Config:
    current_key: int = 1
    rep_count: int = 0
    state: RepState = RepState.IDLE
    warnings: List[str] = field(default_factory=list)
    form_feedback: List[str] = field(default_factory=list)
    smoothing_window: int = 5

    @property
    def exercise(self) -> ExerciseEntry:
        return EXERCISE_CONFIG[self.current_key]

    def select_exercise(self, key: int) -> None:
        if key not in EXERCISE_CONFIG:
            return
        self.current_key = key
        self.rep_count = 0
        self.state = RepState.IDLE
        self.warnings.clear()
        self.form_feedback.clear()

    def reset(self) -> None:
        self.rep_count = 0
        self.state = RepState.IDLE
        self.warnings.clear()
        self.form_feedback.clear()
