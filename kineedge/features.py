"""Arm-raise view of the generic signal module, kept so existing callers keep working.

Projected 2D arm-to-torso angle with visibility gating. Not a clinical joint angle.
New code should use kineedge.signals with an ExerciseSpec.
"""
from __future__ import annotations

from . import exercises
from .signals import MARGIN, MIN_VISIBILITY, Observation, angle_between, observe as _observe  # noqa: F401

_ARM = exercises.get("single_arm_raise_front")
FEATURE_VERSION = _ARM.feature_version
SIDES = {side: _ARM.indices(side) for side in _ARM.sides}


def observe(landmarks, side: str, width: int, height: int) -> Observation:
    if side not in SIDES:
        raise ValueError("side must be left or right")
    return _observe(landmarks, _ARM, side, width, height)
