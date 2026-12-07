"""Landmarks -> one 2D signal for an exercise spec, with visibility gating and abstention reason codes.

Reason codes (unchanged from the hackathon engine): NO_PERSON, MISSING_JOINT, NONFINITE, OUT_OF_FRAME,
LOW_VISIBILITY, DEGENERATE. Joints are checked in the spec's `required` order; the first failure names the reason.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .exercises import ExerciseSpec

MIN_VISIBILITY = 0.5
MARGIN = 0.02


@dataclass
class Observation:
    valid: bool
    angle: float | None
    reason: str


def angle_between(a, b) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if not (np.isfinite(na) and np.isfinite(nb)) or na < 1e-6 or nb < 1e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


def seen(landmarks, idx: int) -> bool:
    """Landmark present, visible enough and inside the frame (with a small margin)."""
    if not landmarks or idx >= len(landmarks):
        return False
    x, y, vis = landmarks[idx][:3]
    return vis >= MIN_VISIBILITY and -MARGIN <= x <= 1 + MARGIN and -MARGIN <= y <= 1 + MARGIN


def observe(landmarks, spec: ExerciseSpec, side: str, width: int, height: int) -> Observation:
    joints = spec.indices(side)  # raises ValueError for an unsupported side
    if not landmarks:
        return Observation(False, None, "NO_PERSON")
    pts = {}
    for name, idx in joints.items():
        if idx >= len(landmarks):
            return Observation(False, None, "MISSING_JOINT")
        x, y, vis = landmarks[idx][:3]
        if not all(np.isfinite((x, y, vis))):
            return Observation(False, None, "NONFINITE")
        if not (-MARGIN <= x <= 1 + MARGIN and -MARGIN <= y <= 1 + MARGIN):
            return Observation(False, None, "OUT_OF_FRAME")
        if vis < MIN_VISIBILITY:
            return Observation(False, None, "LOW_VISIBILITY")
        pts[name] = np.array([x * width, y * height])
    a, vertex, b = spec.signal.points
    angle = angle_between(pts[a] - pts[vertex], pts[b] - pts[vertex])
    if angle is None:
        return Observation(False, None, "DEGENERATE")
    return Observation(True, angle, "OK")
