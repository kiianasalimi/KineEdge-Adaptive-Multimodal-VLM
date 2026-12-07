"""Exercise definitions: developer-authored, schema-validated data files in kineedge/specs/ (decision D-13).

A spec says which 2D signal to compute from which landmarks, which direction counts as a repetition, and the
engineering parameters of the repetition detector. Those numbers are detection parameters, not clinical
thresholds. Everything personal (rest, peak, duration, trajectory) comes from the user's own reference.

The VLM *selects* a spec, side and view at teach time (v1, `understanding.py`); it never writes or edits a spec.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SPEC_DIR = Path(__file__).resolve().parent / "specs"
DEFAULT_ID = "single_arm_raise_front"

# MediaPipe Pose landmark indices as (left, right), the person's own side as MediaPipe labels it.
LANDMARKS: dict[str, tuple[int, int]] = {
    "shoulder": (11, 12), "elbow": (13, 14), "wrist": (15, 16),
    "hip": (23, 24), "knee": (25, 26), "ankle": (27, 28),
}
Joint = Literal["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]
Side = Literal["left", "right"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Signal(_Strict):
    """Angle at points[1] between the image-plane vectors to points[0] and points[2]. Not a clinical joint angle."""
    type: Literal["angle"]
    points: tuple[Joint, Joint, Joint]

    @model_validator(mode="after")
    def _distinct(self):
        if len(set(self.points)) != 3:
            raise ValueError("signal points must be three different joints")
        return self


class Detection(_Strict):
    """Repetition-detector and teach-capture parameters (defaults = the values the hackathon engine used)."""
    min_amplitude_deg: float = Field(20.0, gt=0, le=180)
    auto_capture_min_deg: float = Field(30.0, gt=0, le=180)
    start_frac: float = Field(0.20, gt=0, lt=1)
    high_frac: float = Field(0.50, gt=0, lt=1)
    finish_frac: float = Field(0.15, gt=0, lt=1)
    max_gap_ms: int = Field(600, ge=100, le=5000)
    min_rep_ms: int = Field(300, ge=0, le=60000)
    max_rep_ms: int = Field(15000, ge=500, le=120000)

    @model_validator(mode="after")
    def _ordered(self):
        if not self.finish_frac < self.start_frac < self.high_frac:
            raise ValueError("need finish_frac < start_frac < high_frac (hysteresis)")
        if self.min_rep_ms >= self.max_rep_ms:
            raise ValueError("min_rep_ms must be below max_rep_ms")
        if self.auto_capture_min_deg < self.min_amplitude_deg:
            raise ValueError("auto_capture_min_deg must not be below min_amplitude_deg")
        return self


class Feedback(_Strict):
    """Plain-language wording. 'extent' names the measured extreme (peak of a raise, depth of a squat)."""
    parts: str                  # "shoulder, elbow and hip"
    extent: str                 # "peak"
    less: str                   # "below"
    more: str                   # "above"
    close: str = "close to"
    short_rep: str              # shown while returning from a repetition clearly short of the reference
    do_once: str                # "raise once"
    doing: str                  # "raising"
    movement: str               # "raise-and-return"


class ExerciseSpec(_Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{2,40}$")
    version: int = Field(ge=1)
    # "supported": behaviour-checked against the benchmark clips. Neither status means clinically validated.
    status: Literal["supported", "experimental"]
    name: str = Field(min_length=1, max_length=60)
    default_label: str = Field(min_length=1, max_length=60)
    feature_version: str = Field(pattern=r"^[a-z0-9_]+_v[0-9]+$")
    views: tuple[Literal["front", "side"], ...] = Field(min_length=1)
    sides: tuple[Side, ...] = Field(min_length=1)
    direction: Literal["increase", "decrease"]
    signal: Signal
    required: tuple[Joint, ...] = Field(min_length=3)  # gating order: the first failing joint names the reason
    detection: Detection = Detection()
    feedback: Feedback
    # Plain description shown to the VLM so it can select this spec (D-13). Words only; no numbers are used.
    description: str = Field("", max_length=300)
    note: str = ""

    @model_validator(mode="after")
    def _required_covers_signal(self):
        if len(set(self.required)) != len(self.required):
            raise ValueError("required joints must be unique")
        if not set(self.signal.points) <= set(self.required):
            raise ValueError("every signal point must be a required joint")
        return self

    @property
    def sign(self) -> int:
        """+1 if a repetition moves the signal up (arm raise), -1 if down (knee angle closing in a squat)."""
        return 1 if self.direction == "increase" else -1

    def indices(self, side: str) -> dict[str, int]:
        if side not in self.sides:
            raise ValueError(f"side must be one of {', '.join(self.sides)}")
        k = 0 if side == "left" else 1
        return {name: LANDMARKS[name][k] for name in self.required}


def load_dir(directory: Path = SPEC_DIR) -> dict[str, ExerciseSpec]:
    specs = {}
    for path in sorted(directory.glob("*.json")):
        spec = ExerciseSpec.model_validate(json.loads(path.read_text(encoding="utf-8")))
        if spec.id != path.stem:
            raise ValueError(f"{path.name}: id {spec.id!r} must match the file name")
        specs[spec.id] = spec
    return specs


REGISTRY: dict[str, ExerciseSpec] = load_dir()


def get(spec_id: str) -> ExerciseSpec:
    try:
        return REGISTRY[spec_id]
    except KeyError:
        raise ValueError(f"unknown exercise {spec_id!r}") from None


def default() -> ExerciseSpec:
    return REGISTRY[DEFAULT_ID]


def available(include_experimental: bool = False) -> list[ExerciseSpec]:
    return [s for s in REGISTRY.values() if include_experimental or s.status != "experimental"]
