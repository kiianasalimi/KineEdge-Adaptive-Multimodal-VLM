"""Teach & Repeat reference: build from a demonstration, validate, persist as local JSON.

Schema v2 (Phase 2) records the exercise spec it was built for (exercise_id, spec_version, direction,
feature_version). Schema v1 files (hackathon) are arm-raise references and load unchanged in meaning; they are
upgraded in memory only, never rewritten. A reference for a spec this version does not know, or for a different
version of a spec, is refused with a "teach again" message rather than reinterpreted.
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, exercises
from .exercises import ExerciseSpec
from .movement import RepDetector, signer

ROOT = config.ROOT
REF_DIR = config.settings.ref_dir  # kept for callers; functions read config.settings at call time
ID_RE = re.compile(r"^ref_[0-9a-f]{12}$")
SCHEMA_VERSION = 2
V1_EXERCISE, V1_FEATURE = "single_arm_raise_front", "arm_torso_2d_v1"
MIN_AMPLITUDE_DEG = 20.0  # arm-raise default; each spec carries its own detection.min_amplitude_deg
MIN_COVERAGE = 0.8
# Steady start: at least REST_WINDOW_MS of samples whose standard deviation stays within REST_STD_DEG.
# A standard deviation (not max-min range) tolerates ordinary pose jitter; synthetic checks in
# tests/test_reference_robustness.py: 98% of demos accepted at 3 deg noise, continuous motion still rejected.
REST_WINDOW_MS, REST_STD_DEG = 400, 4.0
TEACH_AGAIN = "This reference was made for an exercise definition this version does not support. Please teach it again."


class ReferenceError_(ValueError):
    pass


def _dir(directory: Path | None) -> Path:
    return config.settings.ref_dir if directory is None else directory


def _rest_window(valid):
    """First steady window that ends before the movement's furthest point, as (start index, median), or None.

    `valid` is in signed space (larger = further into the movement). Only the part before the furthest point is
    searched, so the rest after the movement can never be taken as the start.
    """
    peak_i = max(range(len(valid)), key=lambda i: valid[i][1])
    for i in range(peak_i):
        angles = []
        for t, a in valid[i:peak_i]:
            angles.append(a)
            if float(np.std(angles)) > REST_STD_DEG:
                break
            if t - valid[i][0] >= REST_WINDOW_MS and len(angles) >= 3:
                return i, float(np.median(angles))
    return None


MAX_TEACH_REPS = 3
N_COMBINED = 32  # points of the combined (multi-repetition) reference trajectory


def _combine(reps, s, rest_v):
    """Several demonstrated repetitions -> one reference trajectory (v1, 1-3 repetitions).

    Each repetition is time-normalised to N_COMBINED points; the reference curve is the point-wise median, laid
    over the median duration; the reference extent is the median of the repetitions' extents. With two
    repetitions the median is their mean; with three, one unusual repetition cannot move the reference much.
    No alignment beyond time normalisation (DTW is post-v1).
    """
    curves, peaks, durations = [], [], []
    for rep in reps:
        times = [t for t, _ in rep["samples"]]
        angles = [a for _, a in rep["samples"]]
        grid = np.linspace(times[0], times[-1], N_COMBINED)
        curves.append(np.interp(grid, times, angles))
        peaks.append(max(s(a) for a in angles))
        durations.append(rep["end_ms"] - rep["samples"][0][0])
    curve = np.median(np.stack(curves), axis=0)
    duration = int(np.median(durations))
    times = [int(round(x)) for x in np.linspace(0, duration, N_COMBINED)]
    peak_v = float(np.median(peaks))
    spread = max(peaks) - min(peaks)
    return {
        "sample_times_ms": times, "angle_deg": [round(float(a), 2) for a in curve],
        "peak_deg": round(s(peak_v), 2), "duration_ms": duration,
        "rep_peaks_deg": [round(s(p), 2) for p in peaks], "rep_durations_ms": [int(d) for d in durations],
        # How much the demonstrated repetitions differed, relative to the movement's size (0 = identical).
        "rep_consistency": round(1.0 - min(1.0, spread / max(1e-6, peak_v - rest_v)), 3),
    }


def build_reference(samples, side: str, source_type: str = "personal_reference", label: str | None = None,
                    spec: ExerciseSpec | None = None, max_reps: int = 1) -> dict:
    """samples: [(t_ms, angle_or_None)] from actual pose calls only.

    max_reps=1 (hackathon behaviour, used by the legacy teach): the first complete repetition is the reference.
    max_reps 2-3 (v1 teach): every complete repetition up to max_reps is used and combined with `_combine`; with
    exactly one repetition found the result is identical to max_reps=1.
    """
    if not 1 <= max_reps <= MAX_TEACH_REPS:
        raise ValueError(f"max_reps must be between 1 and {MAX_TEACH_REPS}")
    spec = spec or exercises.default()
    fb, min_amp = spec.feedback, spec.detection.min_amplitude_deg
    s = signer(spec.direction)
    if source_type not in ("team_demo", "personal_reference"):
        raise ReferenceError_("unknown source type")
    if len(samples) < 8:
        raise ReferenceError_(f"Too few pose samples. Hold still, {fb.do_once}, return, then finish.")
    valid = [(int(t), float(a)) for t, a in samples if a is not None and math.isfinite(a)]
    coverage = len(valid) / len(samples)
    if coverage < MIN_COVERAGE:
        raise ReferenceError_(f"Tracking was usable in only {coverage:.0%} of samples. Keep {fb.parts} visible.")
    angles = [a for _, a in valid]
    if max(angles) - min(angles) < min_amp:
        raise ReferenceError_("Movement too small to detect reliably in this view.")
    signed = [(t, s(a)) for t, a in valid]
    rest = _rest_window(signed)
    if rest is None:
        raise ReferenceError_(f"No steady starting position found. Hold still briefly before {fb.doing}.")
    start, rest_v = rest
    valid, signed = valid[start:], signed[start:]
    peak_v = max(v for _, v in signed)
    if peak_v - rest_v < min_amp:
        raise ReferenceError_("Movement too small to detect reliably in this view.")
    detector = RepDetector(s(rest_v), s(peak_v), spec.direction, spec.detection)
    reps = []
    for t, a in valid:
        event = detector.update(t, a)
        if event and event["type"] == "rep":
            reps.append(event)
            if len(reps) == max_reps:
                break
        elif event:
            if not reps:
                raise ReferenceError_("Tracking was interrupted during the movement. Please retry.")
            break  # keep the complete repetitions shown before the interruption
    reps = [r for r in reps if len(r["samples"]) >= 6]
    if not reps:
        raise ReferenceError_(f"No complete {fb.movement} captured. Return to the start before finishing.")
    rep = reps[0]
    t0 = rep["samples"][0][0]
    out = {
        "schema_version": SCHEMA_VERSION, "reference_id": "ref_" + secrets.token_hex(6),
        "exercise_id": spec.id, "spec_version": spec.version, "direction": spec.direction,
        "side": side, "camera_view": spec.views[0], "feature_version": spec.feature_version,
        "sample_times_ms": [t - t0 for t, _ in rep["samples"]],
        "angle_deg": [round(a, 2) for _, a in rep["samples"]],
        "peak_deg": round(s(max(s(a) for _, a in rep["samples"])), 2), "rest_deg": round(s(rest_v), 2),
        "duration_ms": rep["end_ms"] - t0, "source_type": source_type, "consent": True,
        "label": str(label if label is not None else spec.default_label)[:60], "label_origin": "manual",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if max_reps > 1:
        out["reps_demonstrated"] = len(reps)
        if len(reps) > 1:
            out.update(_combine(reps, s, rest_v))
    return out


def _path(reference_id: str, directory: Path) -> Path:
    if not ID_RE.match(reference_id or ""):
        raise ReferenceError_("invalid reference id")
    return directory / f"{reference_id}.json"


def _upgrade(ref: dict) -> dict:
    """Schema v1 (hackathon) -> v2 in memory. v1 only ever stored the arm raise, increasing direction."""
    if ref.get("schema_version") == 1:
        if ref.get("exercise_id") != V1_EXERCISE or ref.get("feature_version") != V1_FEATURE:
            raise ReferenceError_("reference file failed validation")
        return {**ref, "schema_version": SCHEMA_VERSION, "spec_version": 1, "direction": "increase",
                "upgraded_from_schema": 1}
    return ref


def spec_for(ref: dict) -> ExerciseSpec:
    """The exercise spec a (validated) reference was built for."""
    return exercises.get(ref["exercise_id"])


def validate(ref: dict) -> dict:
    """Returns the reference (v1 upgraded to v2 in memory) or raises ReferenceError_."""
    ref = _upgrade(ref)
    if ref.get("schema_version") != SCHEMA_VERSION:
        raise ReferenceError_("reference file failed validation")
    spec = exercises.REGISTRY.get(ref.get("exercise_id"))
    if (spec is None or ref.get("spec_version") != spec.version or ref.get("direction") != spec.direction
            or ref.get("feature_version") != spec.feature_version):
        raise ReferenceError_(TEACH_AGAIN)
    t, a = ref.get("sample_times_ms"), ref.get("angle_deg")
    try:
        ok = (ref.get("side") in spec.sides and ref.get("consent") is True
              and t and a and len(t) == len(a) and len(t) >= 6
              and all(math.isfinite(x) for x in list(t) + list(a)) and all(y > x for x, y in zip(t, t[1:]))
              and signer(spec.direction)(ref["peak_deg"] - ref["rest_deg"]) >= spec.detection.min_amplitude_deg)
    except (TypeError, KeyError):
        ok = False
    if not ok:
        raise ReferenceError_("reference file failed validation")
    return ref


def save(ref: dict, directory: Path | None = None) -> None:
    validate(ref)
    directory = _dir(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = _path(ref["reference_id"], directory)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ref, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def load(reference_id: str, directory: Path | None = None) -> dict:
    path = _path(reference_id, _dir(directory))
    if not path.is_file():
        raise FileNotFoundError(reference_id)
    return validate(json.loads(path.read_text(encoding="utf-8")))


def list_refs(directory: Path | None = None) -> list[dict]:
    directory = _dir(directory)
    out = []
    for path in sorted(directory.glob("ref_*.json")) if directory.is_dir() else []:
        try:
            r = load(path.stem, directory)
        except (ValueError, KeyError, OSError):
            continue
        item = {k: r[k] for k in ("reference_id", "exercise_id", "side", "label", "source_type", "peak_deg",
                                  "rest_deg", "duration_ms", "created_at")}
        spec = exercises.REGISTRY[r["exercise_id"]]
        item.update(exercise_name=spec.name, exercise_status=spec.status,
                    reps_demonstrated=r.get("reps_demonstrated", 1),
                    configured_by=(r.get("configuration") or {}).get("source", "manual"))
        out.append(item)
    return out


def delete(reference_id: str, directory: Path | None = None) -> None:
    path = _path(reference_id, _dir(directory))
    if not path.is_file():
        raise FileNotFoundError(reference_id)
    path.unlink()
