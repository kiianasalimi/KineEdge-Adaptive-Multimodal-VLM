"""Teach & Repeat reference: build from a demonstration, validate, persist as local JSON."""
from __future__ import annotations

import json
import math
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .features import FEATURE_VERSION
from .movement import RepDetector

ROOT = Path(__file__).resolve().parent.parent
REF_DIR = Path(os.environ.get("KINEEDGE_REF_DIR", ROOT / "local_data" / "references"))
ID_RE = re.compile(r"^ref_[0-9a-f]{12}$")
SCHEMA_VERSION = 1
MIN_AMPLITUDE_DEG = 20.0  # detectability floor, not a recommended range
MIN_COVERAGE = 0.8
# Steady start: at least REST_WINDOW_MS of samples whose standard deviation stays within REST_STD_DEG.
# A standard deviation (not max-min range) tolerates ordinary pose jitter; synthetic checks in
# tests/test_reference_robustness.py: 98% of demos accepted at 3 deg noise, continuous motion still rejected.
REST_WINDOW_MS, REST_STD_DEG = 400, 4.0


class ReferenceError_(ValueError):
    pass


def _rest_window(valid):
    """First steady window that ends before the movement peak, as (start index, median angle), or None.

    Only the part before the peak is searched, so the rest after the movement can never be taken as the start.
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


def build_reference(samples, side: str, source_type: str = "personal_reference", label: str = "arm raise") -> dict:
    """samples: [(t_ms, angle_or_None)] from actual pose calls only."""
    if source_type not in ("team_demo", "personal_reference"):
        raise ReferenceError_("unknown source type")
    if len(samples) < 8:
        raise ReferenceError_("Too few pose samples. Hold still, raise once, return, then finish.")
    valid = [(int(t), float(a)) for t, a in samples if a is not None and math.isfinite(a)]
    coverage = len(valid) / len(samples)
    if coverage < MIN_COVERAGE:
        raise ReferenceError_(f"Tracking was usable in only {coverage:.0%} of samples. Keep shoulder, elbow and hip visible.")
    angles = [a for _, a in valid]
    if max(angles) - min(angles) < MIN_AMPLITUDE_DEG:
        raise ReferenceError_("Movement too small to detect reliably in this view.")
    rest = _rest_window(valid)
    if rest is None:
        raise ReferenceError_("No steady starting position found. Hold still briefly before raising.")
    start, rest_deg = rest
    valid = valid[start:]
    peak = max(a for _, a in valid)
    if peak - rest_deg < MIN_AMPLITUDE_DEG:
        raise ReferenceError_("Movement too small to detect reliably in this view.")
    detector = RepDetector(rest_deg, peak)
    rep = None
    for t, a in valid:
        event = detector.update(t, a)
        if event and event["type"] == "rep":
            rep = event
            break
        if event:
            raise ReferenceError_("Tracking was interrupted during the movement. Please retry.")
    if rep is None or len(rep["samples"]) < 6:
        raise ReferenceError_("No complete raise-and-return captured. Return to the start before finishing.")
    t0 = rep["samples"][0][0]
    return {
        "schema_version": SCHEMA_VERSION, "reference_id": "ref_" + secrets.token_hex(6),
        "exercise_id": "single_arm_raise_front", "side": side, "camera_view": "front",
        "feature_version": FEATURE_VERSION,
        "sample_times_ms": [t - t0 for t, _ in rep["samples"]],
        "angle_deg": [round(a, 2) for _, a in rep["samples"]],
        "peak_deg": round(max(a for _, a in rep["samples"]), 2), "rest_deg": round(rest_deg, 2),
        "duration_ms": rep["end_ms"] - t0, "source_type": source_type, "consent": True,
        "label": str(label)[:60], "label_origin": "manual",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _path(reference_id: str, directory: Path) -> Path:
    if not ID_RE.match(reference_id or ""):
        raise ReferenceError_("invalid reference id")
    return directory / f"{reference_id}.json"


def validate(ref: dict) -> dict:
    t, a = ref.get("sample_times_ms"), ref.get("angle_deg")
    if (ref.get("schema_version") != SCHEMA_VERSION or ref.get("feature_version") != FEATURE_VERSION
            or ref.get("side") not in ("left", "right") or not ref.get("consent")
            or not t or not a or len(t) != len(a) or len(t) < 6
            or not all(math.isfinite(x) for x in list(t) + list(a)) or any(y <= x for x, y in zip(t, t[1:]))
            or ref["peak_deg"] - ref["rest_deg"] < MIN_AMPLITUDE_DEG):
        raise ReferenceError_("reference file failed validation")
    return ref


def save(ref: dict, directory: Path = REF_DIR) -> None:
    validate(ref)
    directory.mkdir(parents=True, exist_ok=True)
    path = _path(ref["reference_id"], directory)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ref, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def load(reference_id: str, directory: Path = REF_DIR) -> dict:
    path = _path(reference_id, directory)
    if not path.is_file():
        raise FileNotFoundError(reference_id)
    return validate(json.loads(path.read_text(encoding="utf-8")))


def list_refs(directory: Path = REF_DIR) -> list[dict]:
    out = []
    for path in sorted(directory.glob("ref_*.json")) if directory.is_dir() else []:
        try:
            r = load(path.stem, directory)
        except (ValueError, KeyError, OSError):
            continue
        out.append({k: r[k] for k in ("reference_id", "side", "label", "source_type", "peak_deg", "rest_deg", "duration_ms", "created_at")})
    return out


def delete(reference_id: str, directory: Path = REF_DIR) -> None:
    path = _path(reference_id, directory)
    if not path.is_file():
        raise FileNotFoundError(reference_id)
    path.unlink()
