"""Settings from environment variables, read in one place, plus event logging.

Logs carry events only (session created/closed, reference saved/refused, VLM status). Never images, landmarks
or angle streams.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = int(raw)
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


@dataclass(frozen=True)
class Settings:
    vlm_enabled: bool
    vlm_url: str
    vlm_model: str
    pose_model: Path
    ref_dir: Path
    max_sessions: int
    idle_ttl_s: int
    # Teach recording limits (D-14): landmark trajectory plus a few small keyframes, never a video.
    teach_max_ms: int
    teach_max_frames: int
    teach_max_keyframes: int
    keyframe_max_px: int
    experimental: bool  # offer experimental specs (the v1 squat, D-23); KINEEDGE_EXPERIMENTAL=off hides them
    log_level: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            vlm_enabled=os.environ.get("KINEEDGE_VLM", "on") != "off",
            vlm_url=os.environ.get("KINEEDGE_VLM_URL", "http://127.0.0.1:1234/v1"),
            vlm_model=os.environ.get("KINEEDGE_VLM_MODEL", "qwen3.5-4b"),
            pose_model=Path(os.environ.get("KINEEDGE_POSE_MODEL", ROOT / "local_data" / "models" / "pose_landmarker_lite.task")),
            ref_dir=Path(os.environ.get("KINEEDGE_REF_DIR", ROOT / "local_data" / "references")),
            max_sessions=_int("KINEEDGE_MAX_SESSIONS", 4, 1, 16),
            idle_ttl_s=_int("KINEEDGE_SESSION_IDLE_S", 120, 5, 3600),
            teach_max_ms=_int("KINEEDGE_TEACH_MAX_S", 60, 5, 300) * 1000,
            teach_max_frames=2000,
            teach_max_keyframes=8,
            keyframe_max_px=384,
            experimental=os.environ.get("KINEEDGE_EXPERIMENTAL", "on") != "off",
            log_level=os.environ.get("KINEEDGE_LOG", "WARNING").upper(),
        )


settings = Settings.from_env()

log = logging.getLogger("kineedge")
if not log.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_handler)
    log.propagate = False
log.setLevel(getattr(logging, settings.log_level, logging.WARNING))


def event(name: str, level: int = logging.INFO, **fields) -> None:
    """One JSON line per event. Callers pass identifiers and statuses only, never personal data."""
    if log.isEnabledFor(level):
        log.log(level, json.dumps({"ts": round(time.time(), 3), "event": name, **fields}, default=str))
