"""v1 teach: record a demonstration of 1-3 repetitions *before* the exercise is known.

The person does not choose an exercise or side first. Every scheduled frame goes to MediaPipe; the landmarks
and a few small keyframes are kept in memory (`TeachRecording`, D-14). The same landmarks are read as the
signal of every candidate configuration (exercise x side). That is angle arithmetic, not extra inference. The
exercise is decided afterwards by `understanding.py` (Qwen + pose evidence) and confirmed by the person.

Automatic end (never truncates the intended movement): the recording stops by itself only when
  1. some candidate already shows at least the number of repetitions the person said they would show, and
  2. after the last of them the whole body has been still for STILL_MS (every candidate signal that is
     visible is steady), so the final repetition is complete and the person has come back to rest.
Otherwise the recording continues until the person presses Done or the duration limit is reached.
"""
from __future__ import annotations

import time

import numpy as np

from . import config, exercises
from . import reference as refs
from .pipeline import BODY_PARTS, TeachRecording
from .scheduler import SchedulerConfig
from .signals import observe, seen

STILL_MS = 1500          # stillness after the last repetition before the automatic end
STILL_STD_DEG = 4.0      # same steadiness test as the reference rest window (reference.REST_STD_DEG)
MIN_TAIL_SAMPLES = 5
TEXT = {
    "WAITING": "Stand so your whole body is in view.",
    "NO_PERSON": "No person in view. Step into the picture.",
    "READY": "Ready. Show the movement {n} {times}, then hold still.",
    "MOVING": "Recording. Repetitions seen: {k} of {n}.",
    "DONE": "Recording complete.",
    "LIMIT": "Recording limit reached.",
}


def candidates(include_experimental: bool | None = None) -> list[tuple[exercises.ExerciseSpec, str]]:
    inc = config.settings.experimental if include_experimental is None else include_experimental
    return [(spec, side) for spec in exercises.available(include_experimental=inc) for side in spec.sides]


def landmark_rows(arr: np.ndarray):
    """A stored (33, 3) float32 row back to the list form the observers take; None if no person."""
    if not np.isfinite(arr).any():
        return None
    return [tuple(float(v) for v in row) for row in arr]


class Demonstration:
    """Duck-types the parts of `Pipeline` the session API uses (mode, side, spec, process, summary, release)."""

    mode = "teach"
    side = None
    spec = None

    def __init__(self, backend, target_reps: int = 1, cfg: SchedulerConfig = SchedulerConfig(),
                 settings: config.Settings | None = None, include_experimental: bool | None = None):
        if not 1 <= int(target_reps) <= refs.MAX_TEACH_REPS:
            raise ValueError(f"reps must be between 1 and {refs.MAX_TEACH_REPS}")
        settings = settings or config.settings
        self.backend, self.cfg, self.target_reps = backend, cfg, int(target_reps)
        self.candidates = candidates(include_experimental)
        self.recording = TeachRecording(settings.teach_max_ms, settings.teach_max_frames,
                                        settings.teach_max_keyframes, settings.keyframe_max_px)
        self.samples = {(sp.id, side): [] for sp, side in self.candidates}
        self.frame_size: tuple[int, int] | None = None
        self.peak_keyframe: tuple[int, bytes] | None = None  # frame furthest from the starting pose
        self._start_pose = None
        self._peak_disp = 0.0
        self.last_t = self.last_eligible_t = None
        self.landmarks: list = []
        self.latencies_ms: list[float] = []
        self.counts = {"frames_received": 0, "frames_eligible": 0, "pose_calls": 0}
        self.reps_seen = 0
        self.still_since: int | None = None
        self.captured = False      # ended automatically
        self.finished = False      # no further frames (auto end, Done, or limit)
        self.end_reason: str | None = None

    # --- per frame -------------------------------------------------------------------------------------------
    def process(self, frame, t_ms: int) -> dict:
        t = int(t_ms)
        if self.finished:
            raise ValueError("the demonstration has already ended")
        if t < 0 or (self.last_t is not None and t <= self.last_t):
            raise ValueError("stale or out-of-order timestamp")
        self.last_t = t
        self.counts["frames_received"] += 1
        eligible = (self.last_eligible_t is None
                    or t - self.last_eligible_t >= 1000.0 / self.cfg.candidate_hz - self.cfg.tolerance_ms)
        ran = False
        if eligible:  # teach always runs pose on every eligible frame (fixed rate), as in the hackathon engine
            self.last_eligible_t = t
            self.counts["frames_eligible"] += 1
            started = time.perf_counter()
            landmarks = self.backend.infer(frame, t)
            self.latencies_ms.append((time.perf_counter() - started) * 1000)
            self.counts["pose_calls"] += 1
            ran = True
            h, w = frame.shape[:2]
            self.frame_size = (w, h)
            self.landmarks = landmarks or []
            self.recording.add(t, landmarks, frame)
            for spec, side in self.candidates:
                obs = observe(landmarks, spec, side, w, h)
                self.samples[(spec.id, side)].append((t, obs.angle if obs.valid else None))
            self._track_peak_keyframe(t, landmarks, frame)
            self._check_end(t)
        if self.recording.limit_reached and not self.finished:
            self.finished, self.end_reason = True, "limit"
        return self._result(t, ran)

    def _track_peak_keyframe(self, t, landmarks, frame):
        if not landmarks:
            return
        pts = np.asarray([p[:2] for p in landmarks], np.float32)
        vis = np.asarray([p[2] for p in landmarks], np.float32) >= 0.5
        if self._start_pose is None:
            self._start_pose = (pts, vis)
            return
        both = vis & self._start_pose[1]
        if both.sum() < 6:
            return
        disp = float(np.mean(np.linalg.norm(pts[both] - self._start_pose[0][both], axis=1)))
        if disp > self._peak_disp:
            self._peak_disp = disp
            self.peak_keyframe = (t, self.recording._encode(frame))

    def _tail_still(self, t) -> bool:
        """Every candidate signal that is visible over the last STILL_MS is steady."""
        steady_any = False
        for series in self.samples.values():
            tail = [a for ts, a in series if ts >= t - STILL_MS]
            valid = [a for a in tail if a is not None]
            if len(valid) < max(MIN_TAIL_SAMPLES, len(tail) // 2):
                continue  # this candidate's joints are mostly not visible: it says nothing about stillness
            if float(np.std(valid)) > STILL_STD_DEG:
                return False
            steady_any = True
        return steady_any

    def count_reps(self) -> int:
        best = 0
        for (spec_id, side), series in self.samples.items():
            try:
                ref = refs.build_reference(series, side, spec=exercises.get(spec_id), max_reps=refs.MAX_TEACH_REPS)
            except ValueError:
                continue
            best = max(best, ref.get("reps_demonstrated", 1))
        return best

    def _check_end(self, t):
        first = self.recording.times[0] if self.recording.times else t
        if t - first < STILL_MS or not self._tail_still(t):
            self.still_since = None
            return
        self.still_since = self.still_since or t
        # Only when the body has come to rest is it worth counting repetitions (the expensive part).
        self.reps_seen = self.count_reps()
        if self.reps_seen >= self.target_reps:
            self.captured = self.finished = True
            self.end_reason = "auto"

    def stop(self, reason: str = "done") -> None:
        if not self.finished:
            self.finished, self.end_reason = True, reason
            self.reps_seen = self.count_reps()

    # --- outputs ---------------------------------------------------------------------------------------------
    def _result(self, t: int, ran: bool) -> dict:
        person = bool(self.landmarks)
        if self.end_reason == "limit":
            code = "LIMIT"
        elif self.captured:
            code = "DONE"
        elif self.frame_size is None:
            code = "WAITING"
        elif not person:
            code = "NO_PERSON"
        elif self.still_since is not None and self.reps_seen == 0:
            code = "READY"
        else:
            code = "MOVING"
        n = self.target_reps
        text = TEXT[code].format(n=n, k=self.reps_seen, times="time" if n == 1 else "times")
        return {
            "t_ms": t, "pose_ran": ran, "tracking": "usable" if person else ("waiting" if self.frame_size is None else "unassessable"),
            "phase": "teach", "exercise_id": None, "rep_count": 0,
            "reps_seen": self.reps_seen, "target_reps": n, "captured": self.captured, "finished": self.finished,
            "end_reason": self.end_reason,
            "landmarks": [[round(v, 4) for v in p] for p in self.landmarks],
            "body": {k: all(seen(self.landmarks, i) for i in v) for k, v in BODY_PARTS.items()},
            "feedback": {"code": f"TEACH_{code}", "text": text},
            "recording": self.recording.status(),
            "metrics": dict(self.counts),
        }

    def strip_frames(self) -> list[tuple[int, bytes]]:
        """Up to three JPEG keyframes for the VLM: start, furthest from the start pose, end."""
        keys = list(self.recording.keyframes)
        if not keys:
            return []
        picks = [keys[0]]
        if self.peak_keyframe and self.peak_keyframe[1]:
            picks.append(self.peak_keyframe)
        if len(keys) > 1:
            picks.append(keys[-1])
        return picks

    def memory_bytes(self) -> int:
        extra = len(self.peak_keyframe[1]) if self.peak_keyframe else 0
        return self.recording.nbytes() + extra + 32 * sum(len(v) for v in self.samples.values())

    def release(self) -> None:
        self.recording.release()
        self.samples = {k: [] for k in self.samples}
        self.peak_keyframe, self.landmarks = None, []

    def summary(self) -> dict:
        lat = sorted(self.latencies_ms)
        return {"mode": "teach", "target_reps": self.target_reps, "reps_seen": self.reps_seen,
                "end_reason": self.end_reason, "metrics": dict(self.counts),
                "pose_latency_ms": {"median": round(lat[len(lat) // 2], 2) if lat else None, "n": len(lat)},
                "teach_recording": self.recording.status()}
