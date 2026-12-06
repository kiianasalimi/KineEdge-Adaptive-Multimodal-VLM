"""Single processing path shared by the HTTP API and the benchmark runner."""
from __future__ import annotations

import time

from . import reference as refs
from .features import MARGIN, MIN_VISIBILITY, SIDES, observe
from .movement import RepDetector, compare
from .scheduler import MotionMeter, Scheduler, SchedulerConfig

STALE_MS = 400
AUTO_CAPTURE_MIN_DEG = 30.0  # engineering floor for hands-free capture only
BODY_PARTS = {"head": (0,), "shoulders": (11, 12), "hips": (23, 24), "knees": (25, 26), "ankles": (27, 28)}


def seen(landmarks, idx) -> bool:
    if not landmarks or idx >= len(landmarks):
        return False
    x, y, vis = landmarks[idx][:3]
    return vis >= MIN_VISIBILITY and -MARGIN <= x <= 1 + MARGIN and -MARGIN <= y <= 1 + MARGIN

FEEDBACK = {
    "OK": "Tracking available.",
    "WAITING": "No movement measurement available.",
    "NO_PERSON": "Cannot assess: no person detected.",
    "MISSING_JOINT": "Cannot assess: keep the selected shoulder, elbow and hip visible.",
    "NONFINITE": "Cannot assess: unreliable pose output.",
    "OUT_OF_FRAME": "Cannot assess: keep the selected shoulder, elbow and hip in frame.",
    "LOW_VISIBILITY": "Cannot assess: keep the selected shoulder, elbow and hip visible.",
    "DEGENERATE": "Cannot assess: unreliable pose geometry.",
    "STALE": "Cannot assess: last observation is too old.",
}


class Pipeline:
    def __init__(self, backend, mode: str, side: str, scheduler: str = "adaptive",
                 reference: dict | None = None, cfg: SchedulerConfig = SchedulerConfig()):
        if mode not in ("preview", "teach", "practice"):
            raise ValueError("mode must be preview, teach or practice")
        if side not in SIDES:
            raise ValueError("side must be left or right")
        if mode == "practice" and (reference is None or reference["side"] != side):
            raise ValueError("practice needs a saved reference for the same side")
        self.backend, self.mode, self.side, self.reference, self.cfg = backend, mode, side, reference, cfg
        self.scheduler = Scheduler(scheduler, cfg)
        self.motion = MotionMeter(cfg.pixel_delta)
        self.detector = RepDetector(reference["rest_deg"], reference["peak_deg"]) if mode == "practice" else None
        self.samples: list[tuple[int, float | None]] = []
        self.reps: list[dict] = []
        self.interrupted: list[dict] = []
        self.latencies_ms: list[float] = []
        self.counts = {"frames_received": 0, "frames_eligible": 0, "pose_calls": 0, "valid_pose_samples": 0,
                       "invalid_pose_samples": 0, "skipped_frames": 0, "usable_frames": 0}
        self.last_t = self.last_eligible_t = self.last_pose_t = None
        self.last_obs = None
        self.landmarks: list = []
        self.unusable_since = None
        self.last_result: dict | None = None
        self.captured = False

    def process(self, frame, t_ms: int) -> dict:
        t = int(t_ms)
        if t < 0 or (self.last_t is not None and t <= self.last_t):
            raise ValueError("stale or out-of-order timestamp")
        self.last_t = t
        c = self.counts
        c["frames_received"] += 1
        eligible = self.last_eligible_t is None or t - self.last_eligible_t >= 1000.0 / self.cfg.candidate_hz - self.cfg.tolerance_ms
        ran, event = False, None
        if eligible:
            self.last_eligible_t = t
            c["frames_eligible"] += 1
            motion = self.motion.update(frame)
            ok = self.last_obs is None or self.last_obs.valid
            active = bool(self.detector and self.detector.active)
            if self.scheduler.decide(t, motion, ok, active):
                ran = True
                started = time.perf_counter()
                landmarks = self.backend.infer(frame, t)
                self.latencies_ms.append((time.perf_counter() - started) * 1000)
                c["pose_calls"] += 1
                h, w = frame.shape[:2]
                obs = observe(landmarks, self.side, w, h)
                self.last_obs, self.last_pose_t = obs, t
                self.landmarks = landmarks or []
                c["valid_pose_samples" if obs.valid else "invalid_pose_samples"] += 1
                if self.mode == "teach":
                    if len(self.samples) < 2000 and not self.captured:
                        self.samples.append((t, obs.angle))
                        self.captured = self._complete_demonstration()
                elif self.detector:
                    event = self.detector.update(t, obs.angle) if obs.valid else self.detector.check_gap(t)
            else:
                c["skipped_frames"] += 1
                if self.detector:
                    event = self.detector.check_gap(t)
        if event:
            self._record(event)
        age = None if self.last_pose_t is None else t - self.last_pose_t
        if self.last_obs is None:
            tracking, code = "waiting", "WAITING"
        elif age > STALE_MS:
            tracking, code = "unassessable", "STALE"
        elif not self.last_obs.valid:
            tracking, code = "unassessable", self.last_obs.reason
        else:
            tracking, code = "usable", "OK"
        usable = tracking == "usable"
        if eligible and usable:
            c["usable_frames"] += 1
        if tracking == "unassessable":
            self.unusable_since = t if self.unusable_since is None else self.unusable_since
        elif usable:
            self.unusable_since = None
        text = FEEDBACK[code]
        angle = self.last_obs.angle if usable else None
        if usable and self.detector:
            if self.detector.active:
                text = "Movement captured; comparison available after return."
                # Only once the arm is coming back down is the peak of this repetition known;
                # while still rising, being below the reference peak is normal and says nothing.
                rep_peak = max(a for _, a in self.detector.samples)
                if self.detector.phase == "returning" and rep_peak < self.reference["peak_deg"] - 10:
                    text = "This repetition peaked below your saved reference."
            elif self.reps:
                text = describe(self.reps[-1])
        result = {
            "t_ms": t, "pose_ran": ran, "fresh": ran and usable, "pose_age_ms": age, "tracking": tracking,
            "phase": ("interrupted" if event and event["type"] == "interrupted" else
                      self.detector.phase if self.detector and usable else "waiting"),
            "observed_angle_deg": None if angle is None else round(angle, 1),
            "reference_peak_deg": self.reference["peak_deg"] if self.reference else None,
            "rep_count": len(self.reps), "last_rep": self.reps[-1] if self.reps else None,
            "interrupted_count": len(self.interrupted),
            "unassessable_ms": 0 if self.unusable_since is None else t - self.unusable_since,
            "landmarks": [[round(v, 4) for v in p] for p in self.landmarks] if code != "STALE" else [],
            "required": {k: code != "STALE" and seen(self.landmarks, i) for k, i in SIDES[self.side].items()},
            "body": {k: code != "STALE" and all(seen(self.landmarks, i) for i in v) for k, v in BODY_PARTS.items()},
            "thresholds": None if not self.detector else {
                "start": round(self.detector.start, 1), "high": round(self.detector.high, 1), "finish": round(self.detector.finish, 1)},
            "detector": self.detector.phase if self.detector else None,
            "reached_high": bool(self.detector and self.detector.reached),
            "captured": self.captured,
            "feedback": {"code": code if code != "OK" else "TRACKING_OK", "text": text},
            "scheduler": {"mode": self.scheduler.mode, "state": self.scheduler.state, "target_hz": self.scheduler.target_hz()},
            "metrics": dict(c),
        }
        self.last_result = result
        return result

    def _complete_demonstration(self) -> bool:
        """True once the teach samples already contain a full, clearly sized raise and return."""
        if len(self.samples) < 12:
            return False
        try:
            ref = refs.build_reference(self.samples, self.side)
        except ValueError:
            return False
        return ref["peak_deg"] - ref["rest_deg"] >= AUTO_CAPTURE_MIN_DEG

    def _record(self, event: dict):
        if event["type"] == "interrupted":
            self.interrupted.append({k: event[k] for k in ("start_ms", "end_ms", "reason")})
            return
        rep = compare(event["samples"], self.reference)
        rep.update(index=len(self.reps) + 1, start_ms=event["start_ms"], end_ms=event["end_ms"])
        self.reps.append(rep)

    def summary(self) -> dict:
        lat = sorted(self.latencies_ms)
        pick = lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 2) if lat else None
        eligible = self.counts["frames_eligible"]
        return {
            "rep_count": len(self.reps), "assessable_reps": sum(r["assessable"] for r in self.reps),
            "reps": self.reps, "interrupted": self.interrupted, "metrics": dict(self.counts),
            "usable_frame_coverage": round(self.counts["usable_frames"] / eligible, 4) if eligible else None,
            "pose_latency_ms": {"median": pick(0.5), "p95": pick(0.95), "n": len(lat)},
            "scheduler": {"mode": self.scheduler.mode, "transitions": self.scheduler.transitions},
        }


def describe(rep: dict) -> str:
    if not rep["assessable"]:
        return "Repetition observed, but too few samples to compare."
    delta = rep["peak_delta_deg"]
    where = "close to" if abs(delta) < 5 else ("below" if delta < 0 else "above")
    return (f"Rep {rep['index']}: peak {where} reference ({delta:+.0f} deg), "
            f"{rep['duration_ms'] / 1000:.1f} s vs {rep['reference_duration_ms'] / 1000:.1f} s.")
