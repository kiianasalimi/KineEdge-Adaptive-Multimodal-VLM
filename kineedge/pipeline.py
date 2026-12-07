"""Single processing path shared by the HTTP API and the benchmark runner, configured by an exercise spec."""
from __future__ import annotations

import time

import cv2
import numpy as np

from . import config, exercises
from . import reference as refs
from .exercises import ExerciseSpec
from .movement import RepDetector, compare
from .policy import SchedulerPolicy
from .scheduler import MotionMeter, SchedulerConfig
from .signals import observe, seen

STALE_MS = 400
BODY_PARTS = {"head": (0,), "shoulders": (11, 12), "hips": (23, 24), "knees": (25, 26), "ankles": (27, 28)}
N_LANDMARKS = 33


def feedback_texts(spec: ExerciseSpec) -> dict:
    parts = spec.feedback.parts
    return {
        "OK": "Tracking available.",
        "WAITING": "No movement measurement available.",
        "NO_PERSON": "Cannot assess: no person detected.",
        "MISSING_JOINT": f"Cannot assess: keep the selected {parts} visible.",
        "NONFINITE": "Cannot assess: unreliable pose output.",
        "OUT_OF_FRAME": f"Cannot assess: keep the selected {parts} in frame.",
        "LOW_VISIBILITY": f"Cannot assess: keep the selected {parts} visible.",
        "DEGENERATE": "Cannot assess: unreliable pose geometry.",
        "STALE": "Cannot assess: last observation is too old.",
    }


FEEDBACK = feedback_texts(exercises.default())  # arm-raise texts, kept for existing callers


class TeachRecording:
    """What a teach session keeps of the demonstration, in memory only (decision D-14).

    - Landmark trajectory: (x, y, visibility) of all 33 landmarks per pose call, float32 (~400 bytes per call).
    - A few small keyframes (JPEG, longest side <= keyframe_max_px), evenly spread over the recording: when the
      limit is reached every second one is dropped and the spacing doubles.
    - Hard limits on duration, pose calls and keyframes. Nothing is written to disk; `release()` drops it all.

    Phase 3 uses it to propose and confirm the exercise after the demonstration, and to rebuild the reference
    for the confirmed spec. Raw video is never kept.
    """

    def __init__(self, max_ms: int, max_frames: int, max_keyframes: int, keyframe_max_px: int):
        self.max_ms, self.max_frames, self.max_keyframes, self.keyframe_max_px = max_ms, max_frames, max_keyframes, keyframe_max_px
        self.times: list[int] = []
        self.landmarks: list[np.ndarray] = []
        self.keyframes: list[tuple[int, bytes]] = []
        self.keyframe_spacing_ms = 1000
        self.limit_reached: str | None = None

    def add(self, t: int, landmarks, frame) -> None:
        if self.limit_reached:
            return
        if self.times and t - self.times[0] > self.max_ms:
            self.limit_reached = "duration"
            return
        if len(self.times) >= self.max_frames:
            self.limit_reached = "frames"
            return
        arr = np.full((N_LANDMARKS, 3), np.nan, np.float32)
        if landmarks:
            rows = np.asarray([p[:3] for p in landmarks[:N_LANDMARKS]], np.float32)
            arr[:len(rows)] = rows
        self.times.append(t)
        self.landmarks.append(arr)
        if not self.keyframes or t - self.keyframes[-1][0] >= self.keyframe_spacing_ms:
            self.keyframes.append((t, self._encode(frame)))
            if len(self.keyframes) > self.max_keyframes:
                self.keyframes = self.keyframes[::2]
                self.keyframe_spacing_ms *= 2

    def _encode(self, frame) -> bytes:
        h, w = frame.shape[:2]
        scale = min(1.0, self.keyframe_max_px / max(h, w))
        if scale < 1:
            frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpg.tobytes() if ok else b""

    def trajectory(self) -> tuple[np.ndarray, np.ndarray]:
        """(times shape (n,), landmarks shape (n, 33, 3)); missing landmarks are NaN."""
        if not self.times:
            return np.zeros(0, np.int64), np.zeros((0, N_LANDMARKS, 3), np.float32)
        return np.asarray(self.times, np.int64), np.stack(self.landmarks)

    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.landmarks) + sum(len(k) for _, k in self.keyframes) + 8 * len(self.times)

    def status(self) -> dict:
        return {"pose_frames": len(self.times), "keyframes": len(self.keyframes), "bytes": self.nbytes(),
                "limit_reached": self.limit_reached}

    def release(self) -> None:
        self.times, self.landmarks, self.keyframes = [], [], []


class Pipeline:
    def __init__(self, backend, mode: str, side: str, scheduler: str = "adaptive",
                 reference: dict | None = None, cfg: SchedulerConfig = SchedulerConfig(),
                 spec: ExerciseSpec | None = None, settings: config.Settings | None = None):
        if mode not in ("preview", "teach", "practice"):
            raise ValueError("mode must be preview, teach or practice")
        if reference is not None:
            ref_spec = refs.spec_for(reference)
            if spec is not None and spec.id != ref_spec.id:
                raise ValueError("reference was made for a different exercise")
            spec = ref_spec
        spec = spec or exercises.default()
        if side not in spec.sides:
            raise ValueError("side must be left or right")
        if mode == "practice" and (reference is None or reference["side"] != side):
            raise ValueError("practice needs a saved reference for the same side")
        settings = settings or config.settings
        self.backend, self.mode, self.side, self.reference, self.cfg, self.spec = backend, mode, side, reference, cfg, spec
        self.joints = spec.indices(side)
        self.feedback = feedback_texts(spec)
        self.policy = SchedulerPolicy(scheduler, cfg)
        self.scheduler = self.policy.scheduler
        self.motion = MotionMeter(cfg.pixel_delta)
        self.detector = (RepDetector(reference["rest_deg"], reference["peak_deg"], spec.direction, spec.detection)
                         if mode == "practice" else None)
        self.recording = (TeachRecording(settings.teach_max_ms, settings.teach_max_frames, settings.teach_max_keyframes,
                                         settings.keyframe_max_px) if mode == "teach" else None)
        self.max_samples = settings.teach_max_frames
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
            if self.policy.decide(t, motion, ok, active).run_pose:
                ran = True
                started = time.perf_counter()
                landmarks = self.backend.infer(frame, t)
                self.latencies_ms.append((time.perf_counter() - started) * 1000)
                c["pose_calls"] += 1
                h, w = frame.shape[:2]
                obs = observe(landmarks, self.spec, self.side, w, h)
                self.last_obs, self.last_pose_t = obs, t
                self.landmarks = landmarks or []
                c["valid_pose_samples" if obs.valid else "invalid_pose_samples"] += 1
                if self.mode == "teach":
                    self.recording.add(t, landmarks, frame)
                    if len(self.samples) < self.max_samples and not self.captured:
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
        text = self.feedback[code]
        angle = self.last_obs.angle if usable else None
        if usable and self.detector:
            if self.detector.active:
                text = "Movement captured; comparison available after return."
                # Only once the movement is coming back is this repetition's furthest point known;
                # before that, being short of the reference is normal and says nothing.
                ref_extent = self.spec.sign * self.reference["peak_deg"]
                if self.detector.phase == "returning" and self.detector.extent() < ref_extent - 10:
                    text = self.spec.feedback.short_rep
            elif self.reps:
                text = describe(self.reps[-1], self.spec)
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
            "required": {k: code != "STALE" and seen(self.landmarks, i) for k, i in self.joints.items()},
            "body": {k: code != "STALE" and all(seen(self.landmarks, i) for i in v) for k, v in BODY_PARTS.items()},
            "thresholds": None if not self.detector else {
                "start": round(self.detector.start, 1), "high": round(self.detector.high, 1), "finish": round(self.detector.finish, 1)},
            "detector": self.detector.phase if self.detector else None,
            "reached_high": bool(self.detector and self.detector.reached),
            "captured": self.captured,
            "feedback": {"code": code if code != "OK" else "TRACKING_OK", "text": text},
            "scheduler": {"mode": self.scheduler.mode, "state": self.scheduler.state, "target_hz": self.scheduler.target_hz()},
            "policy": {"state": self.policy.state, "next_due_ms": self.policy.next_due_ms()},
            "exercise_id": self.spec.id,
            "metrics": dict(c),
        }
        self.last_result = result
        return result

    def _complete_demonstration(self) -> bool:
        """True once the teach samples already contain a full, clearly sized repetition and return."""
        if len(self.samples) < 12:
            return False
        try:
            ref = refs.build_reference(self.samples, self.side, spec=self.spec)
        except ValueError:
            return False
        return self.spec.sign * (ref["peak_deg"] - ref["rest_deg"]) >= self.spec.detection.auto_capture_min_deg

    def _record(self, event: dict):
        if event["type"] == "interrupted":
            self.interrupted.append({k: event[k] for k in ("start_ms", "end_ms", "reason")})
            return
        rep = compare(event["samples"], self.reference)
        rep.update(index=len(self.reps) + 1, start_ms=event["start_ms"], end_ms=event["end_ms"])
        self.reps.append(rep)

    def memory_bytes(self) -> int:
        """Rough size of what this session keeps (teach recording, samples, reps); excludes the pose model."""
        rec = self.recording.nbytes() if self.recording else 0
        return rec + 64 * len(self.samples) + 64 * len(self.latencies_ms) + 512 * (len(self.reps) + len(self.interrupted))

    def release(self) -> None:
        """Drop the in-memory demonstration (called when the session closes)."""
        if self.recording:
            self.recording.release()
        self.samples, self.landmarks, self.last_result = [], [], None

    def summary(self) -> dict:
        lat = sorted(self.latencies_ms)
        pick = lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 2) if lat else None
        eligible = self.counts["frames_eligible"]
        out = {
            "rep_count": len(self.reps), "assessable_reps": sum(r["assessable"] for r in self.reps),
            "reps": self.reps, "interrupted": self.interrupted, "metrics": dict(self.counts),
            "usable_frame_coverage": round(self.counts["usable_frames"] / eligible, 4) if eligible else None,
            "pose_latency_ms": {"median": pick(0.5), "p95": pick(0.95), "n": len(lat)},
            "scheduler": {"mode": self.scheduler.mode, "transitions": self.scheduler.transitions},
            "exercise_id": self.spec.id,
        }
        if self.recording:
            out["teach_recording"] = self.recording.status()
        return out


def describe(rep: dict, spec: ExerciseSpec | None = None) -> str:
    fb = (spec or exercises.default()).feedback
    if not rep["assessable"]:
        return "Repetition observed, but too few samples to compare."
    delta = rep["peak_delta_deg"]
    where = fb.close if abs(delta) < 5 else (fb.less if delta < 0 else fb.more)
    return (f"Rep {rep['index']}: {fb.extent} {where} reference ({delta:+.0f} deg), "
            f"{rep['duration_ms'] / 1000:.1f} s vs {rep['reference_duration_ms'] / 1000:.1f} s.")
