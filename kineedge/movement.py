"""Repetition state machine and reference-relative trajectory comparison.

Direction-aware: for an "increase" exercise (arm raise) a repetition moves the signal up from rest and back;
for a "decrease" exercise (an angle that closes during the movement) it moves the signal down and back. Internally the detector
works on the signed signal v = +angle or -angle, so one state machine serves both. Samples are kept in degrees.
"""
from __future__ import annotations

import numpy as np

# Defaults; an exercise spec's `detection` block can override them (the arm-raise spec uses exactly these).
START_FRAC, HIGH_FRAC, FINISH_FRAC = 0.20, 0.50, 0.15
MAX_GAP_MS, MIN_REP_MS, MAX_REP_MS = 600, 300, 15000
N_RESAMPLE = 32


def signer(direction: str):
    if direction == "increase":
        return lambda x: x
    if direction == "decrease":
        return lambda x: -x
    raise ValueError("direction must be increase or decrease")


class RepDetector:
    def __init__(self, rest_deg: float, peak_deg: float, direction: str = "increase", params=None):
        self.direction, self._s = direction, signer(direction)
        s = self._s
        start_frac, high_frac, finish_frac = ((START_FRAC, HIGH_FRAC, FINISH_FRAC) if params is None else
                                              (params.start_frac, params.high_frac, params.finish_frac))
        self.max_gap_ms, self.min_rep_ms, self.max_rep_ms = ((MAX_GAP_MS, MIN_REP_MS, MAX_REP_MS) if params is None else
                                                             (params.max_gap_ms, params.min_rep_ms, params.max_rep_ms))
        rest_v, peak_v = s(rest_deg), s(peak_deg)
        amp = peak_v - rest_v
        if amp <= 0:
            raise ValueError("peak must exceed rest" if direction == "increase" else "peak must be below rest")
        self.amp = amp
        self._start = rest_v + start_frac * amp
        self._high = rest_v + high_frac * amp
        self._finish = rest_v + finish_frac * amp
        self.reset()

    # Thresholds in degrees, for display.
    start = property(lambda self: self._s(self._start))
    high = property(lambda self: self._s(self._high))
    finish = property(lambda self: self._s(self._finish))

    def reset(self):
        self.phase = "waiting"
        self.samples: list[tuple[int, float]] = []
        self.reached = False
        self.last_valid_t: int | None = None
        self._rest_sample = None

    @property
    def active(self) -> bool:
        return self.phase in ("raising", "returning")

    def extent(self) -> float | None:
        """Furthest signed excursion of the repetition in progress (v-space), or None."""
        return max(self._s(a) for _, a in self.samples) if self.samples else None

    def _interrupt(self, t, reason):
        event = {"type": "interrupted", "start_ms": self.samples[0][0], "end_ms": t, "reason": reason}
        self.phase, self.samples, self.reached, self._rest_sample = "waiting", [], False, None
        return event

    def check_gap(self, t: int):
        if self.active and self.last_valid_t is not None and t - self.last_valid_t > self.max_gap_ms:
            return self._interrupt(t, "TRACKING_GAP")
        if self.phase == "rest" and self.last_valid_t is not None and t - self.last_valid_t > self.max_gap_ms:
            self.phase, self._rest_sample = "waiting", None
        return None

    def update(self, t: int, angle: float):
        """Feed one valid observation. Returns a 'rep' or 'interrupted' event, or None."""
        if self.last_valid_t is not None and t <= self.last_valid_t:
            return None
        gap = self.check_gap(t)
        self.last_valid_t = t
        v = self._s(angle)
        if self.phase == "waiting":  # require rest before a new repetition
            if v < self._start:
                self.phase, self._rest_sample = "rest", (t, angle)
            return gap
        if self.phase == "rest":
            if v < self._start:
                self._rest_sample = (t, angle)
            else:
                self.samples = [self._rest_sample, (t, angle)]
                self.phase, self.reached = "raising", v >= self._high
            return gap
        self.samples.append((t, angle))
        if v >= self._high:
            self.reached = True
        peak = self.extent()
        self.phase = "returning" if self.reached and v < peak - 0.1 * self.amp else "raising"
        duration = t - self.samples[0][0]
        if duration > self.max_rep_ms:
            return self._interrupt(t, "TOO_LONG")
        if v <= self._finish:
            event = None
            if self.reached and duration >= self.min_rep_ms:
                event = {"type": "rep", "start_ms": self.samples[0][0], "end_ms": t, "samples": list(self.samples)}
            self.phase, self.samples, self.reached, self._rest_sample = "rest", [], False, (t, angle)
            return event
        return gap


def resample(times, angles, n: int = N_RESAMPLE) -> np.ndarray:
    t = np.asarray(times, float)
    return np.interp(np.linspace(t[0], t[-1], n), t, np.asarray(angles, float))


def compare(samples, reference: dict) -> dict:
    """Time-normalised mean absolute difference; extent, range and true duration reported separately.

    peak_deg is the furthest point of the repetition in the exercise's direction (highest for an "increase" exercise, lowest
    for a "decrease" one). peak_delta_deg > 0 means further than the reference, < 0 means less far.
    """
    times = [t for t, _ in samples]
    angles = [a for _, a in samples]
    if len(samples) < 5:
        return {"assessable": False, "reason": "TOO_FEW_SAMPLES", "method": "time_normalized_32pt_mae"}
    s = signer(reference.get("direction", "increase"))
    mine = resample(times, angles)
    ref = resample(reference["sample_times_ms"], reference["angle_deg"])
    peak = s(max(s(a) for a in angles))
    return {
        "assessable": True, "reason": "OK", "method": "time_normalized_32pt_mae",
        "peak_deg": round(peak, 1),
        "peak_delta_deg": round(s(peak - reference["peak_deg"]), 1),
        "range_delta_deg": round((max(angles) - min(angles)) - (max(reference["angle_deg"]) - min(reference["angle_deg"])), 1),
        "shape_error_deg": round(float(np.mean(np.abs(mine - ref))), 1),
        "duration_ms": int(times[-1] - times[0]),
        "reference_duration_ms": int(reference["duration_ms"]),
        "samples": len(samples),
    }
