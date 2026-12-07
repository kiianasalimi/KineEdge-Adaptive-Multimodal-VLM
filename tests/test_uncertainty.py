"""Abstention and interruption paths that had no direct test before Phase 2 (coverage gaps listed in 07 §6).

Synthetic inputs test the logic only; they say nothing about how often these cases happen with a real camera.
"""
import numpy as np
import pytest

from kineedge import reference as refs
from kineedge.features import observe
from kineedge.movement import MAX_GAP_MS, MAX_REP_MS, RepDetector
from kineedge.pipeline import STALE_MS, Pipeline
from kineedge.scheduler import SchedulerConfig
from test_core import Backend, landmarks, trace

IMG = np.full((100, 200, 3), 120, np.uint8)


@pytest.mark.parametrize("edit, code", [
    (lambda lm: lm[:20], "MISSING_JOINT"),                                   # hip index 23 absent
    (lambda lm: lm[:13] + [(float("nan"), 0.5, 0.9)] + lm[14:], "NONFINITE"),  # elbow x is NaN
    (lambda lm: lm[:13] + [(0.5, 0.5, float("inf"))] + lm[14:], "NONFINITE"),  # visibility is inf
    (lambda lm: lm[:13] + [lm[11]] + lm[14:], "DEGENERATE"),                 # elbow on the shoulder
    (lambda lm: lm[:23] + [lm[11]] + lm[24:], "DEGENERATE"),                 # hip on the shoulder
])
def test_observation_abstains_with_reason(edit, code):
    obs = observe(edit(list(landmarks(60))), "left", 200, 100)
    assert (obs.valid, obs.angle, obs.reason) == (False, None, code)


def test_observe_rejects_unknown_side():
    with pytest.raises(ValueError):
        observe(landmarks(60), "middle", 200, 100)


def test_detector_interrupts_a_repetition_that_takes_too_long():
    d = RepDetector(15, 120)
    slow = [(0, 15.0)] + [(t, 40.0 + 70.0 * t / MAX_REP_MS) for t in range(100, MAX_REP_MS + 400, 100)]
    events = [e for t, a in slow if (e := d.update(t, a))]
    assert events == [{"type": "interrupted", "start_ms": 0, "end_ms": MAX_REP_MS + 100, "reason": "TOO_LONG"}]
    assert d.phase == "waiting" and d.samples == []


def test_detector_gap_during_rest_requires_a_new_rest():
    d = RepDetector(15, 120)
    d.update(0, 15)
    assert d.phase == "rest"
    assert d.check_gap(MAX_GAP_MS + 1) is None and d.phase == "waiting"
    assert d.update(MAX_GAP_MS + 100, 80) is None and d.phase == "waiting"  # raised arm without a rest first


def test_detector_ignores_out_of_order_samples():
    d = RepDetector(15, 120)
    d.update(100, 15)
    assert d.update(100, 15) is None and d.update(50, 15) is None and d.last_valid_t == 100


def test_detector_requires_positive_amplitude():
    with pytest.raises(ValueError):
        RepDetector(100, 100)


def test_interrupted_repetition_is_recorded_not_counted():
    ref = refs.build_reference(trace(), "left")
    angles = dict(trace(reps=1, peak=ref["peak_deg"]))
    raising = sorted(t for t, a in angles.items() if a > ref["rest_deg"] + 30)
    lost = set(t for t in angles if raising[2] <= t <= raising[2] + 900)
    pipe = Pipeline(Backend(lambda t: None if t in lost else landmarks(angles[t])), "practice", "left", "fixed", ref)
    results = [pipe.process(IMG, t) for t in sorted(angles)]
    assert pipe.reps == [] and len(pipe.interrupted) == 1
    assert pipe.interrupted[0]["reason"] == "TRACKING_GAP"
    flagged = [r for r in results if r["phase"] == "interrupted"]
    assert len(flagged) == 1 and flagged[0]["interrupted_count"] == 1 and flagged[0]["rep_count"] == 0
    assert pipe.summary()["interrupted"] == pipe.interrupted


def test_stale_observation_is_not_reported_as_usable():
    ref = refs.build_reference(trace(), "left")
    pipe = Pipeline(Backend(lambda t: landmarks(20)), "practice", "left", "fixed", ref, SchedulerConfig(fixed_hz=1.0))
    first = pipe.process(IMG, 0)
    assert first["pose_ran"] and first["tracking"] == "usable"
    stale = pipe.process(IMG, STALE_MS + 66)
    assert not stale["pose_ran"] and stale["tracking"] == "unassessable"
    assert stale["feedback"]["code"] == "STALE" and stale["observed_angle_deg"] is None
    assert stale["landmarks"] == [] and not any(stale["required"].values()) and not any(stale["body"].values())


def test_reference_refuses_a_teach_with_a_tracking_gap_mid_movement():
    samples = trace(lead=3000)  # long rests keep tracking coverage above MIN_COVERAGE despite the gap
    moving = [t for t, a in samples if a > 40]
    # Pose lost mid-raise for longer than MAX_GAP_MS; the lost samples are reported as None (no angle).
    samples = [(t, None if moving[1] < t < moving[1] + MAX_GAP_MS + 200 else a) for t, a in samples]
    assert sum(a is None for _, a in samples) / len(samples) < 1 - refs.MIN_COVERAGE  # coverage alone is fine
    with pytest.raises(refs.ReferenceError_, match="interrupted"):
        refs.build_reference(samples, "left")


@pytest.mark.parametrize("change", [
    {"schema_version": 99}, {"feature_version": "other"}, {"side": "up"}, {"consent": False},
    {"angle_deg": [1.0]}, {"sample_times_ms": [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}, {"rest_deg": 110.0},
])
def test_reference_validation_rejects_tampered_files(change):
    ref = refs.build_reference(trace(), "left")
    if "sample_times_ms" in change:
        change = {"sample_times_ms": [0, 0] + ref["sample_times_ms"][2:]}
    with pytest.raises(refs.ReferenceError_):
        refs.validate({**ref, **change})


def test_reference_refuses_unknown_source_type():
    with pytest.raises(refs.ReferenceError_):
        refs.build_reference(trace(), "left", source_type="downloaded")
