"""Pipeline characterization on synthetic landmark sequences: feedback wording and adaptive scheduling.

Synthetic landmarks and frames test the logic only; they say nothing about real-world accuracy or savings.
"""
import numpy as np

from kineedge import reference as refs
from kineedge.pipeline import Pipeline
from test_core import Backend, landmarks, trace

STEP = 66


def make_ref():
    return refs.build_reference(trace(), "left")


def run(pipe, angles, frame_for=None):
    still = np.full((100, 200, 3), 120, np.uint8)
    out = []
    for t in sorted(angles):
        frame = frame_for(t) if frame_for else still
        out.append(pipe.process(frame, t))
    return out


def test_no_deficit_message_while_still_rising():
    ref = make_ref()
    angles = dict(trace(reps=1, peak=ref["peak_deg"]))
    pipe = Pipeline(Backend(lambda t: landmarks(angles[t])), "practice", "left", "fixed", ref)
    for r in run(pipe, angles):
        if r["detector"] == "raising":
            assert "below" not in r["feedback"]["text"], r["feedback"]["text"]
    assert pipe.reps and pipe.reps[0]["assessable"]


def test_short_repetition_is_reported_after_its_peak():
    ref = make_ref()
    short_peak = ref["rest_deg"] + 0.7 * (ref["peak_deg"] - ref["rest_deg"])  # counts as a rep, clearly lower
    angles = dict(trace(reps=1, peak=short_peak))
    pipe = Pipeline(Backend(lambda t: landmarks(angles[t])), "practice", "left", "fixed", ref)
    results = run(pipe, angles)
    returning = [r["feedback"]["text"] for r in results if r["detector"] == "returning"]
    assert returning and all(text == "This repetition peaked below your saved reference." for text in returning)
    assert len(pipe.reps) == 1 and pipe.reps[0]["peak_delta_deg"] < -10
    assert "below reference" in results[-1]["feedback"]["text"]


def test_adaptive_rests_between_reps_without_losing_any():
    """Long rests between reps with a still camera image; the image changes only while moving."""
    ref = make_ref()
    angles = dict(trace(reps=3, peak=ref["peak_deg"], lead=2000))
    moving = {t for t, a in angles.items() if a > ref["rest_deg"] + 1}
    rng = np.random.default_rng(0)
    still = np.full((100, 200, 3), 120, np.uint8)

    def frame_for(t):
        return rng.integers(0, 255, (100, 200, 3), dtype=np.uint8) if t in moving else still

    pipes = {}
    for mode in ("fixed", "adaptive"):
        pipes[mode] = Pipeline(Backend(lambda t: landmarks(angles[t])), "practice", "left", mode, ref)
        run(pipes[mode], angles, frame_for)
    fixed, adaptive = pipes["fixed"], pipes["adaptive"]
    assert len(fixed.reps) == len(adaptive.reps) == 3
    assert adaptive.counts["pose_calls"] < 0.75 * fixed.counts["pose_calls"]
    assert adaptive.scheduler.transitions >= 4  # rest -> active -> rest around each rep
