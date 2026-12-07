"""Exercise-definition layer, references v1/v2, teach recording limits and the policy fields.

The squat spec is an architecture check: it must work through the same engine with no exercise-specific code.
Synthetic landmarks only; nothing here says the squat measurement is accurate or clinically meaningful.
"""
import dataclasses
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from kineedge import config, exercises
from kineedge import reference as refs
from kineedge.exercises import ExerciseSpec
from kineedge.features import SIDES
from kineedge.pipeline import Pipeline, TeachRecording, describe
from test_core import Backend, landmarks, trace

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "reference_v1.json"
SQUAT = exercises.get("squat_knee_side")
ARM = exercises.get("single_arm_raise_front")
IMG = np.full((100, 200, 3), 120, np.uint8)


def squat_landmarks(knee_deg, w=200, h=100, vis=0.9, idx=(23, 25, 27)):
    """Side view: ankle straight below the knee, hip placed so the knee angle is knee_deg."""
    pts = [(0.5, 0.5, vis)] * 33
    hip, knee, ankle = idx
    kx, ky, r = w / 2, h * 0.55, h * 0.3
    pts[knee] = (kx / w, ky / h, vis)
    pts[ankle] = (kx / w, (ky + r) / h, vis)
    a = math.radians(knee_deg)
    pts[hip] = ((kx + r * math.sin(a)) / w, (ky + r * math.cos(a)) / h, vis)
    return pts


def squat_trace(**kw):
    return trace(rest=172, peak=kw.pop("bottom", 85), **kw)


def spec_dict(**changes):
    d = json.loads((exercises.SPEC_DIR / "squat_knee_side.json").read_text())
    d.update(changes)
    return d


# --- spec files -----------------------------------------------------------------------------------------------

def test_shipped_specs_load_and_arm_matches_the_hackathon_feature():
    assert set(exercises.REGISTRY) == {"single_arm_raise_front", "squat_knee_side"}
    assert SIDES == {"left": {"shoulder": 11, "elbow": 13, "hip": 23}, "right": {"shoulder": 12, "elbow": 14, "hip": 24}}
    assert ARM.status == "supported" and SQUAT.status == "experimental"
    assert [s.id for s in exercises.available()] == ["single_arm_raise_front"]  # experimental hidden by default
    assert ARM.detection == exercises.Detection()  # arm uses exactly the engine defaults


@pytest.mark.parametrize("changes", [
    {"detection": {"start_frac": 0.1, "finish_frac": 0.15}},      # hysteresis order broken
    {"detection": {"min_rep_ms": 20000, "max_rep_ms": 15000}},
    {"detection": {"min_amplitude_deg": 40, "auto_capture_min_deg": 30}},
    {"required": ["hip", "knee"]},                                # signal point not required, too few joints
    {"required": ["hip", "knee", "ankle", "ankle"]},
    {"signal": {"type": "angle", "points": ["hip", "knee", "hip"]}},
    {"signal": {"type": "angle", "points": ["hip", "knee", "toe"]}},
    {"direction": "sideways"}, {"status": "validated"}, {"id": "Bad Id"}, {"views": []},
    {"surprise": 1},                                              # unknown fields are rejected, not ignored
])
def test_invalid_specs_are_rejected(changes):
    with pytest.raises(ValidationError):
        ExerciseSpec.model_validate(spec_dict(**changes))


def test_spec_file_name_must_match_id(tmp_path):
    (tmp_path / "other_name.json").write_text(json.dumps(spec_dict()))
    with pytest.raises(ValueError, match="file name"):
        exercises.load_dir(tmp_path)
    with pytest.raises(ValueError):
        exercises.get("nope")


def test_core_engine_has_no_exercise_specific_code():
    """Adding the squat needed a spec file only: no engine module mentions it."""
    core = ["signals.py", "movement.py", "pipeline.py", "policy.py", "sessions.py", "reference.py", "scheduler.py"]
    for name in core:
        text = (ROOT / "kineedge" / name).read_text(encoding="utf-8").lower()
        assert not re.search(r"squat|knee_", text), name


# --- squat through the unchanged engine -----------------------------------------------------------------------

def squat_reference():
    return refs.build_reference(squat_trace(), "left", spec=SQUAT)


def test_squat_reference_uses_the_decreasing_direction(tmp_path):
    ref = squat_reference()
    assert ref["exercise_id"] == "squat_knee_side" and ref["direction"] == "decrease" and ref["camera_view"] == "side"
    assert ref["rest_deg"] == pytest.approx(172, abs=0.5) and ref["peak_deg"] == pytest.approx(85, abs=1)
    assert ref["label"] == "squat"
    refs.save(ref, tmp_path)
    assert refs.load(ref["reference_id"], tmp_path)["peak_deg"] == ref["peak_deg"]


@pytest.mark.parametrize("scheduler", ["fixed", "adaptive"])
def test_squat_counts_repetitions(scheduler):
    ref = squat_reference()
    angles = dict(squat_trace(reps=3, bottom=ref["peak_deg"]))
    pipe = Pipeline(Backend(lambda t: squat_landmarks(angles[t])), "practice", "left", scheduler, ref)
    results = [pipe.process(IMG, t) for t in sorted(angles)]
    assert len(pipe.reps) == 3 and pipe.interrupted == []
    assert all(r["assessable"] and abs(r["peak_delta_deg"]) < 3 for r in pipe.reps)
    assert set(results[-1]["required"]) == {"hip", "knee", "ankle"} and results[-1]["exercise_id"] == "squat_knee_side"
    t = results[-1]["thresholds"]
    assert t["finish"] > t["start"] > t["high"]  # thresholds go down for a decreasing movement


def test_squat_shallow_and_partial_repetitions():
    ref = squat_reference()
    depth = ref["rest_deg"] - ref["peak_deg"]
    shallow = dict(squat_trace(reps=1, bottom=ref["rest_deg"] - 0.7 * depth))
    pipe = Pipeline(Backend(lambda t: squat_landmarks(shallow[t])), "practice", "left", "fixed", ref)
    texts = [pipe.process(IMG, t)["feedback"]["text"] for t in sorted(shallow)]
    assert len(pipe.reps) == 1 and pipe.reps[0]["peak_delta_deg"] < -10
    assert SQUAT.feedback.short_rep in texts and "depth short of reference" in texts[-1]
    partial = dict(squat_trace(reps=2, bottom=ref["rest_deg"] - 0.35 * depth))
    pipe = Pipeline(Backend(lambda t: squat_landmarks(partial[t])), "practice", "left", "fixed", ref)
    for t in sorted(partial):
        pipe.process(IMG, t)
    assert pipe.reps == []


def test_squat_abstains_with_its_own_joint_names():
    ref = squat_reference()
    hidden = squat_landmarks(170, vis=0.1)
    r = Pipeline(Backend(lambda t: hidden), "practice", "left", "fixed", ref).process(IMG, 0)
    assert r["feedback"] == {"code": "LOW_VISIBILITY", "text": "Cannot assess: keep the selected hip, knee and ankle visible."}


def test_squat_teach_auto_captures():
    angles = dict(squat_trace(reps=1))
    pipe = Pipeline(Backend(lambda t: squat_landmarks(angles[t])), "teach", "left", "fixed", spec=SQUAT)
    captured = [pipe.process(IMG, t)["captured"] for t in sorted(angles)]
    assert captured[-1] and not captured[0]
    assert refs.build_reference(pipe.samples, "left", spec=SQUAT)["direction"] == "decrease"


def test_describe_uses_spec_wording():
    rep = {"assessable": True, "index": 2, "peak_delta_deg": 12.0, "duration_ms": 2000, "reference_duration_ms": 1800}
    assert describe(rep, SQUAT) == "Rep 2: depth beyond reference (+12 deg), 2.0 s vs 1.8 s."
    assert describe(rep) == "Rep 2: peak above reference (+12 deg), 2.0 s vs 1.8 s."


def test_pipeline_refuses_mismatched_reference_and_spec():
    with pytest.raises(ValueError, match="different exercise"):
        Pipeline(Backend(lambda t: None), "practice", "left", "fixed", squat_reference(), spec=ARM)


# --- references: v1 compatibility and refusal of unknown definitions ------------------------------------------

def test_v1_reference_is_upgraded_in_memory_and_usable_for_practice(tmp_path):
    shutil.copy(FIXTURE, tmp_path / "ref_0123456789ab.json")
    ref = refs.load("ref_0123456789ab", tmp_path)
    assert (ref["schema_version"], ref["spec_version"], ref["direction"], ref["upgraded_from_schema"]) == (2, 1, "increase", 1)
    assert json.loads((tmp_path / "ref_0123456789ab.json").read_text())["schema_version"] == 1  # file untouched
    angles = dict(trace(reps=2, peak=ref["peak_deg"]))
    pipe = Pipeline(Backend(lambda t: landmarks(angles[t])), "practice", "left", "fixed", ref)
    for t in sorted(angles):
        pipe.process(IMG, t)
    assert len(pipe.reps) == 2


def test_v1_and_v2_references_give_the_same_practice_result():
    v1 = json.loads(FIXTURE.read_text())
    v2 = refs.build_reference(trace(), "left")
    assert {k: v2[k] for k in ("sample_times_ms", "angle_deg", "peak_deg", "rest_deg", "duration_ms")} == \
           {k: v1[k] for k in ("sample_times_ms", "angle_deg", "peak_deg", "rest_deg", "duration_ms")}


@pytest.mark.parametrize("change", [
    {"exercise_id": "jumping_jack"}, {"spec_version": 2}, {"direction": "decrease"}, {"feature_version": "arm_torso_2d_v9"},
])
def test_unknown_or_changed_definitions_ask_to_teach_again(change):
    ref = refs.build_reference(trace(), "left")
    with pytest.raises(refs.ReferenceError_, match="teach it again"):
        refs.validate({**ref, **change})


def test_v1_reference_for_anything_but_the_arm_raise_is_refused():
    v1 = json.loads(FIXTURE.read_text())
    with pytest.raises(refs.ReferenceError_):
        refs.validate({**v1, "exercise_id": "squat_knee_side"})


def test_reference_listing_reports_the_exercise(tmp_path):
    refs.save(squat_reference(), tmp_path)
    assert refs.list_refs(tmp_path)[0]["exercise_id"] == "squat_knee_side"


# --- teach recording (D-14): landmarks and a few keyframes, bounded, memory only -------------------------------

def small(**kw):
    return dataclasses.replace(config.settings, **kw)


def teach(n, settings, step=66, lm=lambda t: landmarks(20)):
    pipe = Pipeline(Backend(lm), "teach", "left", "fixed", settings=settings)
    rng = np.random.default_rng(0)
    for i in range(n):
        pipe.process(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), i * step)
    return pipe


def test_teach_recording_respects_frame_and_duration_limits():
    assert teach(100, small(teach_max_frames=30)).recording.status()["pose_frames"] == 30
    rec = teach(100, small(teach_max_ms=2000)).recording
    assert rec.times[-1] - rec.times[0] <= 2000 and rec.limit_reached == "duration"


def test_teach_keyframes_are_few_small_and_spread_out():
    rec = teach(600, small(teach_max_keyframes=4, keyframe_max_px=128)).recording  # ~40 s
    assert len(rec.keyframes) <= 4
    times = [t for t, _ in rec.keyframes]
    assert times[0] == 0 and times[-1] > 20000
    import cv2
    img = cv2.imdecode(np.frombuffer(rec.keyframes[0][1], np.uint8), cv2.IMREAD_COLOR)
    assert max(img.shape[:2]) <= 128


def test_teach_recording_keeps_nan_for_missing_people_and_releases():
    pipe = teach(20, config.settings, lm=lambda t: None if t < 600 else landmarks(20))
    times, lms = pipe.recording.trajectory()
    assert lms.shape == (20, 33, 3) and lms.dtype == np.float32
    assert np.isnan(lms[0]).all() and not np.isnan(lms[-1]).any()
    assert pipe.summary()["teach_recording"]["pose_frames"] == 20
    pipe.release()
    assert pipe.recording.trajectory()[0].size == 0 and pipe.samples == []


def test_teach_recording_memory_stays_bounded_at_the_default_limits():
    """A full-length teach at 15 Hz with full-size frames: landmarks + keyframes stay well under 2 MB."""
    rec = TeachRecording(config.settings.teach_max_ms, config.settings.teach_max_frames,
                         config.settings.teach_max_keyframes, config.settings.keyframe_max_px)
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)  # noise: worst case for JPEG size
    for i in range(int(config.settings.teach_max_ms / 66) + 50):
        rec.add(i * 66, landmarks(20), frame)
    assert rec.limit_reached == "duration" and len(rec.keyframes) <= config.settings.teach_max_keyframes
    assert rec.nbytes() < 2_000_000, rec.status()


def test_practice_and_preview_keep_no_recording():
    assert Pipeline(Backend(lambda t: None), "preview", "left", "fixed").recording is None


# --- policy fields ----------------------------------------------------------------------------------------------

def test_policy_reports_next_due_time():
    pipe = Pipeline(Backend(lambda t: landmarks(20)), "preview", "left", "fixed")
    first = pipe.process(IMG, 0)
    assert first["policy"] == {"state": "active", "next_due_ms": 58}  # 66.7 ms at 15 Hz - 9 ms tolerance, rounded up
    rest = Pipeline(Backend(lambda t: landmarks(20)), "preview", "left", "adaptive")
    for i in range(60):
        r = rest.process(IMG, i * 66)
    assert r["policy"]["state"] == "rest" and r["policy"]["next_due_ms"] - rest.scheduler.last_pose_t == 241
