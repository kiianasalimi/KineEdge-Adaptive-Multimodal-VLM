"""v1 success tests: supported exercises go Teach -> Understand -> Confirm -> Practise.

Synthetic landmarks and a scripted Qwen stand-in (development only; v1 acceptance needs the real model, D-20).
Unsupported movements and failure paths are in test_v1_unsupported_and_failures.py.
"""
import dataclasses

import pytest
from fastapi.testclient import TestClient

from kineedge import app as appmod
from kineedge import config, exercises
from kineedge import reference as refs
from kineedge.pipeline import Pipeline
from kineedge.sessions import SessionManager
from kineedge.vlm import VLMWorker
from v1_helpers import FRAME, STEP, Scripted, arm_frames, body, decide, profile, qwen, run_demo, squat_frames

ARM, SQUAT = exercises.get("single_arm_raise_front"), exercises.get("squat_knee_side")


@pytest.mark.parametrize("side", ["left", "right"])
def test_one_rep_arm_raise_is_understood_and_agreed(side):
    demo = run_demo(arm_frames(side), 1)
    assert demo.end_reason == "auto" and demo.reps_seen == 1
    d = decide(demo, qwen(side=side))
    assert d["status"] == "agreed" and d["proposed"]["exercise_id"] == ARM.id and d["proposed"]["side"] == side
    assert d["view_estimate"]["view"] == "front" and d["vlm"]["status"] == "ok" and not d["development_mode"]
    supported = [(e["exercise_id"], e["side"]) for e in d["evidence"] if e["supported"]]
    assert supported == [(ARM.id, side)]  # the still arm and the still legs are not mistaken for a movement


def test_squat_from_the_side_is_understood_and_measured_on_a_visible_knee():
    demo = run_demo(squat_frames(reps=2), 2)
    assert demo.end_reason == "auto" and demo.reps_seen == 2
    d = decide(demo, qwen("squat_knee_side", side="both", view="side"))
    assert d["status"] == "agreed" and d["proposed"]["exercise_id"] == SQUAT.id
    assert d["view_estimate"]["view"] == "side" and d["proposed"]["status"] == "experimental"


def test_qwen_choice_decides_the_measured_configuration():
    """Same demonstration, two Qwen proposals: the configuration follows Qwen whenever the pose evidence supports it."""
    frames = [body(arm_left=a, arm_right=a) for _, a in profile()]  # both arms move the same way
    demo = run_demo(frames, 1)
    left = decide(demo, qwen(side="left"))
    right = decide(demo, qwen(side="right"))
    assert left["status"] == right["status"] == "agreed"
    assert (left["proposed"]["side"], right["proposed"]["side"]) == ("left", "right")


def test_single_rep_reference_matches_the_hackathon_construction():
    samples = [(t, a) for t, a in profile()]
    old = refs.build_reference(samples, "left", spec=ARM)
    new = refs.build_reference(samples, "left", spec=ARM, max_reps=3)
    drop = ("reference_id", "created_at", "reps_demonstrated")
    assert {k: v for k, v in new.items() if k not in drop} == {k: v for k, v in old.items() if k not in drop}
    assert new["reps_demonstrated"] == 1


def test_three_rep_reference_uses_the_median_repetition():
    samples = profile(reps=3, peaks=(110, 150, 130))
    ref = refs.build_reference(samples, "left", spec=ARM, max_reps=3)
    assert ref["reps_demonstrated"] == 3 and ref["rep_peaks_deg"] == pytest.approx([110, 150, 130], abs=1.5)
    assert ref["peak_deg"] == pytest.approx(130, abs=1.5)  # median: the unusual 150 does not set the reference
    assert len(ref["angle_deg"]) == refs.N_COMBINED and 0 < ref["rep_consistency"] < 1
    refs.validate(ref)


def test_two_rep_reference_and_squat_direction():
    ref = refs.build_reference(profile(reps=2, peaks=(95, 85), rest=176), "left", spec=SQUAT, max_reps=3)
    assert ref["reps_demonstrated"] == 2 and ref["peak_deg"] == pytest.approx(90, abs=1.5)  # deeper = lower angle
    assert ref["direction"] == "decrease"


def test_teach_ends_only_after_the_requested_number_of_repetitions():
    frames = arm_frames(reps=3, peaks=(120,), gap_ms=1700)  # long pauses between repetitions
    demo = run_demo(frames, 3)
    assert demo.end_reason == "auto" and demo.reps_seen == 3
    assert demo.recording.times[-1] >= frames.index(frames[-1]) * STEP - 100  # it ran through the third repetition


def test_keyframe_strip_has_start_furthest_and_end():
    demo = run_demo(arm_frames(), 1)
    picks = demo.strip_frames()
    assert len(picks) == 3 and picks[0][0] < picks[1][0] < picks[2][0]
    peak_t = max(profile(), key=lambda x: x[1])[0]
    assert abs(picks[1][0] - peak_t) <= 2 * STEP  # the middle picture is the moment furthest from the start


# --- through the HTTP API ------------------------------------------------------------------------------------

@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, ref_dir=tmp_path, experimental=True))
    monkeypatch.setattr(appmod, "vlm", VLMWorker(enabled=True, find_fn=lambda b: "qwen3.5-4b"))
    monkeypatch.setattr(appmod, "sessions", SessionManager(4, 120, on_drop=appmod._forget))
    return TestClient(appmod.app), tmp_path


def _teach(client, monkeypatch, frames, reps):
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted(frames))
    sid = client.post("/api/session", json={"mode": "teach", "consent": True, "reps": reps}).json()["session_id"]
    import cv2
    jpg = cv2.imencode(".jpg", FRAME)[1].tobytes()
    last = None
    for i in range(len(frames)):
        r = client.post(f"/api/session/{sid}/frame?t_ms={i * STEP}", content=jpg)
        if r.status_code == 409:
            break
        last = r.json()
    return sid, last


def test_full_v1_flow_teach_understand_confirm_practise(api, monkeypatch):
    client, ref_dir = api
    monkeypatch.setattr(appmod, "propose_fn", qwen(side="right"))
    sid, last = _teach(client, monkeypatch, arm_frames("right", reps=2, peaks=(115, 125)), 2)
    assert last["captured"] and last["feedback"]["code"] == "TEACH_DONE" and last["exercise_id"] is None
    d = client.post(f"/api/session/{sid}/understand").json()
    assert d["status"] == "agreed" and d["vlm"]["model"] == "scripted-qwen" and d["vlm"]["image"].startswith("data:image/jpeg")
    assert client.get(f"/api/session/{sid}/understand").json()["status"] == "agreed"  # cached, keeps the session alive
    out = client.post(f"/api/session/{sid}/confirm", json={"exercise_id": ARM.id, "side": "right"}).json()
    ref = out["reference"]
    assert out["saved"] and ref["reps_demonstrated"] == 2 and ref["configuration"]["source"] == "vlm_agreed"
    assert ref["configuration"]["vlm_proposal"]["exercise_id"] == ARM.id and "observation" not in ref["configuration"]["vlm_proposal"]
    assert client.get(f"/api/session/{sid}/understand").status_code == 404  # demonstration released after saving
    listed = client.get("/api/references").json()["references"]
    assert listed[0]["configured_by"] == "vlm_agreed" and listed[0]["reps_demonstrated"] == 2

    # Practise against it: side and exercise come from the reference.
    practice = [body(arm_right=a) for _, a in profile(reps=3, peaks=(120,))]
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted(practice))
    pid = client.post("/api/session", json={"mode": "practice", "consent": True, "scheduler": "fixed",
                                            "reference_id": ref["reference_id"]}).json()["session_id"]
    import cv2
    jpg = cv2.imencode(".jpg", FRAME)[1].tobytes()
    for i in range(len(practice)):
        res = client.post(f"/api/session/{pid}/frame?t_ms={i * STEP}", content=jpg).json()
    assert res["rep_count"] == 3 and res["exercise_id"] == ARM.id


def test_practice_thresholds_come_from_the_personal_reference():
    small = refs.build_reference(profile(reps=2, peaks=(60,)), "left", spec=ARM, max_reps=3)
    big = refs.build_reference(profile(reps=2, peaks=(150,)), "left", spec=ARM, max_reps=3)
    run = lambda ref: Pipeline(Scripted([body(arm_left=a) for _, a in profile(reps=2, peaks=(70,))]),  # noqa: E731
                               "practice", "left", "fixed", ref)
    counts = []
    for ref in (small, big):
        p = run(ref)
        for i in range(len(profile(reps=2, peaks=(70,)))):
            p.process(FRAME, i * STEP)
        counts.append(len(p.reps))
    assert counts == [2, 0]  # a 70-degree raise counts against a small reference, not against a large one
