"""v1 unsupported-movement and failure tests (kept apart from the success tests in test_v1_supported.py).

Covers: unsupported movements, Qwen/pose disagreement, wrong camera view, framing problems, no movement, Qwen
unavailable / not loaded / slow / unreadable, development mode, refused confirmations, teach auto-end never
truncating a movement, and saved data never being deleted automatically.
"""
import dataclasses
import json
import socket
import urllib.error

import cv2
import pytest
from fastapi.testclient import TestClient

from kineedge import app as appmod
from kineedge import config, exercises, understanding
from kineedge.sessions import SessionManager
from kineedge.vlm import VLMWorker
from v1_helpers import FRAME, STEP, Scripted, arm_frames, body, decide, profile, qwen, run_demo, squat_frames

ARM = "single_arm_raise_front"
JPG = cv2.imencode(".jpg", FRAME)[1].tobytes()


def jumping_jacks(n=3):
    """Arms and legs move together: the arm signals alone look like a valid (two-arm) raise."""
    frames = []
    for _, a in profile(reps=n, peaks=(150,), rep_ms=900, gap_ms=300):
        frames.append(body(arm_left=a, arm_right=a))
    return frames


# --- unsupported movements and disagreement ------------------------------------------------------------------

def test_qwen_unsupported_overrules_a_movement_the_rules_alone_would_accept():
    demo = run_demo(jumping_jacks(), 3)
    d = decide(demo, qwen("unsupported", side="both"))
    assert d["rules"]["exercise_id"] == ARM  # pose evidence alone would have accepted an arm raise
    assert d["status"] == "unsupported" and d["proposed"] is None and d["options"] == []
    assert "arm raise (from the front) and squat (from the side)" in d["message"]


@pytest.mark.xfail(strict=True, reason="known weakness, D-24 (deferred until real Qwen results): if Qwen names jumping "
                   "jacks a single arm raise with side 'both', pose evidence supports both arms and the resolver agrees")
def test_known_weakness_jumping_jacks_named_arm_raise_both_sides():
    d = decide(run_demo(jumping_jacks(), 3), qwen(ARM, side="both"))
    assert d["status"] != "agreed"


def test_side_disagreement_is_shown_as_a_choice():
    demo = run_demo(arm_frames("right"), 1)
    d = decide(demo, qwen(side="left"))
    assert d["status"] == "conflict" and [(o["exercise_id"], o["side"]) for o in d["options"]] == [(ARM, "right")]


@pytest.mark.parametrize("view", ["side", "front", "unclear"])
def test_exercise_disagreement_offers_what_was_measured(view):
    demo = run_demo(arm_frames("left"), 1)
    d = decide(demo, qwen("squat_knee_side", side="left", view=view))
    assert d["status"] == "conflict" and d["proposed"] is None
    assert [(o["exercise_id"], o["side"]) for o in d["options"]] == [(ARM, "left")]


@pytest.mark.parametrize("proposal_view,film", [("side", "side"), ("front", "side")])
def test_arm_raise_filmed_from_the_side_asks_for_the_front(proposal_view, film):
    frames = [body(arm_left=a, view=film) for _, a in profile()]
    d = decide(run_demo(frames, 1, stop_at_end=True), qwen(view=proposal_view))
    assert d["status"] == "unclear_framing" and d["reason"] == "wrong_view" and "from the front" in d["message"]


def test_squat_filmed_from_the_front_asks_for_the_side():
    frames = [body(knee=180, view="front") for _ in profile()]
    d = decide(run_demo(frames, 1, stop_at_end=True), qwen("squat_knee_side", side="both", view="front"))
    assert d["status"] == "unclear_framing" and "from the side" in d["message"]


def test_cropped_limb_reported_by_qwen_and_confirmed_by_missing_tracking():
    frames = [body(arm_left=a, cut=(13, 15)) for _, a in profile()]
    d = decide(run_demo(frames, 1, stop_at_end=True), qwen(framing=["limb_cropped"]))
    assert d["status"] == "unclear_framing" and d["reason"] == "limb_cropped" and "cut off" in d["message"]


# --- regression (review 2026-12-06): 'agreed' must not skip view contradictions or Qwen's framing warnings -------

def test_qwen_view_contradicting_the_measured_view_is_never_agreed():
    """Pose evidence: clearly front. Qwen: arm raise, but filmed from the side. Before the fix this was 'agreed'."""
    d = decide(run_demo(arm_frames("left"), 1), qwen(view="side"))
    assert d["view_estimate"]["view"] == "front"
    assert d["status"] == "unclear_framing" and d["reason"] == "view_disagreement" and d["options"] == []
    assert d["next_step"] == "teach_again" and "from the front" in d["message"]


def _ev(view_ok=True):
    return [{"exercise_id": ARM, "side": "left", "name": "arm raise", "status": "supported", "reps": 1,
             "supported": view_ok, "reference_ok": True, "view_ok": view_ok, "strength": 2.0, "coverage": 1.0}]


@pytest.mark.parametrize("qwen_view,pose_view,want", [
    ("front", "front", "agreed"),
    ("oblique", "front", "agreed"),          # one source confirms, none contradicts
    ("front", "oblique", "agreed"),
    ("side", "front", "view_disagreement"),  # confirmed by one, contradicted by the other
    ("side", "oblique", "wrong_view"),       # contradicted, not confirmed
    ("side", "unclear", "wrong_view"),
    ("oblique", "oblique", "view_unclear"),  # nobody confirms the view the exercise needs
    ("unclear", "unclear", "view_unclear"),
    ("unclear", "oblique", "view_unclear"),
])
def test_view_rule_table(qwen_view, pose_view, want):
    prop = {"exercise_id": ARM, "side": "left", "view": qwen_view, "posture": "standing", "framing": []}
    d = understanding.resolve(prop, _ev(), {"view": pose_view})
    assert (d["status"] if want == "agreed" else d["reason"]) == want
    assert (d["status"] == "agreed") == (want == "agreed")


@pytest.mark.parametrize("problem", sorted(understanding.FRAMING_PROBLEMS))
def test_qwen_framing_warning_blocks_automatic_agreement(problem):
    """Measurement works, Qwen reports a framing problem: the person decides (conflict), it is never auto-agreed."""
    d = decide(run_demo(arm_frames("left"), 1), qwen(framing=[problem]))
    assert d["status"] == "conflict" and d["reason"] == "framing_warning" and d["proposed"] is None
    assert [(o["exercise_id"], o["side"]) for o in d["options"]] == [(ARM, "left")] and d["next_step"] == "choose"
    assert understanding.FRAMING_TEXT[problem] in d["message"]


def test_no_obvious_issue_is_not_a_framing_problem():
    assert decide(run_demo(arm_frames("left"), 1), qwen(framing=["no_obvious_issue"]))["status"] == "agreed"


def test_every_decision_names_its_next_step():
    cases = [(None, "retry_understanding"), (qwen(), "confirm"), (qwen(side="right"), "choose"),
             (qwen(view="side"), "teach_again"), (qwen("unsupported", side="both"), "teach_again")]
    for fn, step in cases:
        d = decide(run_demo(arm_frames("left"), 1), fn or _raise(TimeoutError()))
        assert d["next_step"] == step, (d["status"], d["reason"])


def test_confirming_after_a_framing_warning_is_recorded_as_the_persons_choice(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(appmod, "propose_fn", qwen(framing=["possible_obstruction"]))
    sid = _taught(client, monkeypatch, arm_frames())
    assert client.post(f"/api/session/{sid}/understand").json()["status"] == "conflict"
    out = client.post(f"/api/session/{sid}/confirm", json={"exercise_id": ARM, "side": "left"}).json()
    assert out["reference"]["configuration"]["source"] == "user_resolved_conflict"


def test_no_movement_is_not_turned_into_a_reference():
    frames = [body() for _ in range(60)]
    d = decide(run_demo(frames, 1, stop_at_end=True), qwen())
    assert d["status"] == "unsupported" and "No complete repetition" in d["message"]
    assert not any(e["supported"] for e in d["evidence"]) and d["options"] == []


def test_no_person_at_all():
    demo = run_demo([None] * 40, 1, stop_at_end=True)
    d = decide(demo, qwen("unsupported", side="unclear", view="unclear", framing=["person_outside_frame"]))
    assert d["status"] == "unsupported" and not any(e["supported"] for e in d["evidence"])


# --- Qwen failures and recovery ------------------------------------------------------------------------------

def _raise(exc):
    def fn(*a, **k):
        raise exc
    return fn


@pytest.mark.parametrize("exc,code", [
    (urllib.error.URLError(ConnectionRefusedError(61, "Connection refused")), "server_not_running"),
    (urllib.error.URLError(socket.timeout("timed out")), "timeout"),
    (TimeoutError(), "timeout"),
    (understanding.InvalidOutput("bad"), "invalid_output"),
    (urllib.error.HTTPError("u", 500, "x", {}, None), "server_error"),
])
def test_qwen_failures_explain_the_cause_and_how_to_recover(exc, code):
    d = decide(run_demo(arm_frames(), 1), _raise(exc))
    assert d["status"] == "vlm_unavailable" and d["vlm"]["code"] == code and d["vlm"]["steps"]
    assert d["proposed"] is None and d["options"] == []  # nothing is decided without Qwen
    assert d["alternatives"]  # what the pose data supports is still reported (developer panel)


def test_model_not_loaded_names_the_load_command():
    d = decide(run_demo(arm_frames(), 1), qwen(), find=lambda b: None)
    assert d["vlm"]["code"] == "model_not_loaded" and any("lms load" in s for s in d["vlm"]["steps"])


def test_unreadable_or_out_of_schema_replies_are_rejected():
    ids = [ARM, "squat_knee_side"]
    ok = '{"exercise_id": "%s", "side": "left", "view": "front", "posture": "standing", "framing": [], "observation": "x"}'
    assert understanding.parse_proposal(ok % ARM, ids)["exercise_id"] == ARM
    for bad in ("no json", ok % "bicep_curl", ok.replace('"left"', "3") % ARM,
                ok.replace('"framing": []', '"framing": ["dance"]') % ARM):
        with pytest.raises(understanding.InvalidOutput):
            understanding.parse_proposal(bad, ids)
    medical = json.loads(ok % ARM)
    medical["observation"] = "looks like shoulder pain"
    assert understanding.parse_proposal(json.dumps(medical), ids)["observation"] == ""


def test_development_mode_is_labelled_and_only_offers_measured_options():
    d = decide(run_demo(arm_frames(), 1), enabled=False)
    assert d["development_mode"] and d["vlm"]["status"] == "disabled" and "Development mode" in d["message"]
    assert understanding.configuration(d, ARM, "left")["source"] == "manual_degraded"


# --- API refusals, retry, and data safety --------------------------------------------------------------------

@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, ref_dir=tmp_path, experimental=True))
    monkeypatch.setattr(appmod, "vlm", VLMWorker(enabled=True, find_fn=lambda b: "qwen3.5-4b"))
    monkeypatch.setattr(appmod, "sessions", SessionManager(4, 120, on_drop=appmod._forget))
    return TestClient(appmod.app), tmp_path


def _taught(client, monkeypatch, frames, reps=1):
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted(frames))
    sid = client.post("/api/session", json={"mode": "teach", "consent": True, "reps": reps}).json()["session_id"]
    for i in range(len(frames)):
        if client.post(f"/api/session/{sid}/frame?t_ms={i * STEP}", content=JPG).status_code != 200:
            break
    return sid


def test_qwen_outage_blocks_saving_until_a_retry_succeeds(api, monkeypatch):
    client, ref_dir = api
    monkeypatch.setattr(appmod, "propose_fn", _raise(urllib.error.URLError(ConnectionRefusedError())))
    sid = _taught(client, monkeypatch, arm_frames())
    d = client.post(f"/api/session/{sid}/understand").json()
    assert d["status"] == "vlm_unavailable" and d["vlm"]["code"] == "server_not_running"
    assert client.post(f"/api/session/{sid}/confirm", json={"exercise_id": ARM, "side": "left"}).status_code == 409
    assert not list(ref_dir.glob("ref_*.json"))  # no pose-only reference in product mode
    monkeypatch.setattr(appmod, "propose_fn", qwen())
    assert client.post(f"/api/session/{sid}/understand").json()["status"] == "vlm_unavailable"  # cached until retry
    assert client.post(f"/api/session/{sid}/understand?retry=true").json()["status"] == "agreed"
    assert client.post(f"/api/session/{sid}/confirm", json={"exercise_id": ARM, "side": "left"}).json()["saved"]


def test_confirming_a_configuration_the_demonstration_does_not_support_is_refused(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(appmod, "propose_fn", qwen())
    sid = _taught(client, monkeypatch, arm_frames("left"))
    client.post(f"/api/session/{sid}/understand")
    for bad in ({"exercise_id": ARM, "side": "right"}, {"exercise_id": "squat_knee_side", "side": "left"},
                {"exercise_id": "nope", "side": "left"}):
        assert client.post(f"/api/session/{sid}/confirm", json=bad).status_code == 400


@pytest.mark.parametrize("proposal,frames,reps,status", [
    (qwen("unsupported", side="both"), "jj", 3, "unsupported"),       # pose evidence alone would accept an arm raise
    (qwen(view="side"), "arm", 1, "unclear_framing"),                  # view_disagreement abstention
])
def test_product_mode_refuses_to_save_after_unsupported_or_abstention(api, monkeypatch, proposal, frames, reps, status):
    """D-27: no override of an unsupported decision or an abstention in product mode; nothing is written."""
    client, ref_dir = api
    monkeypatch.setattr(appmod, "propose_fn", proposal)
    sid = _taught(client, monkeypatch, jumping_jacks() if frames == "jj" else arm_frames(), reps)
    d = client.post(f"/api/session/{sid}/understand").json()
    assert d["status"] == status and d["alternatives"]  # measurable, but not offered
    for alt in d["alternatives"]:
        r = client.post(f"/api/session/{sid}/confirm", json={"exercise_id": alt["exercise_id"], "side": alt["side"]})
        assert r.status_code == 409 and "Teach again" in r.json()["detail"]
    assert not list(ref_dir.glob("ref_*.json"))


def test_product_mode_saves_only_the_offered_configuration(api, monkeypatch):
    client, ref_dir = api
    monkeypatch.setattr(appmod, "propose_fn", qwen(ARM, side="left"))
    sid = _taught(client, monkeypatch, jumping_jacks(), 3)  # both arms measurable; 'left' agreed (D-24 baseline)
    d = client.post(f"/api/session/{sid}/understand").json()
    assert d["status"] == "agreed" and any(a["side"] == "right" for a in d["alternatives"])
    assert client.post(f"/api/session/{sid}/confirm", json={"exercise_id": ARM, "side": "right"}).status_code == 409
    out = client.post(f"/api/session/{sid}/confirm", json={"exercise_id": ARM, "side": "left"}).json()
    assert out["reference"]["configuration"]["source"] == "vlm_agreed" and len(list(ref_dir.glob("ref_*.json"))) == 1


def test_development_mode_confirm_marks_the_reference_degraded(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(appmod, "vlm", VLMWorker(enabled=False))
    sid = _taught(client, monkeypatch, arm_frames())
    assert client.get("/api/health").json()["product_mode"] == "development"
    assert client.post(f"/api/session/{sid}/understand").json()["development_mode"]
    out = client.post(f"/api/session/{sid}/confirm", json={"exercise_id": ARM, "side": "left"}).json()
    assert out["reference"]["configuration"]["source"] == "manual_degraded"


def test_health_gives_recovery_steps_when_qwen_is_unreachable(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(appmod, "vlm", VLMWorker(enabled=True, find_fn=_raise(urllib.error.URLError(ConnectionRefusedError()))))
    h = client.get("/api/health").json()
    assert h["vlm_status"] == "unavailable" and h["vlm_help"]["code"] == "server_not_running"
    assert h["product_mode"] == "product" and "lms server start" in h["vlm_help"]["steps"]


def test_teach_steps_and_sessions_never_delete_saved_references(api, monkeypatch):
    client, ref_dir = api
    keep = ref_dir / "ref_0123456789ab.json"
    keep.write_text("{\"not\": \"even valid\"}")  # even an unreadable personal file is left alone
    monkeypatch.setattr(appmod, "propose_fn", qwen())
    sid = _taught(client, monkeypatch, arm_frames())
    client.post(f"/api/session/{sid}/understand")
    client.post(f"/api/session/{sid}/confirm", json={"exercise_id": ARM, "side": "left"})
    sid2 = _taught(client, monkeypatch, arm_frames())
    client.post(f"/api/session/{sid2}/stop")
    appmod.sessions.close_all("shutdown")
    assert keep.read_text() == "{\"not\": \"even valid\"}" and len(list(ref_dir.glob("ref_*.json"))) == 2


# --- teach auto-end never truncates the movement -------------------------------------------------------------

def test_fewer_repetitions_than_announced_never_end_the_recording():
    demo = run_demo(arm_frames(reps=2, tail_ms=4000), 3)
    assert not demo.finished and demo.reps_seen == 2
    demo.stop("done")  # Done keeps what was shown
    assert decide(demo)["status"] == "agreed"


@pytest.mark.parametrize("hold_at", [1.0, 0.5])
def test_holding_still_mid_movement_does_not_end_the_recording(hold_at):
    """Pause for 3 s at the top (1.0) or halfway down (0.5), then finish: the end comes only after the return."""
    t, frames = 0, []
    for _ in range(15):
        frames.append(8.0)
    n = 24
    for i in range(n // 2):
        frames.append(8 + 112 * (i / (n // 2 - 1)))
    if hold_at < 1:
        frames += [8 + 112 * (1 - k / 6) for k in range(1, 4)]  # part of the way down
    frames += [frames[-1]] * 45  # 3 s still
    level = frames[-1]
    frames += [level - (level - 8) * k / 8 for k in range(1, 9)] + [8.0] * 30
    demo = run_demo([body(arm_left=a) for a in frames], 1)
    stopped_at = len(demo.recording.times)
    assert demo.end_reason == "auto" and stopped_at > len(frames) - 30  # only in the final rest


def test_very_slow_repetition_is_not_cut_short():
    demo = run_demo(arm_frames(rep_ms=9000), 1)
    assert demo.end_reason == "auto" and demo.reps_seen == 1
    d = decide(demo)
    assert next(e for e in d["evidence"] if e["side"] == "left" and e["exercise_id"] == ARM)["supported"]


def test_walking_out_of_view_after_the_movement_does_not_end_by_itself():
    frames = arm_frames(tail_ms=600) + [None] * 40
    demo = run_demo(frames, 1)
    assert not demo.finished  # no stillness was seen, so only Done or the limit can end it


def test_recording_limit_ends_the_demonstration(monkeypatch):
    s = dataclasses.replace(config.settings, teach_max_ms=2000)
    demo = run_demo(arm_frames(reps=1, tail_ms=0, lead_ms=3000), 1, settings=s)
    assert demo.finished and demo.end_reason == "limit"
    with pytest.raises(ValueError):
        demo.process(FRAME, 10**6)


def test_teach_without_preselection_rejects_bad_repetition_counts():
    from kineedge.teach import Demonstration
    for n in (0, 4):
        with pytest.raises(ValueError):
            Demonstration(Scripted([None]), n)
    assert exercises.get(ARM).description and exercises.get("squat_knee_side").description
