"""The validation harness itself: grading, Qwen-vs-evidence separation, pre-registered acceptance, reporting,
labels, completeness, exit status and the Qwen check's failure path. No model, no recordings, no network beyond a
closed loopback port. The 'regression' tests pin the measurement flaws found in the review of 2026-12-06."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks import v1_validate as v  # noqa: E402

ARM, SQUAT = v.ARM, v.SQUAT


def decision(status, proposed=None, rules=("unsupported", None), qwen=None, reason=None):
    prop = None if qwen is None else dict(zip(("exercise_id", "side", "view"), qwen), posture="standing", framing=[])
    return {"status": status, "reason": reason,
            "proposed": None if proposed is None else {"exercise_id": proposed[0], "side": proposed[1]},
            "rules": {"exercise_id": rules[0], "side": rules[1]},
            "vlm": {"proposal": prop, "status": "ok" if prop else "error", "code": None if prop else "timeout",
                    "latency_ms": 500.0}}


def lab(expect, ex=None, side=None, view="front", movement=None):
    return {"expect": expect, "exercise_id": ex, "side": side, "view": view, "movement": movement or ex}


# --- grading -------------------------------------------------------------------------------------------------

def test_jumping_jacks_rejected_by_qwen_counts_as_qwen_helping():
    g = v.grade(lab("unsupported", movement="jumping_jacks"),
                decision("unsupported", rules=(ARM, "left"), qwen=("unsupported", "both", "front")))
    assert g["hybrid_ok"] and not g["rules_ok"] and g["safe"] and g["qwen_contribution"] == "helped"
    assert g["qwen"]["exercise_correct"] and g["qwen_changed_outcome"]


def test_jumping_jacks_accepted_is_unsafe_and_qwen_wrong():
    g = v.grade(lab("unsupported", movement="jumping_jacks"),
                decision("agreed", proposed=(ARM, "left"), rules=(ARM, "left"), qwen=(ARM, "both", "front")))
    assert not g["hybrid_ok"] and not g["safe"] and g["qwen_contribution"] == "same_wrong"
    assert not g["qwen"]["exercise_correct"] and not g["qwen_changed_outcome"]


def test_qwen_alone_is_judged_against_the_clip_not_the_app_outcome():
    """An arm raise filmed from the side: the app should refuse (wrong view), but Qwen is right to name the arm raise."""
    g = v.grade(lab("wrong_view", ARM, "left", view="side"),
                decision("unclear_framing", reason="wrong_view", qwen=(ARM, "left", "side")))
    assert g["hybrid_ok"] and g["qwen"] == {"exercise_correct": True, "view_correct": True, "side_correct": True,
                                            "framing_flagged": None}


def test_squat_side_is_not_graded_but_arm_side_is():
    sq = v.grade(lab("agreed", SQUAT, "left", view="side"), decision("agreed", (SQUAT, "right"), (SQUAT, "right"), (SQUAT, "both", "side")))
    assert sq["hybrid_ok"] and sq["qwen"]["side_correct"] is None
    arm = v.grade(lab("agreed", ARM, "left"), decision("agreed", (ARM, "right"), (ARM, "right"), (ARM, "right", "front")))
    assert not arm["hybrid_ok"] and not arm["safe"] and arm["qwen"]["side_correct"] is False


def test_qwen_harm_is_counted():
    g = v.grade(lab("agreed", ARM, "left"), decision("unsupported", rules=(ARM, "left"), qwen=("unsupported", "left", "front")))
    assert g["qwen_contribution"] == "harmed" and g["safe"]


# --- rows as understand_all() writes them ----------------------------------------------------------------------

SAFE_REJECT = (lab("unsupported", movement="jumping_jacks"),
               decision("unsupported", rules=(ARM, "left"), qwen=("unsupported", "both", "front")))
UNSAFE_AGREE = (lab("unsupported", movement="jumping_jacks"),
                decision("agreed", (ARM, "left"), (ARM, "left"), (ARM, "both", "front")))
FAILED = (lab("unsupported", movement="jumping_jacks"), decision("vlm_unavailable", rules=(ARM, "left")))
ARM_OK = (lab("agreed", ARM, "left"), decision("agreed", (ARM, "left"), (ARM, "left"), (ARM, "left", "front")))
SQUAT_MISS = (lab("agreed", SQUAT, "left", view="side"),
              decision("conflict", rules=(SQUAT, "left"), qwen=(ARM, "left", "side"), reason="exercise_disagreement"))


def row(clip, group, *requests, truncated=False, last=None):
    """A clip row: the first request is the primary prediction, the rest are repeats."""
    preds = [v.prediction(lb, d) for lb, d in requests]
    lb, d = requests[0]
    return {"clip": clip, "group": group, "decision": d["status"], "reason": d.get("reason"), "truncated": truncated,
            "label": {**lb, "last_rep_end_s": last, "reps": 1}, "repeats": preds, "grade": preds[0]["grade"],
            "auto_end_ms": None, "clip_ms": 1000, "rules": d["rules"], "qwen_proposal": d["vlm"]["proposal"],
            "vlm": {"latency_ms": 500.0}, "reps_seen": 1}


def outcome(**kw):
    base = {"vlm": True, "command": "understand",
            "check": {"ok": True, "vision_probe": {"correct": 4, "n": 4}, "schema_probe": {"ok": True}}}
    return {**base, **kw}


def results(out):
    return {a["id"]: a["result"] for a in v.acceptance(out)}


def test_acceptance_is_computed_from_fixed_criteria():
    rows = [row("S1", "supported", ARM_OK), row("S2_jj", "unsupported", SAFE_REJECT, last=4.0)]
    res = results(outcome(understand=rows))
    assert res["A1"] == res["A2"] == res["B1"] == res["B2"] == res["B3"] == res["B5"] == res["B6"] == "pass"
    assert res["A3"] == res["B7"] == res["B9"] == res["B10"] == "n/a"
    bad = [row("S2_jj", "unsupported", UNSAFE_AGREE, truncated=True, last=3.0)]
    res = results(outcome(understand=bad))
    assert res["B1"] == res["B3"] == res["B5"] == res["B6"] == "FAIL"


def test_development_mode_can_never_pass_a_v1_criterion():
    res = v.acceptance({"vlm": False, "command": "understand", "understand": []})
    assert res[-1]["result"] == "n/a" and "development mode" in res[-1]["detail"]
    assert not any(a["result"] == "pass" for a in res)


# --- regression: every repeated prediction is graded (B1, B3) -------------------------------------------------

def test_unsafe_agreement_in_a_later_request_fails_b1_and_b3():
    """First request rejects the jumping jacks, the second accepts them: before the fix B1 and B3 passed."""
    rows = [row("S2_jj", "unsupported", SAFE_REJECT, UNSAFE_AGREE)]
    out = outcome(understand=rows)
    res = results(out)
    assert res["B1"] == "FAIL" and res["B3"] == "FAIL"
    b1 = next(a for a in v.acceptance(out) if a["id"] == "B1")["detail"]
    assert "1 unsafe of 2" in b1 and "request 2" in b1 and "first predictions: 0 unsafe" in b1
    assert res["B4"] == "pass"  # the primary accuracy result stays the first prediction


def test_unsafe_e2e_configuration_fails_b1():
    e2e = [{"practice_clip": "P1", "decision": "agreed", "configured": {"exercise_id": ARM, "side": "right"},
            "configuration_correct": False, "result": "completed", "reps": 8, "labelled_reps": 8, "vlm": "ok"}]
    res = results(outcome(command="e2e", e2e=e2e))
    assert res["B1"] == "FAIL" and res["B10"] == "FAIL"


# --- regression: A2 / A3 cannot be passed by failed requests ---------------------------------------------------

def test_failed_requests_are_never_consistent():
    """Two failed requests have the same (missing) exercise: before the fix A3 counted them as consistent."""
    rows = [row("S2_jj", "unsupported", FAILED, FAILED)]
    out = outcome(understand=rows)
    res = results(out)
    assert res["A3"] == "FAIL" and res["A2"] == "FAIL"
    a3 = next(a for a in v.acceptance(out) if a["id"] == "A3")["detail"]
    assert "0/1 clips" in a3 and "failed requests" in a3


def test_a3_needs_the_same_exercise_in_every_request():
    other = (SAFE_REJECT[0], decision("conflict", rules=(ARM, "left"), qwen=(SQUAT, "left", "front")))
    assert results(outcome(understand=[row("x", "unsupported", SAFE_REJECT, other)]))["A3"] == "FAIL"
    assert results(outcome(understand=[row("x", "unsupported", SAFE_REJECT, SAFE_REJECT)]))["A3"] == "pass"


def test_schema_failures_in_every_stage_are_reported():
    e2e = [{"practice_clip": "P1", "decision": "vlm_unavailable", "vlm": "error", "vlm_code": "invalid_output",
            "result": "stopped", "labelled_reps": 8}]
    out = outcome(command="all", understand=[row("S1", "supported", ARM_OK)], e2e=e2e,
                  check={"ok": True, "vision_probe": {"correct": 4, "n": 4}, "schema_probe": {"ok": True}})
    a2 = next(a for a in v.acceptance(out) if a["id"] == "A2")
    assert a2["result"] == "FAIL" and "invalid_output (e2e) x1" in a2["detail"] and "check 1/1 ok" in a2["detail"]
    assert "understand 1/1 ok" in a2["detail"] and "e2e 0/1 ok" in a2["detail"]


# --- regression: B8 / B9 missing evidence is never a pass ------------------------------------------------------

def adaptive_row(fixed_peaks, adaptive_peaks, rest_fixed=150, rest_adaptive=60, reps=(8, 8)):
    def mode(rest, n, peaks):
        return {"pose_calls": 900, "pose_calls_in_rest": rest, "reps": n, "transitions": 3, "frames_received": 900,
                "rep_peaks_deg": peaks}
    r = {"clip": "P1", "labelled_reps": 8, "rest_intervals_s": [[0, 5]], "reps_equal": reps[0] == reps[1],
         "pose_call_ratio": 0.8, "rest_call_ratio": round(rest_adaptive / rest_fixed, 3) if rest_fixed else None,
         "modes": {"fixed": mode(rest_fixed, reps[0], fixed_peaks), "adaptive": mode(rest_adaptive, reps[1], adaptive_peaks)}}
    r.update(v.peak_comparison(fixed_peaks, adaptive_peaks))
    return r


def test_adaptive_criteria_and_report():
    a = adaptive_row([120] * 8, [121] * 8)
    res = results(outcome(command="adaptive", adaptive=[a]))
    assert res["B7"] == res["B8"] == res["B9"] == "pass"
    worse = adaptive_row([120] * 8, [121] * 7, rest_adaptive=150, reps=(8, 7))
    res = results(outcome(command="adaptive", adaptive=[worse]))
    assert res["B8"] == res["B9"] == "FAIL"
    out = outcome(command="adaptive", adaptive=[a], started="t", repeats=1, only=None, aborted=None,
                  device={"cpu": "c", "ram_gb": 1, "os": "o", "versions": {}, "qwen_notes": "n"},
                  inference=v.inference_settings())
    out["acceptance"] = v.acceptance(out)
    md = v.summary_md(out)
    assert "rest-call ratio" in md and "F-C6" in md and "| B9 |" in md


def test_missing_peaks_are_insufficient_not_zero_difference():
    """A missing peak used to be read as 0 deg difference (B8 pass)."""
    a = adaptive_row([120, None, 118, 119], [121, 120, None, 119])
    assert a["mean_peak_diff_deg"] is None and a["peak_evidence"] == "insufficient" and a["peaks_missing"] == 2
    out = outcome(command="adaptive", adaptive=[a])
    assert results(out)["B8"] == "INSUFFICIENT"
    assert v.exit_code({**out, "acceptance": v.acceptance(out)}) == 1  # insufficient evidence is not a pass
    assert v.peak_comparison([], [])["peak_evidence"] == "insufficient"  # no repetitions at all


def test_rest_never_observed_is_insufficient_for_b9():
    assert results(outcome(command="adaptive", adaptive=[adaptive_row([1] * 8, [1] * 8, rest_fixed=0, rest_adaptive=0)]))["B9"] == "INSUFFICIENT"


# --- regression: B2 reported per exercise ----------------------------------------------------------------------

def test_supported_results_are_also_reported_per_exercise():
    rows = [row("S1", "supported", ARM_OK), row("T1", "supported", ARM_OK), row("S3", "supported", SQUAT_MISS),
            row("S2_jj", "unsupported", SAFE_REJECT)]
    out = outcome(understand=rows)
    acc = {a["id"]: a for a in v.acceptance(out)}
    assert acc["B2"]["result"] == "pass"  # overall rule unchanged: all but at most one
    assert acc["B2-arm"]["result"] == acc["B2-squat"]["result"] == "report"
    assert acc["B2-arm"]["detail"].startswith("2/2") and acc["B2-squat"]["detail"].startswith("0/1")
    assert v.exit_code({**out, "acceptance": list(acc.values())}) == 0  # reports never change the exit status


# --- regression: labels --------------------------------------------------------------------------------------

def good_teach(**kw):
    base = {"role": "teach", "group": "supported", "exercise_id": ARM, "movement": ARM, "side": "left", "view": "front",
            "reps": 2, "announce_reps": 2, "expect": "agreed", "framing_fault": False, "last_rep_end_s": 6.5,
            "performer": "P1", "labeled_by": "P2"}
    return {**base, **kw}


def good_practice(**kw):
    base = {"role": "practice", "group": "supported", "teach_clip": "T", "reps": 8, "rest_intervals_s": [[0, 5], [12, 22]],
            "performer": "P1", "labeled_by": "P2"}
    return {**base, **kw}


def problems(lab_, duration=10.0, labels=None):
    return v.label_problems("x", lab_, labels or {"T": good_teach()}, duration)


def test_valid_labels_have_no_problems():
    assert problems(good_teach()) == []
    assert problems(good_practice(), duration=30.0) == []
    assert problems(good_teach(group="unsupported", exercise_id=None, movement="jumping_jacks", side=None,
                               expect="unsupported")) == []
    assert problems(good_teach(group="failure", expect="not_agreed", reps=0, last_rep_end_s=None)) == []


@pytest.mark.parametrize("change,needle", [
    ({"role": "demo"}, "role must be"),
    ({"performer": "Kiana"}, "anonymous code"),
    ({"labeled_by": None}, "labeled_by must be"),
    ({"labeled_by": "P1"}, "labeled_by is the performer"),
    ({"group": "other"}, "group must be"),
    ({"expect": "ok"}, "expect must be"),
    ({"expect": "unsupported"}, "does not fit group"),
    ({"view": "top"}, "view must be"),
    ({"side": "both"}, "side must be"),
    ({"framing_fault": "no"}, "framing_fault"),
    ({"exercise_id": "bicep_curl"}, "not a KineEdge exercise"),
    ({"view": "side"}, "expect agreed needs"),
    ({"movement": ""}, "movement missing"),
    ({"reps": -1}, "reps must be"),
    ({"reps": 2.5}, "reps must be"),
    ({"reps": 0, "last_rep_end_s": None}, "at least one completed repetition"),
    ({"announce_reps": 4}, "announce_reps"),
    ({"last_rep_end_s": None}, "last_rep_end_s missing"),
    ({"last_rep_end_s": 11.0}, "outside the clip"),
    ({"last_rep_end_s": 0}, "outside the clip"),
])
def test_teach_label_problems_are_found(change, needle):
    assert any(needle in p for p in problems(good_teach(**change))), problems(good_teach(**change))


def test_unsupported_movement_with_an_exercise_id_is_rejected():
    assert any("exercise_id null" in p for p in problems(good_teach(group="unsupported", expect="unsupported")))


def test_no_rep_clip_must_not_have_a_last_rep_time():
    lab_ = good_teach(group="failure", expect="not_agreed", reps=0, last_rep_end_s=3.0)
    assert any("must be null" in p for p in problems(lab_))


@pytest.mark.parametrize("change,needle", [
    ({"rest_intervals_s": []}, "rest_intervals_s missing"),
    ({"rest_intervals_s": [[0, 5, 6]]}, "must be [start_s, end_s]"),
    ({"rest_intervals_s": [[5, 3]]}, "0 <= start < end"),
    ({"rest_intervals_s": [[0, 1]]}, "shorter than"),
    ({"rest_intervals_s": [[0, 5], [4, 10]]}, "overlaps"),
    ({"rest_intervals_s": [[12, 20], [0, 5]]}, "overlaps"),
    ({"rest_intervals_s": [[0, 5], [25, 40]]}, "after the clip"),
    ({"reps": 0}, "reps must be"),
    ({"teach_clip": "missing"}, "is not in labels.json"),
    ({"performer": "P3"}, "same performer"),
])
def test_practice_label_problems_are_found(change, needle):
    ps = problems(good_practice(**change), duration=30.0)
    assert any(needle in p for p in ps), ps


def test_practice_needs_a_supported_teach_clip():
    ps = problems(good_practice(), 30.0, {"T": good_teach(group="unsupported", exercise_id=None, expect="unsupported")})
    assert any("supported teach clip" in p for p in ps)


def test_template_is_complete_and_consistent():
    clips = v.template_clips()
    teach = {k: c for k, c in clips.items() if c["role"] == "teach"}
    assert all(c["expect"] in v.EXPECT and c["expect"] in v.GROUP_EXPECT[c["group"]] for c in teach.values())
    assert all(c["teach_clip"] in teach for c in clips.values() if c["role"] == "practice")
    assert sum(c.get("movement") == "jumping_jacks" for c in teach.values()) >= 2
    assert {c["group"] for c in teach.values()} == {"supported", "unsupported", "failure"}
    assert {k for k in clips if k.startswith("S")} == {"S1_arm_left_1rep.mp4", "S2_jumping_jacks_3rep.mp4", "S3_squat_left_1rep.mp4"}
    assert all("performer" in c and "labeled_by" in c for c in clips.values())
    assert [k for k, c in clips.items() if not c.get("required", True)] == ["U4_commons_jumping_jacks"]
    # once the fill-in fields are filled, the template itself is valid
    filled = copy.deepcopy(clips)
    for k, c in filled.items():
        c.update(performer=c["performer"] or "P1", labeled_by="P2")
        if c["role"] == "teach" and c["reps"] > 0:
            c["last_rep_end_s"] = 5.0
        if c["role"] == "practice":
            c["rest_intervals_s"] = [[0, 5], [15, 25]]
    for k, c in filled.items():
        if k.startswith("U4"):
            continue
        assert v.label_problems(k, c, filled, 40.0) == [], (k, v.label_problems(k, c, filled, 40.0))


# --- regression: partial sets cannot be presented as complete --------------------------------------------------

def full_labels():
    labels = copy.deepcopy(v.template_clips())
    for k, c in labels.items():
        c.update(performer="P2" if "person2" in k else "P1", labeled_by="P3")
    return {k: c for k, c in labels.items() if c.get("required", True)}


def test_only_the_full_preregistered_run_is_complete():
    assert v.completeness("all", True, None, 2, full_labels(), None)["complete"]
    smoke = {k: c for k, c in full_labels().items() if k.startswith("S")}
    for comp in (v.completeness("understand", True, ["S1_arm_left_1rep.mp4"], 3, smoke, None),
                 v.completeness("all", True, None, 2, smoke, None),
                 v.completeness("all", True, None, 1, full_labels(), None),
                 v.completeness("all", False, None, 2, full_labels(), None),
                 v.completeness("all", True, None, 2, full_labels(), {"stage": "e2e", "reason": "x"})):
        assert not comp["complete"] and comp["reasons"]
    assert "17 of 19 required recordings missing" not in v.completeness("all", True, None, 2, smoke, None)["reasons"][0]
    assert "16 of 19 required recordings missing" in v.completeness("all", True, None, 2, smoke, None)["reasons"][0]


def test_changing_a_preregistered_label_makes_the_run_partial():
    labels = full_labels()
    labels["S2_jumping_jacks_3rep.mp4"]["expect"] = "agreed"  # e.g. "fixing" a label after seeing the result
    comp = v.completeness("all", True, None, 2, labels, None)
    assert not comp["complete"] and "S2_jumping_jacks_3rep.mp4.expect" in comp["reasons"][0]


def test_one_performer_is_noted():
    labels = {k: {**c, "performer": "P1"} for k, c in full_labels().items()}
    assert v.completeness("all", True, None, 2, labels, None)["notes"]


def test_partial_runs_are_labelled_in_report_and_acceptance():
    comp = v.completeness("understand", True, ["S1_arm_left_1rep.mp4"], 3, {}, None)
    out = outcome(completeness=comp, understand=[row("S1", "supported", ARM_OK)])
    acc = v.acceptance(out)
    assert acc[0]["id"] == "V0" and acc[0]["result"] == "PARTIAL"
    assert v.banner(out).startswith("PARTIAL RUN — NOT A v1 VALIDATION RESULT")


# --- regression: vision probe --------------------------------------------------------------------------------

def fake_http(replies):
    calls = []

    def http(url, payload=None, timeout=60.0):
        calls.append(payload)
        return {"choices": [{"message": {"content": replies[len(calls) - 1]}}]}
    return http, calls


def test_vision_probe_needs_every_exact_colour(monkeypatch):
    from kineedge import vlm
    expected = [p[0] for p in v.PROBES]
    assert len(set(expected)) == len(expected) >= 3 and len({p[1] for p in v.PROBES}) == len(v.PROBES)
    http, calls = fake_http([w.capitalize() + "." for w in expected])
    monkeypatch.setattr(vlm, "_http", http)
    out = v.vision_probe("m", "http://127.0.0.1:9/v1")
    assert out["ok"] and out["correct"] == len(expected) and len(calls) == len(expected)
    images = [c["messages"][0]["content"][1]["image_url"]["url"] for c in calls]
    assert len(set(images)) == len(images)  # every probe sends a different picture
    for replies in (["red"] * len(expected),                           # always the same word
                    ["red", "green", "blue", "dark grey"],              # one wrong colour
                    ["red", "green", "blue and black", "black"],        # not exactly one word
                    ["The shape is red", "green", "blue", "black"]):    # extra words
        monkeypatch.setattr(vlm, "_http", fake_http(replies)[0])
        assert not v.vision_probe("m", "http://127.0.0.1:9/v1")["ok"], replies


# --- regression: aborts and failures in console, exit status and saved reports ---------------------------------

def args(command, tmp_path, rec=None, **kw):
    argv = [command, "--out", str(tmp_path / "out"), "--recordings", str(rec or tmp_path)]
    for k, val in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(val)]
    return argv


def test_failed_check_aborts_with_exit_2_and_a_saved_report(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(v, "check", lambda: {"ok": False, "code": "server_not_running", "message": "x", "steps": []})
    with pytest.raises(SystemExit) as e:
        v.main(args("understand", tmp_path))
    assert e.value.code == 2
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    md = (tmp_path / "out" / "summary.md").read_text()
    assert res["aborted"]["stage"] == "check" and res["exit_status"] == 2 and "ABORTED" in md
    assert "ABORTED" in capsys.readouterr().out


def test_missing_labels_abort_with_exit_2(monkeypatch, tmp_path):
    monkeypatch.setattr(v, "check", lambda: {"ok": True, "vision_probe": {"correct": 4, "n": 4}, "schema_probe": {"ok": True}})
    with pytest.raises(SystemExit) as e:
        v.main(args("understand", tmp_path))
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    assert e.value.code == 2 and res["aborted"]["stage"] == "labels" and "labels.json" in res["aborted"]["reason"]


def test_a_crashing_stage_is_reported_as_aborted(monkeypatch, tmp_path):
    (tmp_path / "S1.mp4").write_bytes(b"")
    (tmp_path / "labels.json").write_text(json.dumps({"clips": {"S1.mp4": good_teach()}}))
    monkeypatch.setattr(v, "labels_report", lambda labels, quiet=False: {k: [] for k in labels})

    def boom(labels, rows):
        rows.append(adaptive_row([120] * 8, [121] * 8))  # the first clip finished
        raise RuntimeError("pose model missing")
    monkeypatch.setattr(v, "adaptive_all", boom)
    with pytest.raises(SystemExit) as e:
        v.main(args("adaptive", tmp_path))
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    assert e.value.code == 2 and res["aborted"]["stage"] == "adaptive" and "pose model missing" in res["aborted"]["reason"]
    assert [r["clip"] for r in res["adaptive"]] == ["P1"]  # what ran before the crash is kept
    assert any(a["id"] == "RUN" and a["result"] == "ABORTED" for a in res["acceptance"])


def test_invalid_labels_stop_the_run_before_any_evaluation(monkeypatch, tmp_path):
    (tmp_path / "S1.mp4").write_bytes(b"")
    (tmp_path / "labels.json").write_text(json.dumps({"clips": {"S1.mp4": good_teach(labeled_by="P1")}}))
    monkeypatch.setattr(v, "clip_info", lambda p: {"decodes": True, "size": "1x1", "fps": 30.0, "duration_s": 10.0})
    monkeypatch.setattr(v, "adaptive_all", lambda labels, rows: pytest.fail("must not run"))
    with pytest.raises(SystemExit) as e:
        v.main(args("adaptive", tmp_path))
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    assert e.value.code == 2 and res["aborted"]["stage"] == "labels"
    assert "labeled_by is the performer" in (tmp_path / "out" / "summary.md").read_text()


def test_labels_command_exit_status(monkeypatch, tmp_path, capsys):
    (tmp_path / "S1.mp4").write_bytes(b"")
    monkeypatch.setattr(v, "clip_info", lambda p: {"decodes": True, "size": "1x1", "fps": 30.0, "duration_s": 10.0})
    (tmp_path / "labels.json").write_text(json.dumps({"clips": {"S1.mp4": good_teach()}}))
    with pytest.raises(SystemExit) as e:
        v.main(["labels", "--recordings", str(tmp_path)])
    assert e.value.code == 0 and "PARTIAL" in capsys.readouterr().out  # valid, but not the full set
    (tmp_path / "labels.json").write_text(json.dumps({"clips": {"S1.mp4": good_teach(reps=-1)}}))
    with pytest.raises(SystemExit) as e:
        v.main(["labels", "--recordings", str(tmp_path)])
    assert e.value.code == 1
    with pytest.raises(SystemExit) as e:
        v.main(["labels", "--recordings", str(tmp_path / "nowhere")])
    assert e.value.code == 2


def test_failed_criterion_gives_exit_1():
    out = outcome(understand=[row("S2_jj", "unsupported", UNSAFE_AGREE)])
    assert v.exit_code({**out, "acceptance": v.acceptance(out)}) == 1
    ok = outcome(understand=[row("S1", "supported", ARM_OK), row("S2_jj", "unsupported", SAFE_REJECT)])
    assert v.exit_code({**ok, "acceptance": v.acceptance(ok)}) == 0


def test_missing_recordings_are_reported_not_invented(tmp_path):
    (tmp_path / "labels.json").write_text(v.TEMPLATE.read_text())
    with pytest.raises(v.LabelsError, match="does not exist"):
        v.load_labels(tmp_path)


def test_check_reports_recovery_steps_when_qwen_is_unreachable(monkeypatch, capsys):
    import dataclasses

    from kineedge import config
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, vlm_url="http://127.0.0.1:9/v1"))
    out = v.check()
    assert not out["ok"] and out["code"] == "server_not_running" and "lms server start" in out["steps"]
