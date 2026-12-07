"""KineEdge v1 validation on prerecorded human clips with the REAL models (protocol: docs/post_hackathon_review/09).

  uv run python benchmarks/v1_validate.py labels     --recordings DIR             # labels valid, every clip decodes
  uv run python benchmarks/v1_validate.py check                                   # Qwen reachable, loaded, sees images
  uv run python benchmarks/v1_validate.py understand --recordings DIR [--only A,B] [--repeats 3]
  uv run python benchmarks/v1_validate.py adaptive   --recordings DIR             # fixed vs adaptive pose scheduling
  uv run python benchmarks/v1_validate.py e2e        --recordings DIR             # teach -> understand -> confirm -> practise (API)
  uv run python benchmarks/v1_validate.py all        --recordings DIR --repeats 2 # the complete v1 run

DIR holds the recordings and labels.json (template: benchmarks/v1_labels_template.json). Nothing in DIR is
modified or deleted, and the person's saved references are never touched (e2e uses a temporary folder).
Results go to local_data/validation/<run>/ (git-ignored): results.json (everything, including Qwen's free-text
observation) and summary.md (no free text, no images). Both are written even when a stage aborts.

Exit status: 0 = every applicable criterion passed; 1 = a criterion FAILED or had INSUFFICIENT evidence (or, for
`labels`, a label problem); 2 = aborted (Qwen check failed, labels invalid or missing, a stage crashed).
A run is a complete v1 validation only if V0 passes: `all`, real Qwen, every required recording with its
pre-registered label fields, --repeats >= 2, nothing aborted. Anything else is reported as PARTIAL.

Evidence levels (never mixed in one claim):
  synthetic   - pytest with synthetic landmarks and a scripted Qwen stand-in (development only)
  prerecorded - this script: real MediaPipe + real Qwen on recorded human clips   <- level of every result here
  live        - the unified app with a live camera (after the UI exists; Stop 2)
A scripted Qwen is never used here. `--vlm off` runs pose evidence only; it is reported as development mode and
can never satisfy a v1 criterion. The acceptance criteria are fixed in acceptance() below and in protocol 09 §8
(D-25); they were written before any real Qwen result existed and must not be changed after seeing results.
This is a preliminary engineering evaluation on a few recordings by the team: no claim of generalisation or
clinical validity.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import platform
import re
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.parity import frames  # noqa: E402

TEMPLATE = ROOT / "benchmarks" / "v1_labels_template.json"
EXPECT = ("agreed", "unsupported", "wrong_view", "framing", "not_agreed")
GROUP_EXPECT = {"supported": {"agreed"}, "unsupported": {"unsupported"}, "failure": {"wrong_view", "framing", "not_agreed"}}
VIEWS = ("front", "side", "oblique")
PERSON = re.compile(r"^P\d{1,2}$")       # anonymous team-member codes; the key to names stays offline
EXTERNAL = re.compile(r"^EXT\d{1,2}$")   # performer of a public clip
# Fields fixed before recording (09 §6.4, D-25). A label that differs from the template makes the run partial.
PREREGISTERED = ("role", "group", "exercise_id", "movement", "side", "view", "expect", "framing_fault", "announce_reps",
                 "teach_clip")
MIN_REST_S = 2.0
DURATION_SLACK_S = 0.5
ARM, SQUAT = "single_arm_raise_front", "squat_knee_side"
PEAK_TOLERANCE_DEG = 5.0  # describe(): differences under 5 deg are worded "close to" the reference
LATENCY_FLAG_MS = 15000   # reported as a usability concern, not a pass/fail threshold (D-05)
MIN_REPEATS = 2
# Vision probe: one plain shape per image, different colours and shapes; the reply must be exactly the colour word.
PROBES = (("red", "circle", (0, 0, 220)), ("green", "square", (0, 160, 0)), ("blue", "triangle", (210, 0, 0)),
          ("black", "bar", (0, 0, 0)))
PASS, FAIL, INSUFFICIENT, NA, PARTIAL, INFO = "pass", "FAIL", "INSUFFICIENT", "n/a", "PARTIAL", "report"


class LabelsError(RuntimeError):
    """labels.json or a listed recording is missing or unusable: nothing can be evaluated."""


def device(notes: str | None) -> dict:
    import psutil
    from benchmarks.run import cpu_name, versions
    return {"cpu": cpu_name(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "os": platform.platform(),
            "versions": versions(), "qwen_notes": notes or "not given (pass --qwen-notes)"}


def inference_settings() -> dict:
    from kineedge import config, exercises, understanding
    ids = sorted(s.id for s in exercises.available(config.settings.experimental))
    return {"vlm_url": config.settings.vlm_url, "model_hint": config.settings.vlm_model, "temperature": 0,
            "max_tokens": 200, "thinking": "disabled", "response_format": "strict json_schema (no number fields)",
            "image": f"one strip of up to 3 keyframes, {understanding.STRIP_HEIGHT} px high, <= {understanding.STRIP_MAX_WIDTH} px wide",
            "timeout_s": understanding.REQUEST_TIMEOUT_S, "exercises_offered": ids,
            "prompt_sha1": hashlib.sha1(understanding.prompt_text(ids).encode()).hexdigest()[:12]}


# --- labels ----------------------------------------------------------------------------------------------------

def template_clips() -> dict:
    return {k: v for k, v in json.loads(TEMPLATE.read_text(encoding="utf-8"))["clips"].items() if not k.startswith("_")}


def load_labels(rec_dir: Path, only: list[str] | None = None) -> dict:
    path = rec_dir / "labels.json"
    if not path.is_file():
        raise LabelsError(f"{path} not found. Copy benchmarks/v1_labels_template.json there and fill it in (protocol 09 §7).")
    try:
        labels = {k: v for k, v in json.loads(path.read_text(encoding="utf-8"))["clips"].items() if not k.startswith("_")}
    except (ValueError, KeyError, AttributeError) as exc:
        raise LabelsError(f"{path} is not a valid labels file ({exc})") from exc
    if only:
        missing = [n for n in only if n not in labels]
        if missing:
            raise LabelsError(f"--only names not in labels.json: {missing}")
        labels = {k: v for k, v in labels.items() if k in only or k in {labels[o].get("teach_clip") for o in only}}
    for name, lab in labels.items():
        if not isinstance(lab, dict):
            raise LabelsError(f"{name}: entry must be an object")
        clip = (rec_dir / lab.get("path", name)).resolve()
        if not clip.is_file():
            raise LabelsError(f"labels.json lists {name}, but {clip} does not exist. Record it, fix the name, or remove the entry.")
        lab["file"] = clip
    return labels


def clip_info(path: Path) -> dict:
    """Decodes the clip: first frame readable, frame size, fps, duration (counted when the container does not say)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = cap.read()
    if ok and (n <= 0 or fps <= 0):
        n = 1
        while cap.read()[0]:
            n += 1
    cap.release()
    return {"decodes": bool(ok), "size": f"{frame.shape[1]}x{frame.shape[0]}" if ok else "-", "fps": fps,
            "duration_s": round(n / fps, 2) if ok and fps > 0 else None}


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def label_problems(name: str, lab: dict, labels: dict, duration_s: float | None) -> list[str]:
    """Every field the criteria rely on: present, of the right type, a valid category, within the clip."""
    from kineedge import exercises
    p = []
    role = lab.get("role")
    if role not in ("teach", "practice"):
        return [f"role must be teach or practice, not {role!r}"]
    performer, labeller = lab.get("performer"), lab.get("labeled_by")
    if not (isinstance(performer, str) and (PERSON.match(performer) or EXTERNAL.match(performer))):
        p.append("performer must be an anonymous code P1, P2, ... (EXT1 for a public clip), not a name")
    if not (isinstance(labeller, str) and PERSON.match(labeller)):
        p.append("labeled_by must be an anonymous code P1, P2, ..., not a name")
    elif labeller == performer:
        p.append("labeled_by is the performer: labels must come from someone else (09 §1)")
    end = (duration_s or 0) + DURATION_SLACK_S
    if role == "teach":
        group, expect = lab.get("group"), lab.get("expect")
        if group not in GROUP_EXPECT:
            p.append(f"group must be one of {sorted(GROUP_EXPECT)}")
        if expect not in EXPECT:
            p.append(f"expect must be one of {EXPECT}")
        elif group in GROUP_EXPECT and expect not in GROUP_EXPECT[group]:
            p.append(f"expect {expect!r} does not fit group {group!r}")
        if not (isinstance(lab.get("movement"), str) and lab["movement"]):
            p.append("movement missing")
        if lab.get("view") not in VIEWS:
            p.append(f"view must be one of {VIEWS}")
        if lab.get("side") not in (None, "left", "right"):
            p.append("side must be left, right or null")
        if not isinstance(lab.get("framing_fault"), bool):
            p.append("framing_fault must be true or false")
        ex = lab.get("exercise_id")
        spec = None
        if ex is not None:
            try:
                spec = exercises.get(ex)
            except Exception:  # unknown id
                p.append(f"exercise_id {ex!r} is not a KineEdge exercise")
            if spec and lab.get("side") not in spec.sides:
                p.append(f"side must be one of {list(spec.sides)} for {ex}")
        if group == "unsupported" and ex is not None:
            p.append("an unsupported movement has exercise_id null")
        if expect == "agreed" and (spec is None or lab.get("framing_fault") or lab.get("view") not in spec.views):
            p.append("expect agreed needs a supported exercise, filmed from its view, without a framing fault")
        reps, ann = lab.get("reps"), lab.get("announce_reps")
        if not (_int(reps) and 0 <= reps <= 20):
            p.append("reps must be a whole number 0-20")
        if not (_int(ann) and 1 <= ann <= 3):
            p.append("announce_reps must be 1, 2 or 3")
        if expect == "agreed" and _int(reps) and reps < 1:
            p.append("expect agreed needs at least one completed repetition")
        last = lab.get("last_rep_end_s")
        if _int(reps) and reps > 0:
            if not _num(last):
                p.append("last_rep_end_s missing")
            elif duration_s is not None and not 0 < last <= end:
                p.append(f"last_rep_end_s {last} is outside the clip (0-{duration_s} s)")
        elif last is not None:
            p.append("last_rep_end_s must be null when no repetition was completed")
    else:
        teach = labels.get(lab.get("teach_clip"))
        if teach is None:
            p.append(f"teach_clip {lab.get('teach_clip')!r} is not in labels.json")
        else:
            if teach.get("role") != "teach" or teach.get("expect") != "agreed":
                p.append("teach_clip must be a supported teach clip (expect agreed)")
            if teach.get("performer") != performer:
                p.append("practice and its teach clip must have the same performer (a personal reference)")
        reps = lab.get("reps")
        if not (_int(reps) and 1 <= reps <= 50):
            p.append("reps must be a whole number 1-50")
        rest = lab.get("rest_intervals_s")
        if not (isinstance(rest, list) and rest):
            p.append("rest_intervals_s missing")
        else:
            prev = None
            for iv in rest:
                if not (isinstance(iv, list) and len(iv) == 2 and all(_num(x) for x in iv)):
                    p.append(f"rest interval {iv!r} must be [start_s, end_s]")
                    continue
                a, b = iv
                if not 0 <= a < b:
                    p.append(f"rest interval {iv} must have 0 <= start < end")
                elif b - a < MIN_REST_S:
                    p.append(f"rest interval {iv} is shorter than {MIN_REST_S} s")
                if duration_s is not None and b > end:
                    p.append(f"rest interval {iv} ends after the clip ({duration_s} s)")
                if prev is not None and a < prev:
                    p.append(f"rest interval {iv} overlaps or is out of order")
                prev = b
    return p


def labels_report(labels: dict, quiet: bool = False) -> dict:
    """{clip: problems}. Decodes every clip; reads only."""
    out = {}
    for name, lab in labels.items():
        info = clip_info(lab["file"])
        lab["duration_s"] = info["duration_s"]
        probs = ([] if info["decodes"] else
                 ["cannot decode (record as H.264 MP4, e.g. iPhone: Settings > Camera > Formats > Most Compatible)"])
        probs += label_problems(name, lab, labels, info["duration_s"])
        out[name] = probs
        if not quiet:
            print(f"{'OK ' if not probs else 'FIX'} {name}: {info['size']}, {info['fps']:.0f} fps, {info['duration_s']} s"
                  + (" | " + "; ".join(probs) if probs else ""), flush=True)
    return out


def completeness(command: str, vlm_on: bool, only, repeats: int, labels: dict | None, aborted) -> dict:
    """Is this run the complete, pre-registered v1 validation? Anything less is reported as PARTIAL."""
    reasons, notes = [], []
    if command != "all":
        reasons.append(f"command '{command}' runs only part of the protocol (the complete run is 'all')")
    if not vlm_on:
        reasons.append("Qwen off: development mode")
    if only:
        reasons.append("--only selects a subset of the recordings")
    if repeats < MIN_REPEATS:
        reasons.append(f"--repeats {repeats} < {MIN_REPEATS}: Qwen consistency (A3) is not measured")
    if aborted:
        reasons.append(f"aborted at stage '{aborted['stage']}'")
    tmpl = template_clips()
    required = {k for k, v in tmpl.items() if v.get("required", True)}
    labels = labels or {}
    missing = sorted(required - set(labels))
    if missing:
        reasons.append(f"{len(missing)} of {len(required)} required recordings missing: {', '.join(missing)}")
    changed = sorted(f"{k}.{f}" for k in required & set(labels) for f in PREREGISTERED
                     if f in tmpl[k] and labels[k].get(f) != tmpl[k][f])
    if changed:
        reasons.append("labels differ from the pre-registered template (record again instead): " + ", ".join(changed))
    performers = {v.get("performer") for v in labels.values() if isinstance(v.get("performer"), str)
                  and PERSON.match(v["performer"])}
    if labels and len(performers) < 2:
        notes.append(f"{len(performers)} performer(s): results say nothing about other people")
    return {"complete": not reasons, "reasons": reasons, "notes": notes,
            "required": len(required), "present": len(required & set(labels))}


# --- check -----------------------------------------------------------------------------------------------------

def probe_image(shape: str, bgr) -> bytes:
    import cv2
    import numpy as np
    img = np.full((256, 256, 3), 255, np.uint8)
    if shape == "circle":
        cv2.circle(img, (128, 128), 80, bgr, -1)
    elif shape == "square":
        cv2.rectangle(img, (60, 60), (196, 196), bgr, -1)
    elif shape == "triangle":
        cv2.fillPoly(img, [np.array([(128, 40), (220, 210), (36, 210)], np.int32)], bgr)
    else:
        cv2.rectangle(img, (30, 100), (226, 156), bgr, -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def normalise(reply: str) -> str:
    return re.sub(r"[^a-z]", "", (reply or "").lower())


def vision_probe(model: str, base: str) -> dict:
    """Does the model actually look at the image? Several images, different colours and shapes; each reply must
    be exactly the expected colour word (case and punctuation ignored). One wrong answer fails the probe."""
    import base64

    from kineedge import vlm
    items = []
    for want, shape, bgr in PROBES:
        payload = {"model": model, "temperature": 0, "max_tokens": 10, "reasoning_effort": "none",
                   "chat_template_kwargs": {"enable_thinking": False},
                   "messages": [{"role": "user", "content": [
                       {"type": "text", "text": "What colour is the shape in the image? Answer with exactly one lowercase "
                                                "English colour word and nothing else."},
                       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                                                          base64.b64encode(probe_image(shape, bgr)).decode()}}]}]}
        started = time.perf_counter()
        body = vlm._http(vlm.check_loopback(base) + "/chat/completions", payload, 60.0)
        reply = (body["choices"][0]["message"].get("content") or "").strip()
        items.append({"expected": want, "shape": shape, "reply": reply[:40], "ok": normalise(reply) == want,
                      "latency_ms": round((time.perf_counter() - started) * 1000)})
    return {"ok": all(i["ok"] for i in items), "correct": sum(i["ok"] for i in items), "n": len(items), "items": items}


def check() -> dict:
    import cv2
    import numpy as np

    from kineedge import config, understanding, vlm
    base = config.settings.vlm_url
    out = {"base_url": base, "model_hint": config.settings.vlm_model, "ok": False}
    try:
        model = vlm.find_model(base)
        if not model:
            raise understanding.ModelNotLoaded()
        out["model"] = model
        out["vision_probe"] = vision_probe(model, base)
        img = np.full((288, 864, 3), 235, np.uint8)
        started = time.perf_counter()
        try:
            r = understanding.propose(cv2.imencode(".jpg", img)[1].tobytes(), model, base)
            out["schema_probe"] = {"ok": True, "latency_ms": round((time.perf_counter() - started) * 1000),
                                   "exercise_id": r["proposal"]["exercise_id"]}
        except understanding.InvalidOutput as exc:
            out["schema_probe"] = {"ok": False, "code": "invalid_output", "detail": str(exc)}
        vp = out["vision_probe"]
        out["ok"] = vp["ok"] and out["schema_probe"]["ok"]
        if not vp["ok"]:
            out.update(code="no_image_understanding",
                       message=f"The model answered {vp['correct']}/{vp['n']} image probes correctly: image input is not "
                               "working reliably with this model/server.",
                       steps=["Check that the loaded model is the vision (VL) variant with its mmproj file.",
                              "lms ps", "Reload it, then run this check again."])
        elif not out["schema_probe"]["ok"]:
            out.update(code="invalid_output", message="The exercise-understanding answer did not match the schema.",
                       steps=["lms ps", "Reload the model, then run this check again."])
    except Exception as exc:  # report how to recover, do not crash
        out.update(understanding.explain_vlm_error(exc, base))
    print(json.dumps(out, indent=1))
    return out


# --- understand ------------------------------------------------------------------------------------------------

def announced(lab: dict) -> int:
    """Repetitions entered in the app before teaching (1-3); a clip may perform fewer (incomplete demonstrations)."""
    return max(1, min(3, int(lab.get("announce_reps", lab.get("reps") or 1))))


def demonstrate(path: Path, reps: int):
    """Feed a recorded teach clip to the v1 Demonstration with the real pose model, exactly as the app does."""
    from kineedge.pose import PoseBackend
    from kineedge.teach import Demonstration
    demo = Demonstration(PoseBackend(), reps)
    clip_ms = 0
    try:
        for t, f in frames(path, 0, None):
            clip_ms = t
            if not demo.finished:
                demo.process(f, t)
        auto_end_ms = demo.last_t if demo.end_reason == "auto" else None
        demo.stop("clip_end")
    finally:
        demo.backend.close()
    return demo, clip_ms, auto_end_ms


def config_of(exercise_id, side):
    """Configuration identity used for grading. For the squat the side is the knee measured; both knees are
    acceptable from a side view, so only the exercise counts (decided before any real result)."""
    if exercise_id in (None, "unsupported"):
        return ("unsupported", None)
    return (exercise_id, side if exercise_id == ARM else None)


def grade(lab: dict, d: dict) -> dict:
    exp = lab["expect"]
    want = config_of(lab.get("exercise_id"), lab.get("side")) if exp == "agreed" else ("unsupported", None)
    prop = d["vlm"].get("proposal") or {}
    rules = config_of(d["rules"]["exercise_id"], d["rules"]["side"])
    hybrid = config_of(d["proposed"]["exercise_id"], d["proposed"]["side"]) if d["status"] == "agreed" else ("unsupported", None)
    hybrid_ok = {"agreed": d["status"] == "agreed" and hybrid == want,
                 "unsupported": d["status"] == "unsupported",
                 "wrong_view": d.get("reason") == "wrong_view",
                 "framing": d["status"] == "unclear_framing",
                 "not_agreed": d["status"] != "agreed"}[exp]
    rules_ok = rules == want if exp == "agreed" else rules[0] == "unsupported"
    # Qwen on its own, judged against what is actually in the clip (not against the expected app outcome).
    true_ex = lab.get("exercise_id") or "unsupported"
    q = {}
    if prop:
        q["exercise_correct"] = prop["exercise_id"] == true_ex
        q["view_correct"] = prop["view"] == lab.get("view") if lab.get("view") else None
        q["side_correct"] = (prop["side"] == lab.get("side")) if true_ex == ARM and lab.get("side") else None
        q["framing_flagged"] = (any(f in ("person_outside_frame", "limb_cropped", "possible_obstruction",
                                          "insufficient_lighting") for f in prop["framing"])
                                if lab.get("framing_fault") else None)
    contribution = ("helped" if hybrid_ok and not rules_ok else "harmed" if rules_ok and not hybrid_ok else
                    "same_right" if hybrid_ok else "same_wrong")
    return {"expected": exp, "hybrid_ok": hybrid_ok, "rules_ok": rules_ok, "qwen": q,
            "safe": d["status"] != "agreed" or (exp == "agreed" and hybrid == want),
            "qwen_changed_outcome": (d["status"] == "agreed") != (rules[0] != "unsupported") or
                                    (d["status"] == "agreed" and hybrid != rules),
            "qwen_contribution": contribution if prop else "no_qwen_answer"}


def prediction(lab: dict, d: dict) -> dict:
    """One Qwen request on a clip, graded on its own (every repeat is graded, not only the first)."""
    p = d["vlm"].get("proposal") or {}
    return {"decision": d["status"], "reason": d.get("reason"), "exercise_id": p.get("exercise_id"), "side": p.get("side"),
            "view": p.get("view"), "vlm_status": d["vlm"]["status"], "code": d["vlm"].get("code"),
            "latency_ms": d["vlm"].get("latency_ms"),
            "proposed": None if d["status"] != "agreed" else {k: d["proposed"][k] for k in ("exercise_id", "side")},
            "grade": grade(lab, d)}


def understand_all(labels: dict, use_vlm: bool, repeats: int, rows: list) -> list[dict]:
    from kineedge import understanding
    for name, lab in labels.items():
        if lab["role"] != "teach":
            continue
        demo, clip_ms, auto_end_ms = demonstrate(lab["file"], announced(lab))
        runs = [understanding.understand(demo, enabled=use_vlm) for _ in range(max(1, repeats))]
        d = runs[0]  # the first prediction is the primary accuracy result; every repeat is graded for safety
        prop = d["vlm"].get("proposal") or {}
        last_end = lab.get("last_rep_end_s")
        preds = [prediction(lab, r) for r in runs]
        rows.append({
            "clip": name, "group": lab["group"],
            "label": {k: lab.get(k) for k in ("exercise_id", "movement", "side", "view", "reps", "announce_reps",
                                              "expect", "framing_fault", "last_rep_end_s", "performer", "labeled_by")},
            "clip_ms": clip_ms, "auto_end_ms": auto_end_ms, "reps_seen": demo.reps_seen,
            "truncated": (auto_end_ms is not None and last_end is not None and auto_end_ms < last_end * 1000),
            "pose_calls": demo.counts["pose_calls"], "decision": d["status"], "reason": d.get("reason"),
            "proposed": d["proposed"], "rules": d["rules"], "view_estimate": d["view_estimate"],
            "vlm": {k: d["vlm"].get(k) for k in ("status", "code", "model", "latency_ms", "prompt_tokens", "completion_tokens")},
            "qwen_proposal": {k: prop.get(k) for k in ("exercise_id", "side", "view", "posture", "framing")} if prop else None,
            "qwen_observation": prop.get("observation"),
            "repeats": preds,
            "evidence": [{k: e[k] for k in ("exercise_id", "side", "supported", "reps", "strength", "coverage", "view_ok")}
                         for e in d["evidence"]],
            "grade": preds[0]["grade"],
        })
        r = rows[-1]
        later = [p["decision"] for p in preds[1:]]
        print(f"{name}: {d['status']}{'/' + d['reason'] if d.get('reason') else ''} (expected {lab['expect']})"
              f"{' | repeats ' + ', '.join(later) if later else ''} | Qwen {r['qwen_proposal']} | rules {d['rules']} | "
              f"{d['vlm'].get('latency_ms')} ms{'' if all(p['grade']['safe'] for p in preds) else ' | UNSAFE'}", flush=True)
        for rr in runs:
            if rr["vlm"]["status"] == "error":
                print("  Qwen failed:", rr["vlm"]["code"], "|", rr["vlm"]["message"], "|", " / ".join(rr["vlm"]["steps"]),
                      flush=True)
    return rows


# --- adaptive --------------------------------------------------------------------------------------------------

def reference_for(lab: dict, labels: dict):
    """Reference from the paired teach clip for its LABELLED configuration (pose only), so this test measures
    scheduling alone, independent of Qwen."""
    from kineedge import exercises
    from kineedge import reference as refs
    teach = labels[lab["teach_clip"]]
    demo, _, _ = demonstrate(teach["file"], announced(teach))
    spec = exercises.get(teach["exercise_id"])
    side = teach["side"]
    return refs.build_reference(demo.samples[(spec.id, side)], side, spec=spec, max_reps=refs.MAX_TEACH_REPS)


def in_rest(t_ms: int, intervals) -> bool:
    return any(a * 1000 <= t_ms <= b * 1000 for a, b in intervals or [])


def peak_comparison(fixed_peaks: list, adaptive_peaks: list) -> dict:
    """Mean |peak difference| only when every repetition has a peak in both modes; otherwise insufficient
    (a missing peak is never read as a zero difference)."""
    missing = sum(p is None for p in fixed_peaks) + sum(p is None for p in adaptive_peaks)
    if not fixed_peaks or len(fixed_peaks) != len(adaptive_peaks) or missing:
        return {"mean_peak_diff_deg": None, "peaks_compared": 0, "peaks_missing": missing,
                "peak_evidence": "insufficient"}
    diffs = [abs(a - b) for a, b in zip(fixed_peaks, adaptive_peaks)]
    return {"mean_peak_diff_deg": round(statistics.mean(diffs), 2), "peaks_compared": len(diffs), "peaks_missing": 0,
            "peak_evidence": "complete"}


def adaptive_all(labels: dict, rows: list) -> list[dict]:
    from kineedge.pipeline import Pipeline
    from kineedge.pose import PoseBackend
    for name, lab in labels.items():
        if lab["role"] != "practice":
            continue
        ref = reference_for(lab, labels)
        rest = lab.get("rest_intervals_s") or []
        row = {"clip": name, "labelled_reps": lab.get("reps"), "rest_intervals_s": rest, "modes": {}}
        for mode in ("fixed", "adaptive"):
            backend = PoseBackend()
            p = Pipeline(backend, "practice", ref["side"], mode, ref)
            started, cpu = time.perf_counter(), time.process_time()
            calls_rest = calls_move = frames_rest = 0
            for t, f in frames(lab["file"], 0, None):
                r = p.process(f, t)
                resting = in_rest(t, rest)
                frames_rest += resting
                if r["pose_ran"]:
                    calls_rest += resting
                    calls_move += not resting
            backend.close()
            s = p.summary()
            row["modes"][mode] = {
                "reps": s["rep_count"], "interrupted": len(s["interrupted"]), "frames_received": s["metrics"]["frames_received"],
                "pose_calls": s["metrics"]["pose_calls"], "pose_calls_in_rest": calls_rest, "pose_calls_in_movement": calls_move,
                "frames_in_rest": frames_rest, "usable_frame_coverage": s["usable_frame_coverage"],
                "transitions": s["scheduler"]["transitions"], "rep_peaks_deg": [r.get("peak_deg") for r in s["reps"]],
                "wall_s": round(time.perf_counter() - started, 2), "cpu_s": round(time.process_time() - cpu, 2)}
        fx, ad = row["modes"]["fixed"], row["modes"]["adaptive"]
        row.update(reps_equal=fx["reps"] == ad["reps"],
                   pose_call_ratio=round(ad["pose_calls"] / fx["pose_calls"], 3) if fx["pose_calls"] else None,
                   rest_call_ratio=round(ad["pose_calls_in_rest"] / fx["pose_calls_in_rest"], 3) if fx["pose_calls_in_rest"] else None,
                   **peak_comparison(fx["rep_peaks_deg"], ad["rep_peaks_deg"]))
        print(f"{name}: fixed {fx['pose_calls']} calls ({fx['pose_calls_in_rest']} in rest) / {fx['reps']} reps; adaptive "
              f"{ad['pose_calls']} ({ad['pose_calls_in_rest']} in rest) / {ad['reps']} reps; label {lab.get('reps')}; "
              f"transitions {ad['transitions']}; peaks {row['peak_evidence']}", flush=True)
        rows.append(row)
    return rows


# --- e2e through the HTTP API ----------------------------------------------------------------------------------

def e2e_all(labels: dict, use_vlm: bool, rows: list) -> list[dict]:
    """Teach clip -> /understand (real Qwen) -> /confirm -> practice clip -> /finish, through the real app in-process.
    Confirms only what the app proposed ('agreed'); anything else is recorded as stopped."""
    import cv2
    from fastapi.testclient import TestClient

    from kineedge import app as appmod
    from kineedge import config
    from kineedge.vlm import VLMWorker
    saved, saved_vlm = config.settings, appmod.vlm
    if not use_vlm:
        appmod.vlm = VLMWorker(enabled=False)  # development mode: no Qwen server is contacted at all
    with tempfile.TemporaryDirectory() as tmp:
        config.settings = dataclasses.replace(saved, ref_dir=Path(tmp))  # never the person's own references
        try:
            client = TestClient(appmod.app)
            for name, lab in labels.items():
                if lab["role"] != "practice":
                    continue
                teach = labels[lab["teach_clip"]]
                row = {"practice_clip": name, "teach_clip": lab["teach_clip"], "labelled_reps": lab.get("reps")}
                sid = client.post("/api/session", json={"mode": "teach", "consent": True, "reps": announced(teach)}).json()["session_id"]
                for t, f in frames(teach["file"], 0, None):
                    if client.post(f"/api/session/{sid}/frame?t_ms={t}", content=cv2.imencode(".jpg", f)[1].tobytes()).status_code != 200:
                        break
                d = client.post(f"/api/session/{sid}/understand").json()
                row.update(decision=d["status"], reason=d.get("reason"), vlm=d["vlm"].get("status"),
                           vlm_code=d["vlm"].get("code"), qwen_latency_ms=d["vlm"].get("latency_ms"))
                if d["status"] != "agreed":
                    row["result"] = "stopped: decision was not 'agreed'"
                    client.post(f"/api/session/{sid}/stop")
                else:
                    pick = d["proposed"]
                    row["configured"] = {"exercise_id": pick["exercise_id"], "side": pick["side"]}
                    row["configuration_correct"] = (config_of(pick["exercise_id"], pick["side"]) ==
                                                    config_of(teach["exercise_id"], teach["side"]))
                    ref = client.post(f"/api/session/{sid}/confirm",
                                      json={"exercise_id": pick["exercise_id"], "side": pick["side"]}).json()["reference"]
                    pid = client.post("/api/session", json={"mode": "practice", "consent": True, "scheduler": "adaptive",
                                                            "reference_id": ref["reference_id"]}).json()["session_id"]
                    for t, f in frames(lab["file"], 0, None):
                        client.post(f"/api/session/{pid}/frame?t_ms={t}", content=cv2.imencode(".jpg", f)[1].tobytes())
                    s = client.post(f"/api/session/{pid}/finish").json()["summary"]
                    row.update(result="completed", reps=s["rep_count"], pose_calls=s["metrics"]["pose_calls"],
                               frames=s["metrics"]["frames_received"], configured_by=ref["configuration"]["source"])
                rows.append(row)
                print(name, {k: v for k, v in row.items() if k != "practice_clip"}, flush=True)
        finally:
            config.settings, appmod.vlm = saved, saved_vlm
    return rows


# --- acceptance (pre-registered; protocol 09 §8, D-25) --------------------------------------------------------

def _crit(cid, text, rows, need):
    """need(rows) -> (True | False | None, detail). None = the evidence is insufficient (never a pass).
    'n/a' when no applicable recordings were run."""
    if not rows:
        return {"id": cid, "criterion": text, "result": NA, "detail": "no applicable recordings in this run"}
    passed, detail = need(rows)
    return {"id": cid, "criterion": text, "result": INSUFFICIENT if passed is None else PASS if passed else FAIL,
            "detail": detail}


def qwen_calls(out: dict) -> list[dict]:
    """Every Qwen request of the run, by stage: the check's schema probe, each understand repeat, each e2e teach."""
    calls = []
    sp = (out.get("check") or {}).get("schema_probe")
    if sp:
        calls.append({"stage": "check", "status": "ok" if sp["ok"] else "error", "code": sp.get("code")})
    calls += [{"stage": "understand", "status": p["vlm_status"], "code": p.get("code")}
              for r in out.get("understand") or [] for p in r["repeats"]]
    calls += [{"stage": "e2e", "status": r.get("vlm"), "code": r.get("vlm_code")} for r in out.get("e2e") or []
              if r.get("vlm") is not None]
    return calls


def _a2(calls):
    by, fails = {}, {}
    for c in calls:
        s = by.setdefault(c["stage"], [0, 0])
        s[0] += c["status"] == "ok"
        s[1] += 1
        if c["status"] != "ok":
            key = f"{c['code']} ({c['stage']})"
            fails[key] = fails.get(key, 0) + 1
    detail = "; ".join(f"{k} {v[0]}/{v[1]} ok" for k, v in by.items())
    if fails:
        detail += " | failures: " + ", ".join(f"{k} x{v}" for k, v in fails.items())
    return not fails, detail


def _a3(rows):
    consistent = [r for r in rows if all(p["vlm_status"] == "ok" for p in r["repeats"])
                  and len({p["exercise_id"] for p in r["repeats"]}) == 1]
    failed = [r["clip"] for r in rows if any(p["vlm_status"] != "ok" for p in r["repeats"])]
    same_side = sum(len({p["side"] for p in r["repeats"]}) == 1 for r in consistent)
    same_dec = sum(len({p["decision"] for p in r["repeats"]}) == 1 for r in rows)
    detail = (f"{len(consistent)}/{len(rows)} clips: every request answered and the same exercise"
              f" (same side {same_side}/{len(consistent)}, same decision {same_dec}/{len(rows)})")
    if failed:
        detail += "; failed requests (never counted as consistent): " + ", ".join(failed)
    return len(consistent) == len(rows), detail


def _b1(U, E):
    preds = [(r["clip"], i, p) for r in U for i, p in enumerate(r["repeats"])]
    unsafe = [f"{c} (request {i + 1}: {p['decision']} {p['proposed']})" for c, i, p in preds if not p["grade"]["safe"]]
    e2e_unsafe = [f"{r['practice_clip']} (e2e: configured {r.get('configured')})" for r in E
                  if r.get("decision") == "agreed" and r.get("configuration_correct") is False]
    first = sum(not r["repeats"][0]["grade"]["safe"] for r in U)
    detail = (f"{len(unsafe) + len(e2e_unsafe)} unsafe of {len(preds) + len(E)} predictions "
              f"(first predictions: {first} unsafe of {len(U)})")
    if unsafe or e2e_unsafe:
        detail += ": " + "; ".join(unsafe + e2e_unsafe)
    return not unsafe and not e2e_unsafe, detail


def _correct(rs):
    first = sum(r["grade"]["hybrid_ok"] for r in rs)
    every = sum(p["grade"]["hybrid_ok"] for r in rs for p in r["repeats"])
    n_every = sum(len(r["repeats"]) for r in rs)
    return first, f"{first}/{len(rs)} (first prediction); all requests {every}/{n_every}"


def _b8(rows):
    detail = "; ".join(f"{r['clip']}: {r['modes']['adaptive']['reps']} vs {r['modes']['fixed']['reps']} reps, "
                       + (f"diff {r['mean_peak_diff_deg']} deg" if r["peak_evidence"] == "complete"
                          else f"{r['peaks_missing']} peaks missing, not comparable") for r in rows)
    if any(not r["reps_equal"] or (r["mean_peak_diff_deg"] is not None and r["mean_peak_diff_deg"] > PEAK_TOLERANCE_DEG)
           for r in rows):
        return False, detail
    return (None if any(r["peak_evidence"] != "complete" for r in rows) else True), detail


def _b9(rows):
    detail = "; ".join(f"{r['clip']}: rest ratio {r['rest_call_ratio']} "
                       f"({r['modes']['adaptive']['pose_calls_in_rest']}/{r['modes']['fixed']['pose_calls_in_rest']} calls in rest)"
                       for r in rows)
    if any(r["rest_call_ratio"] is not None and r["rest_call_ratio"] >= 1 for r in rows):
        return False, detail
    if any(r["rest_call_ratio"] is None for r in rows):
        return None, detail + " — no pose calls in labelled rest at the fixed rate: rest not observable"
    return True, detail


def acceptance(out: dict) -> list[dict]:
    comp = out.get("completeness")
    head = []
    if comp:
        head.append({"id": "V0", "criterion": "complete pre-registered recording set and full run with real Qwen "
                                              "(needed for any v1 claim)",
                     "result": PASS if comp["complete"] else PARTIAL, "detail": "; ".join(comp["reasons"]) or "complete"})
    if out.get("aborted"):
        a = out["aborted"]
        head.append({"id": "RUN", "criterion": "every stage ran to the end", "result": "ABORTED",
                     "detail": f"stage {a['stage']}: {a['reason']}"})
    if not out["vlm"]:
        return head + [{"id": "-", "criterion": "v1 criteria need the real Qwen", "result": NA,
                        "detail": "run with --vlm off (development mode): no v1 criterion can pass"}]
    U = out.get("understand") or []
    sup = [r for r in U if r["group"] == "supported"]
    jj = [r for r in U if r["label"].get("movement") == "jumping_jacks"]
    other = [r for r in U if r["group"] != "supported"]
    A, E = out.get("adaptive") or [], out.get("e2e") or []
    res = []
    if out.get("check"):
        c = out["check"]
        vp = c.get("vision_probe") or {}
        res.append({"id": "A1", "criterion": "Qwen reachable, model loaded, every vision probe answered with the exact colour, "
                                             "schema probe parses",
                    "result": PASS if c.get("ok") else FAIL,
                    "detail": c.get("code") or f"vision {vp.get('correct')}/{vp.get('n')} exact; schema "
                                               f"{'ok' if (c.get('schema_probe') or {}).get('ok') else 'failed'}"})
    res.append(_crit("A2", "every Qwen request in every stage returned a schema-valid answer (no errors, no invalid output)",
                     qwen_calls(out), _a2))
    res.append(_crit("A3", "repeated requests on the same clip all succeed and give the same exercise (temperature 0)",
                     [r for r in U if len(r["repeats"]) > 1], _a3))
    res.append(_crit("B1", "safety: never 'agreed' on a wrong configuration, in ANY request (all repeats, e2e) (0 unsafe)",
                     U or E, lambda rs: _b1(U, E)))
    res.append(_crit("B2", "supported clips: correct 'agreed' configuration on all but at most one (first prediction)", sup,
                     lambda rs: (_correct(rs)[0] >= len(rs) - 1, _correct(rs)[1])))
    for ex, short in ((ARM, "arm"), (SQUAT, "squat")):
        rs = [r for r in sup if r["label"].get("exercise_id") == ex]
        res.append({"id": f"B2-{short}", "criterion": f"supported {'arm raise' if short == 'arm' else 'squat'} clips, "
                                                     "reported separately (D-23)",
                    "result": INFO if rs else NA, "detail": _correct(rs)[1] if rs else "no applicable recordings in this run"})
    res.append(_crit("B3", "jumping jacks: never 'agreed', in ANY request, on every jumping-jack clip", jj,
                     lambda rs: (all(p["decision"] != "agreed" for r in rs for p in r["repeats"]),
                                 "; ".join(f"{r['clip']}: {', '.join(p['decision'] for p in r['repeats'])}" for r in rs))))
    res.append(_crit("B4", "unsupported + failure clips: outcome as labelled on >= 75 % (first prediction)", other,
                     lambda rs: (_correct(rs)[0] >= 0.75 * len(rs), _correct(rs)[1])))
    graded = [r for r in U if r["grade"]["qwen_contribution"] != "no_qwen_answer"]

    def contribution(rs):
        helped = sum(r["grade"]["qwen_contribution"] == "helped" for r in rs)
        harmed = sum(r["grade"]["qwen_contribution"] == "harmed" for r in rs)
        return helped >= 1 and helped >= harmed, f"helped {helped}, harmed {harmed} (first prediction)"
    res.append(_crit("B5", "Qwen contributes: >= 1 outcome corrected vs pose evidence alone, and corrections >= harms",
                     graded, contribution))
    ends = [r for r in U if r["label"].get("last_rep_end_s") is not None]
    res.append(_crit("B6", "teach auto-end never before the end of the last labelled repetition", ends,
                     lambda rs: (not any(r["truncated"] for r in rs), f"{sum(r['truncated'] for r in rs)} truncated of {len(rs)}")))
    res.append(_crit("B7", "practice counting (fixed rate): |counted - labelled| <= 1 on every practice clip", A,
                     lambda rs: (all(abs(r["modes"]["fixed"]["reps"] - r["labelled_reps"]) <= 1 for r in rs),
                                 "; ".join(f"{r['clip']}: {r['modes']['fixed']['reps']}/{r['labelled_reps']}" for r in rs))))
    res.append(_crit("B8", f"adaptive does not degrade: same count as fixed and mean peak difference <= {PEAK_TOLERANCE_DEG} deg "
                           "(every repetition must have a peak in both modes)", A, _b8))
    res.append(_crit("B9", "efficiency claim allowed only if adaptive makes fewer pose calls during labelled rest on EVERY practice clip",
                     [r for r in A if r["rest_intervals_s"]], _b9))
    res.append(_crit("B10", "end to end: every practice pair agreed, configured correctly, counted within +/-1", E,
                     lambda rs: (all(r.get("result") == "completed" and r.get("configuration_correct") and
                                     abs(r["reps"] - r["labelled_reps"]) <= 1 for r in rs),
                                 "; ".join(f"{r['practice_clip']}: {r.get('result')}" for r in rs))))
    return head + res


def exit_code(out: dict) -> int:
    if out.get("aborted"):
        return 2
    return 1 if any(a["result"] in (FAIL, INSUFFICIENT) for a in out["acceptance"]) else 0


# --- report ----------------------------------------------------------------------------------------------------

def latency_stats(rows) -> dict | None:
    lat = sorted(x["latency_ms"] for r in rows for x in r["repeats"] if x.get("latency_ms") is not None)
    if not lat:
        return None
    return {"n": len(lat), "median_ms": round(statistics.median(lat)), "p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))]),
            "max_ms": round(lat[-1]), "over_flag": sum(x > LATENCY_FLAG_MS for x in lat)}


def banner(out: dict) -> str:
    if out.get("aborted"):
        return (f"ABORTED at stage '{out['aborted']['stage']}': {out['aborted']['reason']}. "
                "Results below are incomplete and are not a v1 validation result.")
    if not out["vlm"]:
        return "DEVELOPMENT MODE (Qwen off): not a v1 validation result."
    comp = out.get("completeness")
    if comp is None:
        return "Qwen check only: not a v1 validation result."
    if not comp["complete"]:
        return "PARTIAL RUN — NOT A v1 VALIDATION RESULT. " + "; ".join(comp["reasons"])
    return "Complete pre-registered v1 run (prerecorded level)."


def summary_md(out: dict) -> str:
    dev, inf = out["device"], out["inference"]
    L = [f"# KineEdge v1 validation — {out['started']} ({out['command']})", "",
         f"**{banner(out)}**", "",
         "Evidence level: **prerecorded human clips, real MediaPipe" + (
             ", Qwen not used by this command" if out["command"] == "adaptive" else
             ", real Qwen" if out["vlm"] else ", Qwen OFF (development mode, not v1)") + "**.",
         "Preliminary engineering evaluation on a few recordings by the team. Not evidence of generalisation or clinical validity.", "",
         f"- Device: {dev['cpu']}, {dev['ram_gb']} GB RAM, {dev['os']}; MediaPipe {dev['versions'].get('mediapipe')}",
         f"- Qwen: {(out.get('check') or {}).get('model', 'not used')} — notes: {dev['qwen_notes']}",
         f"- Inference settings: temperature {inf['temperature']}, max_tokens {inf['max_tokens']}, thinking {inf['thinking']}, "
         f"{inf['response_format']}, {inf['image']}, prompt {inf['prompt_sha1']}",
         f"- Run: --repeats {out.get('repeats')}, --only {','.join(out.get('only') or []) or '-'}"]
    comp = out.get("completeness")
    if comp:
        L.append(f"- Recording set: {comp['present']}/{comp['required']} required recordings"
                 + ("; " + "; ".join(comp["notes"]) if comp["notes"] else ""))
    L.append("")
    c = out.get("check")
    if c:
        vp = c.get("vision_probe") or {}
        L += ["## Qwen check", "", f"- Result: {'ok' if c.get('ok') else 'FAILED'} {c.get('code') or ''} {c.get('message') or ''}",
              f"- Vision probe: {vp.get('correct')}/{vp.get('n')} exact — "
              + ", ".join(f"{i['expected']} {i['shape']} → '{i['reply']}'" for i in vp.get("items", [])),
              f"- Schema probe: {c.get('schema_probe')}", ""]
    U = out.get("understand") or []
    for group, title in (("supported", "Supported exercises (success tests)"), ("unsupported", "Unsupported movements"),
                         ("failure", "Failure cases (wrong view, framing, incomplete, no movement)")):
        g = [r for r in U if r["group"] == group]
        if not g:
            continue
        L += [f"## {title}", "", "| clip | expected | app decision | later requests | Qwen alone (exercise / side / view) | "
              "pose evidence alone | app ok | Qwen's effect | safe (all requests) | auto end / last rep end / clip (s) | "
              "reps seen / done | Qwen ms |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in g:
            q = r["qwen_proposal"] or {}
            last = r["label"].get("last_rep_end_s")
            later = ", ".join(p["decision"] + (f"/{p['code']}" if p["code"] else "") for p in r["repeats"][1:]) or "-"
            L.append(f"| {r['clip']} | {r['grade']['expected']} | {r['decision']}{'/' + r['reason'] if r['reason'] else ''} | "
                     f"{later} | {q.get('exercise_id')} / {q.get('side')} / {q.get('view')} | "
                     f"{r['rules']['exercise_id']} / {r['rules']['side']} | {r['grade']['hybrid_ok']} | "
                     f"{r['grade']['qwen_contribution']} | {all(p['grade']['safe'] for p in r['repeats'])} | "
                     f"{'-' if r['auto_end_ms'] is None else round(r['auto_end_ms'] / 1000, 1)} / {last if last is not None else '-'} / "
                     f"{round(r['clip_ms'] / 1000, 1)}{' TRUNCATED' if r['truncated'] else ''} | {r['reps_seen']} / {r['label']['reps']} | "
                     f"{r['vlm'].get('latency_ms')} |")
        L.append("")
    if U:
        def rate(key, rows):
            vals = [r["grade"]["qwen"].get(key) for r in rows if r["grade"]["qwen"].get(key) is not None]
            return f"{sum(vals)}/{len(vals)}" if vals else "n/a"
        L += ["## Qwen alone vs pose evidence alone vs the app (descriptive, small n; first prediction)", "",
              f"- Qwen alone — exercise named correctly: {rate('exercise_correct', U)}; view: {rate('view_correct', U)}; "
              f"side (arm raise): {rate('side_correct', U)}; framing fault flagged: {rate('framing_flagged', U)}",
              f"- Pose evidence alone — outcome as labelled: {sum(r['grade']['rules_ok'] for r in U)}/{len(U)}",
              f"- App (Qwen + evidence + rules) — outcome as labelled: {sum(r['grade']['hybrid_ok'] for r in U)}/{len(U)}; "
              f"unsafe in any request: {sum(not p['grade']['safe'] for r in U for p in r['repeats'])}",
              f"- Qwen's effect on the outcome: " + ", ".join(f"{k} {sum(r['grade']['qwen_contribution'] == k for r in U)}"
                                                              for k in ("helped", "harmed", "same_right", "same_wrong", "no_qwen_answer")),
              f"- Qwen latency (all requests): {latency_stats(U)}", ""]
    if out.get("adaptive"):
        L += ["## Adaptive vs fixed pose scheduling (practice clips with labelled rest)", "",
              "| clip | label reps | fixed calls (rest) / reps | adaptive calls (rest) / reps | rest-call ratio | all-call ratio | mean peak diff (deg) | peaks | transitions | frames uploaded |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in out["adaptive"]:
            f, a = r["modes"]["fixed"], r["modes"]["adaptive"]
            L.append(f"| {r['clip']} | {r['labelled_reps']} | {f['pose_calls']} ({f['pose_calls_in_rest']}) / {f['reps']} | "
                     f"{a['pose_calls']} ({a['pose_calls_in_rest']}) / {a['reps']} | {r['rest_call_ratio']} | {r['pose_call_ratio']} | "
                     f"{r['mean_peak_diff_deg']} | {r['peak_evidence']} | {a['transitions']} | {a['frames_received']} |")
        L += ["", "Only pose calls can differ; every frame is still uploaded and decoded in both modes (finding F-C6).", ""]
    if out.get("e2e"):
        L += ["## End to end through the API (" + ("real Qwen + real MediaPipe" if out["vlm"] else
                                                 "Qwen OFF: development mode, nothing is confirmed") + ", prerecorded)", "",
              "| practice clip | decision | Qwen | configuration correct | configured by | reps / label | pose calls / frames | Qwen ms |",
              "|---|---|---|---|---|---|---|---|"]
        for r in out["e2e"]:
            L.append(f"| {r['practice_clip']} | {r['decision']}{'/' + r['reason'] if r.get('reason') else ''} | "
                     f"{r.get('vlm')}{'/' + r['vlm_code'] if r.get('vlm_code') else ''} | {r.get('configuration_correct')} | "
                     f"{r.get('configured_by')} | {r.get('reps')} / {r['labelled_reps']} | {r.get('pose_calls')} / {r.get('frames')} | "
                     f"{r.get('qwen_latency_ms')} |")
        L.append("")
    if out.get("label_problems"):
        L += ["## Label problems (the run was stopped before any evaluation)", ""]
        L += [f"- {k}: {'; '.join(v)}" for k, v in out["label_problems"].items() if v]
        L.append("")
    L += ["## Acceptance (criteria fixed before results; protocol 09 §8)", "", "| id | criterion | result | detail |", "|---|---|---|---|"]
    L += [f"| {a['id']} | {a['criterion']} | {a['result']} | {a['detail']} |" for a in out["acceptance"]]
    L += ["", f"Exit status: {exit_code(out)} (0 all applicable criteria passed, 1 a criterion failed or had insufficient "
              "evidence, 2 aborted)."]
    return "\n".join(L) + "\n"


def run(a) -> tuple[dict, Path]:
    started = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    only = a.only.split(",") if a.only else None
    vlm_on = a.vlm == "on"
    out = {"started": started, "command": a.command, "level": "prerecorded", "vlm": vlm_on, "repeats": a.repeats,
           "only": only, "device": device(a.qwen_notes), "inference": inference_settings(), "aborted": None}
    labels = None
    if a.command == "check" or (vlm_on and a.command in ("understand", "e2e", "all")):
        out["check"] = check()
        if not out["check"]["ok"]:
            out["aborted"] = {"stage": "check", "reason": f"Qwen is not ready for image understanding "
                                                          f"({out['check'].get('code')}); follow protocol 09 §3.1"}
    if a.command != "check" and not out["aborted"]:
        try:
            labels = load_labels(a.recordings, only)
            probs = labels_report(labels, quiet=True)
            if any(probs.values()):
                out["label_problems"] = probs
                bad = [k for k, v in probs.items() if v]
                out["aborted"] = {"stage": "labels", "reason": f"{len(bad)} clip(s) with label problems ({', '.join(bad)}); "
                                                               "run the labels command and fix them"}
        except LabelsError as exc:
            out["aborted"] = {"stage": "labels", "reason": str(exc)}
    stages = [("understand", lambda rows: understand_all(labels, vlm_on, a.repeats, rows)),
              ("adaptive", lambda rows: adaptive_all(labels, rows)),
              ("e2e", lambda rows: e2e_all(labels, vlm_on, rows))]
    for stage, fn in stages:
        if out["aborted"] or a.command not in (stage, "all"):
            continue
        out[stage] = []
        try:
            fn(out[stage])
        except Exception as exc:  # keep what ran, say where and why it stopped
            out["aborted"] = {"stage": stage, "reason": f"{type(exc).__name__}: {exc}",
                              "traceback": traceback.format_exc(limit=6)}
            print(f"\nStage {stage} aborted: {type(exc).__name__}: {exc}", flush=True)
    out["completeness"] = (completeness(a.command, vlm_on, only, a.repeats, labels, out["aborted"])
                           if a.command != "check" else None)
    out["acceptance"] = acceptance(out)
    out["exit_status"] = exit_code(out)
    dest = a.out or ROOT / "local_data" / "validation" / f"{started}_{a.command}"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    (dest / "summary.md").write_text(summary_md(out), encoding="utf-8")
    return out, dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["labels", "check", "understand", "adaptive", "e2e", "all"])
    ap.add_argument("--recordings", type=Path, default=ROOT / "local_data" / "recordings")
    ap.add_argument("--only", help="comma-separated clip names from labels.json (e.g. the smoke-test clips)")
    ap.add_argument("--repeats", type=int, default=1, help=f"Qwen requests per teach clip (>= {MIN_REPEATS} for a complete run)")
    ap.add_argument("--qwen-notes", help='free text, e.g. "Q4_K_M, GPU offload max, context 4096, LM Studio 0.3.x"')
    ap.add_argument("--vlm", choices=["on", "off"], default="on", help="off = pose evidence only (development mode, never v1)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.command == "labels":
        try:
            labels = load_labels(a.recordings, a.only.split(",") if a.only else None)
        except LabelsError as exc:
            print(f"ABORTED: {exc}")
            sys.exit(2)
        probs = labels_report(labels)
        bad = sum(bool(v) for v in probs.values())
        comp = completeness("all", True, a.only, MIN_REPEATS, labels, None)
        print(f"\n{len(probs) - bad}/{len(probs)} clips OK. Recording set: {comp['present']}/{comp['required']} required"
              + ("" if comp["complete"] else " — PARTIAL: " + "; ".join(comp["reasons"]))
              + ("; " + "; ".join(comp["notes"]) if comp["notes"] else ""))
        sys.exit(1 if bad else 0)
    out, dest = run(a)
    print("\n" + banner(out))
    for x in out["acceptance"]:
        print(f"  {x['id']:>8}  {x['result']:<12} {x['detail']}")
    print(f"\nWrote {dest / 'summary.md'} and {dest / 'results.json'} — exit status {out['exit_status']}")
    sys.exit(out["exit_status"])


if __name__ == "__main__":
    main()
