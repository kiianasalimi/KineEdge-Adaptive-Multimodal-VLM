"""v1 exercise understanding: Qwen proposes, pose evidence checks, a fixed rule decides, the person confirms.

After a demonstration (`teach.Demonstration`):
  1. Pose evidence, from the MediaPipe landmarks of the whole demonstration, for every candidate configuration
     (exercise x side): could a reference be built (complete repetitions, steady start, enough tracking)? How
     big was the movement? Plus an estimate of the camera view from body proportions.
  2. Qwen (one request, three keyframes in one image) selects the exercise from the developer-defined list or
     "unsupported", the side, view, posture and framing problems. Its schema has no number fields (D-13).
  3. `resolve()` combines both deterministically: agreed / conflict / unsupported / unclear_framing /
     vlm_unavailable. The person confirms; the confirmed configuration decides which joints, which direction
     and which detector settings the saved reference uses (D-20).
Qwen never measures anything; MediaPipe never names the exercise on its own in the product.
"""
from __future__ import annotations

import base64
import json
import re
import socket
import time
import urllib.error

import cv2
import numpy as np

from . import config, exercises, vlm
from . import reference as refs
from .framing import CATEGORIES

# Camera view from (shoulder width / shoulder-to-hip distance) in image pixels. Facing the camera the shoulders
# are wide apart (ratio typically 0.6-0.9); side-on they overlap (typically < 0.3). Engineering heuristic.
VIEW_FRONT_MIN, VIEW_SIDE_MAX = 0.50, 0.30
STRIP_HEIGHT, STRIP_MAX_WIDTH = 288, 1024
REQUEST_TIMEOUT_S = 60.0
FRAMING_PROBLEMS = {"person_outside_frame", "limb_cropped", "possible_obstruction", "insufficient_lighting"}
FRAMING_TEXT = {
    "person_outside_frame": "Your whole body was not in the picture. Step back so it fits, then teach again.",
    "limb_cropped": "Part of the moving body was cut off by the edge of the picture. Step back or move to the centre, then teach again.",
    "possible_obstruction": "Something blocked the view of the moving body. Clear the view, then teach again.",
    "insufficient_lighting": "The picture was too dark. Add light, then teach again.",
}
VIEW_WORDS = {"front": "from the front", "side": "from the side"}
PROMPT = (
    "You help a movement-practice app understand a demonstration video. The image shows three moments of the same "
    "video, left to right: the start, the moment furthest from the start, and the end.\n"
    "Choose the one movement from this list that the person demonstrates:\n{choices}"
    "- unsupported: the movement does not match any description above.\n"
    "Also report: side = which of the person's OWN arms or legs does the movement (the person's own left or right, "
    "not the left or right of the image; 'both' if both do it equally; 'unclear' if you cannot tell); view = how the "
    "camera sees the body (front, side, oblique, unclear); posture (standing, seated, lying, unclear); framing = up to "
    "three of: {framing}; observation = at most 15 words about what is visible. No numbers. No medical comments.\n"
    "Reply with JSON only."
)


class ModelNotLoaded(RuntimeError):
    pass


class InvalidOutput(ValueError):
    pass


# --- 1. pose evidence --------------------------------------------------------------------------------------

def estimate_view(demo) -> dict:
    times, lms = demo.recording.trajectory()
    if not len(times) or demo.frame_size is None:
        return {"view": "unclear", "ratio": None, "frames": 0}
    w, h = demo.frame_size
    ratios = []
    for arr in lms:
        if not np.isfinite(arr[[11, 12, 23, 24]]).all() or (arr[[11, 12, 23, 24], 2] < 0.5).any():
            continue
        xy = arr[:, :2] * np.array([w, h], np.float32)
        shoulders = abs(xy[11, 0] - xy[12, 0])
        torso = float(np.linalg.norm((xy[11] + xy[12]) / 2 - (xy[23] + xy[24]) / 2))
        if torso > 1e-3:
            ratios.append(shoulders / torso)
    if len(ratios) < 3:
        return {"view": "unclear", "ratio": None, "frames": len(ratios)}
    r = float(np.median(ratios))
    view = "front" if r >= VIEW_FRONT_MIN else "side" if r <= VIEW_SIDE_MAX else "oblique"
    return {"view": view, "ratio": round(r, 3), "frames": len(ratios)}


def evidence(demo) -> tuple[list[dict], dict]:
    """Per candidate: can a reference be built from this demonstration, and how big was the movement."""
    view = estimate_view(demo)
    out = []
    for spec, side in demo.candidates:
        series = demo.samples[(spec.id, side)]
        valid = [a for _, a in series if a is not None]
        item = {"exercise_id": spec.id, "side": side, "name": spec.name, "status": spec.status,
                "coverage": round(len(valid) / len(series), 3) if series else 0.0,
                "range_deg": round(max(valid) - min(valid), 1) if valid else None,
                "reference_ok": False, "reps": 0, "strength": 0.0, "reason": None,
                "view_ok": view["view"] not in ("front", "side") or view["view"] in spec.views}
        try:
            ref = refs.build_reference(series, side, spec=spec, max_reps=refs.MAX_TEACH_REPS)
            amp = spec.sign * (ref["peak_deg"] - ref["rest_deg"])
            item.update(reference_ok=True, reps=ref.get("reps_demonstrated", 1),
                        strength=round(amp / spec.detection.min_amplitude_deg, 2))
        except ValueError as exc:
            item["reason"] = str(exc)[:160]
        item["supported"] = item["reference_ok"] and item["view_ok"]
        out.append(item)
    return out, view


def rules_proposal(ev: list[dict]) -> dict:
    """Pose evidence alone (the ablation baseline; never the product's decision on its own)."""
    best = max((e for e in ev if e["supported"]), key=lambda e: e["strength"], default=None)
    return {"exercise_id": best["exercise_id"], "side": best["side"]} if best else {"exercise_id": "unsupported", "side": None}


# --- 2. Qwen proposal ----------------------------------------------------------------------------------------

def strip_image(frames: list[tuple[int, bytes]]) -> bytes:
    imgs = []
    for _, jpg in frames:
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            imgs.append(cv2.resize(img, (max(1, int(img.shape[1] * STRIP_HEIGHT / img.shape[0])), STRIP_HEIGHT),
                                   interpolation=cv2.INTER_AREA))
    if not imgs:
        raise ValueError("no keyframes were recorded")
    gap = np.full((STRIP_HEIGHT, 8, 3), 255, np.uint8)
    strip = imgs[0]
    for img in imgs[1:]:
        strip = np.hstack([strip, gap, img])
    if strip.shape[1] > STRIP_MAX_WIDTH:
        k = STRIP_MAX_WIDTH / strip.shape[1]
        strip = cv2.resize(strip, (STRIP_MAX_WIDTH, int(strip.shape[0] * k)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode the keyframe strip")
    return jpg.tobytes()


def prompt_text(spec_ids) -> str:
    choices = "".join(f"- {i}: {exercises.get(i).description}\n" for i in spec_ids)
    return PROMPT.format(choices=choices, framing=", ".join(CATEGORIES))


def parse_proposal(text: str, spec_ids) -> dict:
    """Strict reading of the model's JSON; anything outside the schema raises InvalidOutput."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise InvalidOutput("no JSON object in the reply")
    try:
        obj = json.loads(match.group(0))
    except ValueError as exc:
        raise InvalidOutput("reply is not valid JSON") from exc
    allowed = {"exercise_id": [*spec_ids, "unsupported"], "side": ["left", "right", "both", "unclear"],
               "view": ["front", "side", "oblique", "unclear"], "posture": ["standing", "seated", "lying", "unclear"]}
    if not isinstance(obj, dict) or any(obj.get(k) not in v for k, v in allowed.items()):
        raise InvalidOutput("reply has a value outside the allowed choices")
    framing = obj.get("framing") or []
    if not isinstance(framing, list) or any(f not in CATEGORIES for f in framing):
        raise InvalidOutput("reply has an unknown framing value")
    return {**{k: obj[k] for k in allowed}, "framing": list(dict.fromkeys(framing))[:3],
            "observation": vlm.guard_text(obj.get("observation", ""))}


def propose(strip_jpeg: bytes, model: str, base: str = None, spec_ids=None, timeout: float = REQUEST_TIMEOUT_S) -> dict:
    """One real Qwen request. Raises on transport failure or unreadable output."""
    base = base or config.settings.vlm_url
    spec_ids = list(spec_ids or [s.id for s in exercises.available(config.settings.experimental)])
    payload = {
        "model": model, "temperature": 0, "max_tokens": 200,
        "response_format": vlm.exercise_proposal_schema(spec_ids),
        "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt_text(spec_ids)},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(strip_jpeg).decode()}},
        ]}],
    }
    started = time.perf_counter()
    body = vlm._http(vlm.check_loopback(base) + "/chat/completions", payload, timeout)
    latency = (time.perf_counter() - started) * 1000
    reply = (body["choices"][0]["message"].get("content") or "")
    usage = body.get("usage") or {}
    return {"proposal": parse_proposal(reply, spec_ids), "model": body.get("model", model),
            "latency_ms": round(latency, 1), "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"), "raw_reply": reply[:600]}


def explain_vlm_error(exc: BaseException, base: str | None = None) -> dict:
    """Plain-language cause and recovery steps for a failed Qwen request."""
    base = base or config.settings.vlm_url
    model = config.settings.vlm_model
    load = f"lms load qwen/{model} --gpu max -c 4096 --identifier {model} -y"
    reason = getattr(exc, "reason", None)
    if isinstance(exc, ModelNotLoaded):
        return {"code": "model_not_loaded", "message": f"LM Studio is running, but no model matching '{model}' is loaded.",
                "steps": ["lms ps", load, "Then press Try again."]}
    if isinstance(exc, InvalidOutput):
        return {"code": "invalid_output", "message": "Qwen's answer could not be read.",
                "steps": ["Press Try again.", "If it keeps failing, reload the model: " + load]}
    if isinstance(exc, (TimeoutError, socket.timeout)) or isinstance(reason, (TimeoutError, socket.timeout)):
        return {"code": "timeout", "message": "Qwen did not answer in time. The model may still be loading, or running without the GPU.",
                "steps": ["lms ps", "Wait until the model shows as loaded, then press Try again."]}
    if isinstance(exc, urllib.error.HTTPError):
        return {"code": "server_error", "message": f"LM Studio returned an error ({exc.code}).",
                "steps": ["Reload the model: " + load, "Then press Try again."]}
    if isinstance(exc, (ConnectionError, urllib.error.URLError)):
        return {"code": "server_not_running", "message": f"Qwen is not reachable at {base}.",
                "steps": ["lms server start", load, "Then press Try again."]}
    if isinstance(exc, ValueError) and "loopback" in str(exc):
        return {"code": "not_loopback", "message": "KINEEDGE_VLM_URL must point to this computer (127.0.0.1).",
                "steps": ["Unset KINEEDGE_VLM_URL or set it to http://127.0.0.1:1234/v1, then restart KineEdge."]}
    return {"code": "error", "message": f"Exercise understanding failed ({type(exc).__name__}).", "steps": ["Press Try again."]}


# --- 3. decision -------------------------------------------------------------------------------------------

def _option(e: dict) -> dict:
    return {"exercise_id": e["exercise_id"], "side": e["side"], "name": e["name"], "status": e["status"],
            "reps": e["reps"], "text": describe_choice(e["exercise_id"], e["side"])}


def describe_choice(exercise_id: str, side: str) -> str:
    spec = exercises.get(exercise_id)
    view = VIEW_WORDS.get(spec.views[0], "")
    if spec.signal.points[1] == "shoulder":
        return f"{side.capitalize()} {spec.default_label}, filmed {view}"
    return f"{spec.default_label.capitalize()}, filmed {view} (measuring your {side} {spec.signal.points[1]})"


NEXT_STEP = {"agreed": "confirm", "conflict": "choose", "unclear_framing": "teach_again", "unsupported": "teach_again",
             "vlm_unavailable": "retry_understanding"}


def view_issue(spec, qwen_view: str, pose_view: str) -> str | None:
    """Camera-view check for a configuration both sources otherwise support. The view decides whether the
    measured angle means anything, so it is never left to one source when the other contradicts it.
      wrong_view         - a source definitely saw a view the exercise cannot be measured from, the other did
                           not confirm the right one
      view_disagreement  - one source confirms the right view, the other definitely reports a wrong one
      view_unclear       - neither source confirms the right view (both oblique / unclear)
    Only 'front' and 'side' count as definite; 'oblique' and 'unclear' neither confirm nor contradict."""
    definite = ("front", "side")
    wrong = [v for v in (qwen_view, pose_view) if v in definite and v not in spec.views]
    right = [v for v in (qwen_view, pose_view) if v in spec.views]
    if wrong:
        return "view_disagreement" if right else "wrong_view"
    return None if right else "view_unclear"


def resolve(proposal: dict | None, ev: list[dict], view: dict) -> dict:
    """Deterministic combination of Qwen's proposal and the pose evidence. Never invents a configuration: every
    option it returns is one for which a reference can actually be built from this demonstration.

    'agreed' needs all of: Qwen names the exercise (and a compatible side), the pose evidence can build a reference
    for it, the camera view is confirmed by at least one source and contradicted by none (`view_issue`), and Qwen
    reports no framing problem. Otherwise:
      - view contradicted or unconfirmed          -> unclear_framing (abstain; teach again, filmed correctly)
      - Qwen reports a framing problem, but the
        measurement still works                   -> conflict with that one option (the person decides, or teaches again)
      - side or exercise disagreement             -> conflict (the person chooses among measured options)
      - Qwen says unsupported                     -> unsupported
      - no measurable repetition                  -> unclear_framing (if Qwen saw a framing problem) or unsupported
      - Qwen unavailable                          -> vlm_unavailable (retry understanding; nothing is decided)"""
    out = _resolve(proposal, ev, view)
    out.setdefault("reason", None)
    out["next_step"] = NEXT_STEP[out["status"]]
    return out


def _resolve(proposal: dict | None, ev: list[dict], view: dict) -> dict:
    supported = sorted((e for e in ev if e["supported"]), key=lambda e: -e["strength"])
    alternatives = [_option(e) for e in supported]
    names = " and ".join(f"{s.default_label} ({VIEW_WORDS[s.views[0]]})" for s in
                         {exercises.get(e["exercise_id"]).id: exercises.get(e["exercise_id"]) for e in ev}.values())
    if proposal is None:
        return {"status": "vlm_unavailable", "proposed": None, "options": [], "alternatives": alternatives,
                "message": "Exercise understanding is unavailable, so the movement cannot be confirmed yet."}
    pid = proposal["exercise_id"]
    problems = [f for f in proposal["framing"] if f in FRAMING_PROBLEMS]
    if pid == "unsupported":
        return {"status": "unsupported", "proposed": None, "options": [], "alternatives": alternatives,
                "message": f"This movement is not one KineEdge can measure yet. It supports: {names}."}
    spec = exercises.get(pid)
    film = f"To measure a {spec.default_label}, film {VIEW_WORDS[spec.views[0]]}"
    named = [e for e in supported if e["exercise_id"] == pid]
    if named:
        issue = view_issue(spec, proposal["view"], view["view"])
        if issue:
            text = {"wrong_view": f"{film}. Turn, then teach again.",
                    "view_disagreement": f"The camera view could not be confirmed. {film}, then teach again.",
                    "view_unclear": f"The camera view could not be confirmed. {film}, facing straight, then teach again."}
            return {"status": "unclear_framing", "reason": issue, "proposed": None, "options": [],
                    "alternatives": alternatives, "message": text[issue]}
        sides = [proposal["side"]] if proposal["side"] in spec.sides else list(spec.sides)  # both/unclear: D-24
        match = [e for e in named if e["side"] in sides]
        if match:
            best = _option(match[0])
            if problems:
                return {"status": "conflict", "reason": "framing_warning", "proposed": None, "options": [best],
                        "alternatives": alternatives,
                        "message": (f"{FRAMING_TEXT[problems[0]]} The movement could still be measured as: {best['text']}. "
                                    "Keep it only if your whole body was clearly in the picture.")}
            return {"status": "agreed", "proposed": best, "options": [best],
                    "alternatives": [a for a in alternatives if a != best],
                    "message": f"This looks like: {best['text']}."}
        return {"status": "conflict", "reason": "side_disagreement", "proposed": None,
                "options": [_option(e) for e in named[:2]], "alternatives": alternatives,
                "message": "The exercise check and the movement measurement disagree about the side. Choose what you did, or teach again."}
    view_blocked = any(e["exercise_id"] == pid and e["reference_ok"] and not e["view_ok"] for e in ev)
    proposal_view_wrong = proposal["view"] in ("front", "side") and proposal["view"] not in spec.views
    if (view_blocked or proposal_view_wrong) and not supported:
        return {"status": "unclear_framing", "reason": "wrong_view", "proposed": None, "options": [],
                "alternatives": alternatives, "message": f"{film}. Turn, then teach again."}
    if supported:  # Qwen named a different exercise than the one the measurement supports
        return {"status": "conflict", "reason": "exercise_disagreement", "proposed": None,
                "options": [_option(e) for e in supported[:2]], "alternatives": alternatives,
                "message": "The exercise check and the movement measurement disagree. Choose what you did, or teach again."}
    if problems:
        return {"status": "unclear_framing", "reason": problems[0], "proposed": None, "options": [],
                "alternatives": [], "message": FRAMING_TEXT[problems[0]]}
    return {"status": "unsupported", "reason": "no_complete_repetition", "proposed": None, "options": [], "alternatives": [],
            "message": ("No complete repetition was found. Start still, do the movement, come back to the start, "
                        "then hold still.")}


def understand(demo, *, enabled: bool | None = None, find_fn=None, propose_fn=None, base: str | None = None) -> dict:
    enabled = config.settings.vlm_enabled if enabled is None else enabled
    base = base or config.settings.vlm_url
    find_fn = find_fn or vlm.find_model
    propose_fn = propose_fn or propose
    ev, view = evidence(demo)
    spec_ids = sorted({e["exercise_id"] for e in ev})
    info: dict = {"status": "disabled", "base_url": base}
    proposal = None
    if enabled:
        strip = None
        try:
            strip = strip_image(demo.strip_frames())
            model = find_fn(base)
            if not model:
                raise ModelNotLoaded()
            out = propose_fn(strip, model, base, spec_ids)
            proposal = out["proposal"]
            info = {"status": "ok", "base_url": base, **out}
        except Exception as exc:  # any failure: the decision says so; nothing is decided without Qwen
            info = {"status": "error", "base_url": base, **explain_vlm_error(exc, base)}
        if strip:
            info["image"] = "data:image/jpeg;base64," + base64.b64encode(strip).decode()
    decision = resolve(proposal, ev, view)
    decision.update(evidence=ev, view_estimate=view, rules=rules_proposal(ev), vlm=info,
                    development_mode=not enabled, target_reps=demo.target_reps)
    if not enabled:
        decision["message"] = "Development mode: exercise understanding is switched off. Choose the movement yourself."
    return decision


def configuration_source(decision: dict, exercise_id: str, side: str) -> str:
    """How the confirmed configuration came about; stored with the reference."""
    if decision.get("development_mode"):
        return "manual_degraded"
    chosen = {"exercise_id": exercise_id, "side": side}
    pick = lambda o: {"exercise_id": o["exercise_id"], "side": o["side"]}  # noqa: E731
    if decision["status"] == "agreed" and pick(decision["proposed"]) == chosen:
        return "vlm_agreed"
    if decision["status"] == "conflict" and chosen in [pick(o) for o in decision["options"]]:
        return "user_resolved_conflict"
    return "user_override"


def configuration(decision: dict, exercise_id: str, side: str) -> dict:
    info = decision.get("vlm", {})
    prop = (info.get("proposal") or {})
    return {
        "source": configuration_source(decision, exercise_id, side), "decision": decision["status"],
        "vlm_model": info.get("model"),
        "vlm_proposal": {k: prop.get(k) for k in ("exercise_id", "side", "view", "posture", "framing")} if prop else None,
        "view_estimate": decision["view_estimate"]["view"], "target_reps": decision.get("target_reps"),
    }
