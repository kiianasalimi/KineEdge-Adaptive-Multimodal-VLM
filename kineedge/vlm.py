"""Loopback-only local VLM adapter (LM Studio / OpenAI-compatible) for the practice framing check. One bounded worker.

Here the model only names a likely framing problem when tracking fails during practice. Its main v1 role,
selecting the exercise configuration at teach time, is in `understanding.py`. It never produces or overrides
movement metrics.
"""
from __future__ import annotations

import base64
import json
import re
import threading
import time
import urllib.request
from urllib.parse import urlparse

import cv2

from . import exercises
from .config import settings
from .framing import CATEGORIES

BASE_URL = settings.vlm_url
MODEL_HINT = settings.vlm_model
ENABLED = settings.vlm_enabled
COOLDOWN_S = 6.0
HISTORY = 8
MAX_SIDE = 512
EXPLANATIONS = {
    "person_outside_frame": "The person may be outside the camera frame.",
    "limb_cropped": "A needed body part may be cut off by the frame edge.",
    "possible_obstruction": "Something may be blocking the view of a needed body part.",
    "insufficient_lighting": "The image may be too dark.",
    "no_obvious_issue": "No obvious visual issue found.",
    "unclear": "The visual cause is unclear.",
}
PROMPT = (
    "You check camera framing for a movement-tracking app. Needed in view: the person's {needed} "
    "(the person's own {side}). Look only at this image and pick exactly one category:\n"
    "person_outside_frame: no person, or almost none of the person, is visible\n"
    "limb_cropped: a person is visible but the needed {cropped} is cut off by the image edge\n"
    "possible_obstruction: an object or other body part hides a needed joint\n"
    "insufficient_lighting: the image is too dark to see the person\n"
    "no_obvious_issue: all needed joints are clearly visible\n"
    "unclear: cannot decide\n"
    "Also describe in at most 15 words what is visibly in the image. No medical comments.\n"
    'Reply with JSON only: {{"category": "...", "observation": "..."}}'
)
SCHEMA = {"type": "json_schema", "json_schema": {"name": "framing", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["category", "observation"],
    "properties": {"category": {"type": "string", "enum": list(CATEGORIES)},
                   "observation": {"type": "string", "maxLength": 200}}}}}
BANNED = re.compile(r"\b(injur\w*|pain|diagnos\w*|therap\w*|posture|safe|unsafe)\b", re.I)


def guard_text(text: str, limit: int = 160) -> str:
    """Shared output guard for any model text shown to the user: length-capped, medical wording removed."""
    text = str(text or "")[:limit]
    return "" if BANNED.search(text) else text


def exercise_proposal_schema(spec_ids=None) -> dict:
    """JSON schema for the Phase 3 teach-time exercise proposal. Defined now, not called anywhere yet.

    By construction it has no number fields: the model can only *select* a developer-defined spec, side and
    view, never emit joint measurements or thresholds (D-04, D-13). Pose evidence validates the selection.
    """
    ids = list(spec_ids if spec_ids is not None else exercises.REGISTRY) + ["unsupported"]
    enum = lambda *v: {"type": "string", "enum": list(v)}  # noqa: E731
    return {"type": "json_schema", "json_schema": {"name": "exercise_proposal", "strict": True, "schema": {
        "type": "object", "additionalProperties": False,
        "required": ["exercise_id", "side", "view", "posture", "framing", "observation"],
        "properties": {
            "exercise_id": {"type": "string", "enum": ids},
            "side": enum("left", "right", "both", "unclear"),
            "view": enum("front", "side", "oblique", "unclear"),
            "posture": enum("standing", "seated", "lying", "unclear"),
            "framing": {"type": "array", "items": {"type": "string", "enum": list(CATEGORIES)}, "maxItems": 3},
            "observation": {"type": "string", "maxLength": 200}}}}}


def check_loopback(url: str) -> str:
    if urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("VLM endpoint must be loopback")
    return url.rstrip("/")


_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http(url: str, payload=None, timeout: float = 60.0):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with _opener.open(req, timeout=timeout) as res:
        return json.load(res)


def find_model(base: str = BASE_URL) -> str | None:
    ids = [m["id"] for m in _http(check_loopback(base) + "/models", timeout=2.0).get("data", [])]
    return next((i for i in ids if MODEL_HINT.lower() in i.lower()), None)


def parse_output(text: str) -> dict:
    """Validate model output; anything unexpected becomes 'unclear'."""
    category, observation, valid = "unclear", "", False
    match = re.search(r"\{.*\}", text or "", re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            if obj.get("category") in CATEGORIES:
                category, valid = obj["category"], True
                observation = guard_text(obj.get("observation", ""))
        except (ValueError, AttributeError):
            pass
    return {"category": category, "observation": observation, "valid_output": valid,
            "explanation": EXPLANATIONS[category]}


def framing_prompt(side: str, spec_id: str | None = None) -> str:
    """The framing prompt for an exercise's own joints. For the arm raise it is word-for-word the hackathon prompt."""
    spec = exercises.get(spec_id) if spec_id else exercises.default()
    joints = [f"{side} {j}" for j in spec.required]
    needed = ", ".join(joints[:-1]) + " and " + joints[-1]
    limb = "arm" if "elbow" in spec.required else "leg"
    rest = [j for j in spec.required if j not in ("elbow",)]
    cropped = f"{limb}, " + ", ".join(rest[:-1]) + " or " + rest[-1]
    return PROMPT.format(side=side, needed=needed, cropped=cropped)


def classify(frame_bgr, side: str, model: str, base: str = BASE_URL, timeout: float = 60.0, spec_id: str | None = None) -> dict:
    """One real image request. Raises on transport failure."""
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1:
        frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode keyframe")
    payload = {
        "model": model, "temperature": 0, "max_tokens": 160, "response_format": SCHEMA,
        "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": framing_prompt(side, spec_id)},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()}},
        ]}],
    }
    cpu, started = time.process_time(), time.perf_counter()
    body = _http(check_loopback(base) + "/chat/completions", payload, timeout)
    latency = (time.perf_counter() - started) * 1000
    choice = body["choices"][0]
    out = parse_output(choice["message"].get("content") or "")
    usage = body.get("usage") or {}
    out.update(model=body.get("model", model), latency_ms=round(latency, 1),
               prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
               client_cpu_ms=round((time.process_time() - cpu) * 1000, 1),
               finish_reason=choice.get("finish_reason"),
               raw_reply=(choice["message"].get("content") or "")[:600], prompt=framing_prompt(side, spec_id),
               image="data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode())
    return out


class VLMWorker:
    """At most one request in flight; extra requests are dropped; cooldown between requests."""

    def __init__(self, enabled: bool = ENABLED, base: str = BASE_URL, classify_fn=classify, find_fn=find_model,
                 cooldown_s: float = COOLDOWN_S):
        self.enabled, self.base = enabled, base
        self._classify, self._find = classify_fn, find_fn
        self.cooldown_s = cooldown_s
        self._lock = threading.Lock()
        self._busy = False
        self._last_start = -1e9
        self.results: dict[str, dict] = {}
        self.log: list[dict] = []
        self.history: list[dict] = []  # keyframes kept in memory only, so the user can see what was sent
        self.invocations = 0

    def availability(self) -> dict:
        if not self.enabled:
            return {"status": "disabled", "model": None}
        try:
            model = self._find(self.base)
        except Exception as exc:
            return {"status": "unavailable", "model": None, "error": type(exc).__name__, "exc": exc}
        return {"status": "ready" if model else "unavailable", "model": model}

    def get(self, session_id: str) -> dict:
        if not self.enabled:
            return {"status": "disabled"}
        return self.results.get(session_id, {"status": "idle"})

    def forget(self, session_id: str):
        self.results.pop(session_id, None)

    def request(self, session_id: str, frame_bgr, side: str, trigger: str, t_ms: int, spec_id: str | None = None) -> dict:
        if not self.enabled:
            return {"status": "disabled"}
        with self._lock:
            wait = self.cooldown_s - (time.monotonic() - self._last_start)
            if self._busy:
                return {"status": "busy"}
            if wait > 0:
                return {"status": "cooldown", "retry_in_s": round(wait, 1)}
            self._busy, self._last_start = True, time.monotonic()
            pending = {"status": "pending", "trigger": trigger, "t_ms": t_ms}
            self.results[session_id] = pending
        threading.Thread(target=self._run, args=(session_id, frame_bgr.copy(), side, pending, spec_id), daemon=True).start()
        return pending

    def _run(self, session_id, frame, side, pending, spec_id=None):
        try:
            model = self._find(self.base)
            if not model:
                raise RuntimeError("no matching local vision model is served")
            self.invocations += 1
            out = self._classify(frame, side, model, self.base, **({"spec_id": spec_id} if spec_id else {}))
            shown = {k: out.pop(k, None) for k in ("image", "prompt", "raw_reply")}
            result = {**pending, "status": "ok", **out}
            self.log = (self.log + [result])[-50:]
            self.history = [{**result, **shown, "n": self.invocations}, *self.history][:HISTORY]
        except Exception as exc:
            result = {**pending, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
        finally:
            with self._lock:
                self._busy = False
        if self.results.get(session_id) is pending:  # discard results for reset sessions
            self.results[session_id] = result
