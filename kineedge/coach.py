"""Full-body pose coach: capture target poses, compare live joint angles, let the local VLM say what to change.

Target poses (one JPEG and a few angles each) are saved in local_data/coach_poses.json; Clear deletes them.
"""
from __future__ import annotations

import base64
import json
import re
import secrets
import threading
import time

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from . import vlm
from .features import angle_between
from .pose import ROOT, PoseBackend

router = APIRouter(prefix="/api/coach")
STORE = ROOT / "local_data" / "coach_poses.json"
STABLE_MS, MAX_AUTO = 700, 6
MIN_VIS = 0.5
HOLD_MS = 900
# name: (point a, vertex, point c, tolerance deg, text if target bigger, text if target smaller)
JOINTS = {}
for side, (sh, el, wr, hp, kn, an) in {"left": (11, 13, 15, 23, 25, 27), "right": (12, 14, 16, 24, 26, 28)}.items():
    JOINTS[f"{side} arm"] = (hp, sh, el, 20, f"raise your {side} arm higher", f"lower your {side} arm")
    JOINTS[f"{side} elbow"] = (sh, el, wr, 25, f"straighten your {side} elbow", f"bend your {side} elbow more")
    JOINTS[f"{side} hip"] = (sh, hp, kn, 18, f"open your {side} hip more", f"bend more at your {side} hip")
    JOINTS[f"{side} knee"] = (hp, kn, an, 18, f"straighten your {side} knee", f"bend your {side} knee more")
LEAN_TOL = 9


def measure(landmarks, w: int, h: int) -> dict:
    if not landmarks:
        return {}
    ok = lambda i: landmarks[i][2] >= MIN_VIS and -0.02 <= landmarks[i][0] <= 1.02 and -0.02 <= landmarks[i][1] <= 1.02
    pt = lambda i: np.array([landmarks[i][0] * w, landmarks[i][1] * h])
    out = {}
    for name, (a, b, c, *_) in JOINTS.items():
        if ok(a) and ok(b) and ok(c):
            v = angle_between(pt(a) - pt(b), pt(c) - pt(b))
            if v is not None:
                out[name] = v
    if all(ok(i) for i in (11, 12, 23, 24)):
        d = (pt(11) + pt(12)) / 2 - (pt(23) + pt(24)) / 2
        out["lean"] = float(np.degrees(np.arctan2(d[0], -d[1])))  # positive: towards the person's own left
    return out


def differences(target: dict, now: dict):
    """Return (closeness 0-100, matched, cues sorted worst first)."""
    shared = [k for k in target if k in now]
    if len(shared) < max(3, int(0.6 * len(target))):
        return 0, False, ["step back so your whole body is in the picture"]
    cues, errors = [], []
    for k in shared:
        d = target[k] - now[k]
        if k == "lean":
            tol, text = LEAN_TOL, f"lean more to your {'left' if d > 0 else 'right'}"
        else:
            *_, tol, more, less = JOINTS[k]
            text = more if d > 0 else less
        errors.append(abs(d) / tol)
        if abs(d) > tol:
            size = "a little" if abs(d) < 2 * tol else "much"
            cues.append((abs(d) / tol, f"{text} ({size}, {abs(d):.0f} degrees)"))
    closeness = int(max(0, 100 - 22 * float(np.mean(errors))))
    return closeness, not cues, [c for _, c in sorted(cues, reverse=True)][:3]


def distance(a: dict, b: dict) -> float:
    """How different two poses are, in tolerances; the single worst joint is ignored as likely noise."""
    shared = [k for k in a if k in b]
    if len(shared) < 4:
        return 99.0
    r = sorted((abs(a[k] - b[k]) / (LEAN_TOL if k == "lean" else JOINTS[k][3]) for k in shared), reverse=True)
    return r[1]


def is_neutral(a: dict) -> bool:
    """Plain standing with arms down: usually the start of a video, not a pose to practise."""
    return (all(a.get(f"{s} arm", 0) < 35 and a.get(f"{s} knee", 180) > 160 for s in ("left", "right"))
            and abs(a.get("lean", 0)) < 8)


def extract(samples: list[dict]) -> list[dict]:
    """samples: [{t, angles, image}] in video order. Return the distinct held poses."""
    holds, i = [], 0
    while i < len(samples):
        j = i + 1
        while j < len(samples) and distance(samples[i]["angles"], samples[j]["angles"]) < 1.0:
            j += 1
        length = samples[j - 1]["t"] - samples[i]["t"]
        if length >= STABLE_MS:
            holds.append((length, samples[(i + j - 1) // 2]))
            i = j
        else:
            i += 1
    distinct = []
    for length, s in holds:
        same = next((d for d in distinct if distance(d[1]["angles"], s["angles"]) < 1.6), None)
        if same:
            same[0] += length
        else:
            distinct.append([length, s])
    active = [d for d in distinct if not is_neutral(d[1]["angles"])]
    if active:
        keep = sorted(active, key=lambda d: -d[0])[:MAX_AUTO]
        return [d[1] for d in sorted(keep, key=lambda d: d[1]["t"])]
    moving = [s for s in samples if not is_neutral(s["angles"])]
    if not moving:
        return []
    upright = {k: 0.0 if k.endswith("arm") or k == "lean" else 175.0 for k in [*JOINTS, "lean"]}
    return [max(moving, key=lambda s: distance(s["angles"], upright))]  # nothing was held: take the furthest pose


class State:
    def __init__(self):
        self.scan: list[dict] = []
        self.poses: list[dict] = load()  # {angles, image}
        self.backend = None
        self.lock = threading.Lock()
        self.advice_lock = threading.Lock()
        self.t = 0
        self.reset()

    def reset(self):
        self.step, self.reps, self.hold_since, self.armed = 0, 0, None, True
        self.frame, self.angles, self.cues = None, {}, []
        self.said: list[str] = []


def load() -> list[dict]:
    try:
        return [{"angles": p["angles"], "image": cv2.imdecode(np.frombuffer(base64.b64decode(p["image"]), np.uint8), 1)}
                for p in json.loads(STORE.read_text())]
    except (OSError, ValueError, KeyError):
        return []


def store():
    STORE.parent.mkdir(exist_ok=True)
    STORE.write_text(json.dumps([{"angles": p["angles"], "image": _url(p["image"]).split(",", 1)[1]} for p in S.poses]))


S = State()


def _frame(data: bytes) -> dict:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "body must be a JPEG")
    with S.lock:
        if S.backend is None:
            S.backend = PoseBackend()
        S.t = max(S.t + 1, int(time.monotonic() * 1000))
        landmarks = S.backend.infer(img, S.t)
        h, w = img.shape[:2]
        S.frame, S.angles = img, measure(landmarks, w, h)
        out = {"landmarks": landmarks or [], "joints": len(S.angles), "poses": len(S.poses), "step": S.step,
               "reps": S.reps, "closeness": None, "matched": False, "cues": [], "hold": 0.0}
        if S.poses:
            closeness, matched, cues = differences(S.poses[S.step]["angles"], S.angles)
            S.cues = cues
            now = time.monotonic() * 1000
            if not matched:
                S.hold_since = None
                if closeness < 65:
                    S.armed = True
            elif S.armed:
                S.hold_since = S.hold_since or now
                out["hold"] = min(1.0, (now - S.hold_since) / HOLD_MS)
                if now - S.hold_since >= HOLD_MS:
                    out["reached"] = True
                    S.hold_since = None
                    if S.step == len(S.poses) - 1:
                        S.reps += 1
                    S.armed = len(S.poses) > 1  # a single pose must be left before it counts again
                    S.step = (S.step + 1) % len(S.poses)
            out.update(closeness=closeness, matched=matched, cues=cues, step=S.step, reps=S.reps)
        return out


@router.post("/frame")
async def frame(request: Request):
    data = await request.body()
    if len(data) > 1_000_000:
        raise HTTPException(413, "frame too large")
    return await run_in_threadpool(_frame, data)


def _thumb(img, height=384) -> np.ndarray:
    return cv2.resize(img, (int(img.shape[1] * height / img.shape[0]), height), interpolation=cv2.INTER_AREA)


def _url(img) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()).decode()


def _public():
    return {"poses": [{"image": _url(p["image"]), "joints": len(p["angles"])} for p in S.poses]}


@router.get("/poses")
def poses():
    return _public()


@router.post("/capture")
def capture():
    with S.lock:
        if S.frame is None or len(S.angles) < 3:
            raise HTTPException(409, "I cannot see enough of your body. Step back and try again.")
        S.poses.append({"angles": dict(S.angles), "image": _thumb(S.frame)})
        S.reset()
        store()
    return _public()


@router.delete("/poses")
def clear():
    with S.lock:
        S.poses = []
        S.reset()
        store()
    return _public()


@router.delete("/poses/{index}")
def remove(index: int):
    with S.lock:
        if not 0 <= index < len(S.poses):
            raise HTTPException(404, "no such pose")
        del S.poses[index]
        S.reset()
        store()
    return _public()


@router.post("/scan")
async def scan(t: int, request: Request):
    data = await request.body()
    if len(data) > 1_000_000:
        raise HTTPException(413, "frame too large")
    return await run_in_threadpool(_scan, t, data)


def _scan(t: int, data: bytes):
    _frame(data)
    with S.lock:
        if t == 0:
            S.scan = []
        if len(S.angles) >= 5 and len(S.scan) < 600:
            S.scan.append({"t": t, "angles": dict(S.angles), "image": _thumb(S.frame)})
    return {"samples": len(S.scan)}


@router.post("/scan/finish")
def scan_finish():
    with S.lock:
        found = extract(S.scan)
        S.scan = []
        if not found:
            raise HTTPException(409, "No clear pose found in this video. Pause on the pose and press Capture now.")
        S.poses = [{"angles": s["angles"], "image": s["image"]} for s in found]
        S.reset()
        store()
    return _public()


@router.post("/restart")
def restart():
    with S.lock:
        S.reset()
    return {"ok": True}


# Word boundaries were stored as literal backspace bytes (0x08) in the hackathon version, so this filter
# never matched and praise was spoken while joints were still off. Regression test: tests/test_coach.py.
PRAISE = re.compile(r"\b(great|perfect|well done|keep holding|good job|excellent|nice|awesome)\b", re.I)

PROMPT = (
    "You are a friendly exercise coach speaking aloud. The LEFT picture is the target pose. The RIGHT picture is the person right now.\n"
    "Joint sensor result (trust this over your own guess): {sensor}\n"
    "{history}"
    "Reply with ONE short spoken sentence, at most 18 words, telling the person what to change to match the target. "
    "Say 'your left' or 'your right' exactly as the sensor does. Do not say numbers. No medical advice. "
    "If the sensor says the pose matches, praise briefly and ask to hold it."
)


@router.post("/advice")
def advice():
    if not S.poses or S.frame is None:
        raise HTTPException(409, "capture a target pose first")
    if not S.advice_lock.acquire(blocking=False):
        raise HTTPException(409, "coach is still thinking")
    try:
        target, now = S.poses[S.step]["image"], _thumb(S.frame)
        pair = np.hstack([target, np.zeros((384, 12, 3), np.uint8), now])
        sensor = "; ".join(S.cues) if S.cues else "the pose matches the target"
        history = f"You just said: \"{S.said[-1]}\". Use different words.\n" if S.said else ""
        fallback = (S.cues[0].split(" (")[0].capitalize() + ".") if S.cues else "Great, hold that pose."
        started = time.perf_counter()
        try:
            model = vlm.find_model()
            body = vlm._http(vlm.check_loopback(vlm.BASE_URL) + "/chat/completions", {
                "model": model, "temperature": 0.4, "max_tokens": 60, "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": PROMPT.format(sensor=sensor, history=history)},
                    {"type": "image_url", "image_url": {"url": _url(pair)}}]}]}, 20.0)
            say = (body["choices"][0]["message"].get("content") or "").strip().strip('"').split("\n")[0][:200]
            source = model
            if not say or vlm.BANNED.search(say) or (S.cues and PRAISE.search(say)):  # no praise while joints are off
                say, source = fallback, "rules"
        except Exception as exc:
            say, source = fallback, f"rules (VLM unavailable: {type(exc).__name__})"
        S.said = (S.said + [say])[-5:]
        return {"say": say, "source": source, "sensor": sensor, "image": _url(pair),
                "latency_ms": round((time.perf_counter() - started) * 1000)}
    finally:
        S.advice_lock.release()
