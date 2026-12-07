"""Loopback-only HTTP API and static pages."""
from __future__ import annotations

import json
import platform
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import coach, config, exercises, understanding
from . import reference as refs
from .config import event, settings
from .pipeline import Pipeline
from .pose import MODEL_NAME, ROOT, PoseBackend
from .sessions import Session, SessionManager
from .teach import Demonstration
from .vlm import VLMWorker

WEB = ROOT / "web"
RESULTS = ROOT / "benchmarks" / "results.json"
MAX_BODY = 1_000_000
MAX_SESSIONS = settings.max_sessions
AUTO_VLM_AFTER_MS = 2000
LOCAL = ("127.0.0.1", "localhost", "testserver")

vlm = VLMWorker()
backend_factory = PoseBackend
propose_fn = understanding.propose  # the real Qwen request; tests replace it with a scripted stand-in
_pose_status: dict = {}


def _forget(sid: str):
    vlm.forget(sid)  # looked up at call time, so a replaced worker (tests) is used


sessions = SessionManager(settings.max_sessions, settings.idle_ttl_s, on_drop=_forget)


@asynccontextmanager
async def lifespan(_app):
    yield
    sessions.close_all("shutdown")


# FastAPI's built-in OpenTelemetry hooks are switched off explicitly: no SDK or exporter is installed, and an
# environment variable must never be able to start exporting request data from this local-only app.
app = FastAPI(title="KineEdge", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan,
              telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False})
app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(LOCAL))
app.state.sessions = sessions


def _get(sid: str) -> Session:
    try:
        return sessions.get(sid)
    except KeyError:
        raise HTTPException(404, "unknown or finished session") from None


@app.middleware("http")
async def local_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin and urlparse(origin).hostname not in LOCAL:
        return JSONResponse({"detail": "cross-origin request refused"}, 403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
                                                   "style-src 'self' 'unsafe-inline'")
    return response


@app.get("/api/health")
def health():
    if not _pose_status.get("ready"):
        try:
            backend_factory().close()
            _pose_status.update(ready=True, error=None)
        except Exception as exc:
            _pose_status.update(ready=False, error=f"{type(exc).__name__}: {exc}"[:200])
    state = vlm.availability()
    help_ = None
    if state["status"] == "unavailable":
        help_ = understanding.explain_vlm_error(state.get("exc") or understanding.ModelNotLoaded(), vlm.base)
    return {"ok": True, "pose_ready": _pose_status["ready"], "pose_error": _pose_status.get("error"),
            "model": MODEL_NAME, "vlm_status": state["status"], "vlm_model": state["model"], "vlm_help": help_,
            "product_mode": "product" if vlm.enabled else "development",
            "vlm_invocations": vlm.invocations, "sessions": sessions.stats(),
            "device_summary": f"{platform.system()} {platform.release()} {platform.machine()}, pose on CPU"}


@app.get("/api/exercises")
def list_exercises():
    shown = exercises.available(include_experimental=config.settings.experimental)
    return {"exercises": [{"id": s.id, "name": s.name, "label": s.default_label, "status": s.status, "views": s.views,
                           "sides": s.sides} for s in shown]}


class SessionIn(BaseModel):
    mode: str
    side: str | None = None  # v1 teach: omit side and exercise_id (decided after the demonstration)
    reps: int = 1             # v1 teach: repetitions the person will show (1-3)
    scheduler: str = "adaptive"
    reference_id: str | None = None
    exercise_id: str | None = None  # teach/preview only; practice takes the exercise from its reference
    consent: bool = False
    label: str | None = None
    source_type: str = "personal_reference"
    auto_context: bool = True


def _spec(exercise_id: str | None):
    if exercise_id is None:
        return None
    try:
        spec = exercises.get(exercise_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if spec.status == "experimental" and not config.settings.experimental:
        raise HTTPException(400, "experimental exercise; set KINEEDGE_EXPERIMENTAL=on to use it")
    return spec


@app.post("/api/session")
def create_session(body: SessionIn):
    if not body.consent:
        raise HTTPException(400, "consent is required before processing camera or replay frames")
    spec, reference = _spec(body.exercise_id), None
    if body.mode == "practice":
        if not body.reference_id:
            raise HTTPException(400, "practice needs a reference_id")
        try:
            reference = refs.load(body.reference_id)
        except FileNotFoundError:
            raise HTTPException(404, "reference not found")
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        _spec(reference["exercise_id"])  # an experimental reference still needs the opt-in
    open_teach = body.mode == "teach" and body.side is None and spec is None
    side = body.side or (reference["side"] if reference else "left")
    try:
        backend = backend_factory()
    except Exception as exc:
        raise HTTPException(503, f"pose model unavailable: {exc}")
    try:
        pipeline = (Demonstration(backend, body.reps) if open_teach else
                    Pipeline(backend, body.mode, side, body.scheduler, reference, spec=spec))
    except ValueError as exc:
        backend.close()
        raise HTTPException(400, str(exc))
    label = body.label if body.label is not None else (pipeline.spec.default_label if pipeline.spec else None)
    s = sessions.create(pipeline, label, body.source_type, body.auto_context)
    return {"session_id": s.id}


def _process(s: Session, sid: str, data: bytes, t_ms: int) -> dict:
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or max(frame.shape[:2]) > 2048:
        raise HTTPException(400, "body must be a JPEG image up to 2048 px")
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "a frame is already being processed")
    try:
        if s.closed:
            raise HTTPException(404, "unknown or finished session")
        try:
            result = s.pipeline.process(frame, t_ms)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        s.keyframe = (frame, t_ms)
        if isinstance(s.pipeline, Demonstration):
            return {"session_id": sid, **result}
        if result["tracking"] == "usable":
            s.auto_fired = False
        elif s.auto_context and not s.auto_fired and result["unassessable_ms"] >= AUTO_VLM_AFTER_MS:
            status = vlm.request(sid, frame, s.pipeline.side, "auto_unreliable_tracking", t_ms, s.pipeline.spec.id)["status"]
            s.auto_fired = status in ("pending", "disabled")  # retry later if busy/cooling down
        return {"session_id": sid, **result, "vlm": vlm.get(sid)}
    finally:
        s.lock.release()


@app.post("/api/session/{sid}/frame")
async def frame(sid: str, t_ms: int, request: Request):
    s = _get(sid)
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BODY:
            raise HTTPException(413, "frame too large")
    return await run_in_threadpool(_process, s, sid, bytes(data), t_ms)


@app.post("/api/session/{sid}/finish")
def finish(sid: str):
    s = _get(sid)
    if isinstance(s.pipeline, Demonstration):
        raise HTTPException(409, "a v1 teach session ends with /understand and /confirm")
    with s.lock:
        p = s.pipeline
        summary = p.summary()
        out = {"mode": p.mode, "summary": summary, "vlm": vlm.get(sid)}
        if p.mode == "teach":
            try:
                ref = refs.build_reference(p.samples, p.side, s.source_type, s.label, spec=p.spec)
                refs.save(ref)
                out.update(saved=True, reference=ref)
                event("reference_saved", exercise=ref["exercise_id"], reference=ref["reference_id"])
            except ValueError as exc:
                out.update(saved=False, reason=str(exc))
                event("reference_refused", exercise=p.spec.id, reason=str(exc)[:80])
    sessions.drop(sid, "finished")
    return out


@app.post("/api/session/{sid}/stop")
def stop(sid: str):
    _get(sid)
    sessions.drop(sid, "stopped")
    return {"stopped": True}


@app.post("/api/session/{sid}/context")
def context(sid: str):
    s = _get(sid)
    if s.keyframe is None:
        raise HTTPException(409, "no frame received yet")
    if isinstance(s.pipeline, Demonstration):
        raise HTTPException(409, "the framing check runs during practice; teaching uses exercise understanding")
    image, t = s.keyframe
    return vlm.request(sid, image, s.pipeline.side, "user_request", t, s.pipeline.spec.id)


@app.get("/api/session/{sid}/context")
def get_context(sid: str):
    _get(sid)
    return vlm.get(sid)


def _demonstration(sid: str) -> tuple[Session, Demonstration]:
    s = _get(sid)
    if not isinstance(s.pipeline, Demonstration):
        raise HTTPException(409, "only a v1 teach session (no exercise chosen in advance) has this step")
    return s, s.pipeline


@app.post("/api/session/{sid}/understand")
def understand(sid: str, retry: bool = False):
    """Ends the demonstration (if still recording) and runs exercise understanding once (again with retry=true)."""
    s, demo = _demonstration(sid)
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "still working on the previous request")
    try:
        demo.stop("done")
        if s.decision is None or retry:
            s.decision = understanding.understand(demo, enabled=vlm.enabled, find_fn=vlm._find, base=vlm.base,
                                                  propose_fn=propose_fn)
            info = s.decision["vlm"]
            event("understanding", session=sid[:6], decision=s.decision["status"], vlm=info["status"],
                  code=info.get("code"), latency_ms=info.get("latency_ms"))
        return s.decision
    finally:
        s.lock.release()


@app.get("/api/session/{sid}/understand")
def understanding_status(sid: str):
    """Latest decision, or not_started. Also keeps the session (and its in-memory demonstration) alive."""
    s, _ = _demonstration(sid)
    return s.decision or {"status": "not_started"}


class ConfirmIn(BaseModel):
    exercise_id: str
    side: str
    label: str | None = None


@app.post("/api/session/{sid}/confirm")
def confirm(sid: str, body: ConfirmIn):
    """Save the person's reference for the configuration they confirmed, built from the demonstration in memory."""
    s, demo = _demonstration(sid)
    d = s.decision
    if d is None:
        raise HTTPException(409, "run exercise understanding first")
    if d["status"] == "vlm_unavailable" and not d["development_mode"]:
        raise HTTPException(409, "exercise understanding is required to save a reference; try again once Qwen is available")
    ev = next((e for e in d["evidence"] if (e["exercise_id"], e["side"]) == (body.exercise_id, body.side)), None)
    if ev is None or not ev["supported"]:
        raise HTTPException(400, "this demonstration cannot be measured as that movement")
    if not d["development_mode"]:  # D-27: in the product only what the app offered can be saved
        offered = [(o["exercise_id"], o["side"]) for o in d["options"]]
        if d["status"] not in ("agreed", "conflict") or (body.exercise_id, body.side) not in offered:
            raise HTTPException(409, f"this demonstration cannot be saved ({d['status']}): {d['message']} "
                                     "Teach again.")
    spec = _spec(body.exercise_id)
    with s.lock:
        try:
            ref = refs.build_reference(demo.samples[(spec.id, body.side)], body.side, s.source_type,
                                       body.label or s.label or spec.default_label, spec=spec, max_reps=refs.MAX_TEACH_REPS)
            ref["configuration"] = understanding.configuration(d, spec.id, body.side)
            refs.save(ref)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    event("reference_saved", exercise=ref["exercise_id"], reference=ref["reference_id"],
          configured_by=ref["configuration"]["source"], reps=ref.get("reps_demonstrated", 1))
    sessions.drop(sid, "confirmed")
    keep = ("reference_id", "exercise_id", "side", "label", "peak_deg", "rest_deg", "duration_ms", "reps_demonstrated",
            "rep_consistency", "configuration", "sample_times_ms", "angle_deg")
    return {"saved": True, "reference": {k: ref[k] for k in keep if k in ref}}


# Known isolation gap kept until Phase 4: this history is process-wide (Arm Lab shows it across sessions).
@app.get("/api/vlm/history")
def vlm_history():
    return {"invocations": vlm.invocations, "items": vlm.history}


@app.delete("/api/vlm/history")
def clear_vlm_history():
    vlm.history = []
    return {"cleared": True}


@app.get("/api/references")
def list_references():
    return {"references": refs.list_refs()}


@app.delete("/api/references/{reference_id}")
def delete_reference(reference_id: str):
    try:
        refs.delete(reference_id)
    except FileNotFoundError:
        raise HTTPException(404, "reference not found")
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"deleted": reference_id}


@app.get("/api/results")
def results():
    out = {"status": "not_measured"}
    if RESULTS.is_file():
        out = json.loads(RESULTS.read_text(encoding="utf-8"))
    return out


app.include_router(coach.router)


@app.get("/")
def kineedge_page():
    """The unified demo: Setup → Teach → Confirm → Practice → Summary."""
    return FileResponse(WEB / "kineedge.html")


# Legacy pages: kept for reference, no longer linked from the app.
@app.get("/coach")
def coach_page():
    return FileResponse(WEB / "coach.html")


@app.get("/arm")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/story")
def story():
    return FileResponse(WEB / "story.html")


app.mount("/static", StaticFiles(directory=WEB, check_dir=False), name="static")
