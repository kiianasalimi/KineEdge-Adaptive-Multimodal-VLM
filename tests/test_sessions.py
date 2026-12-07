"""Session isolation, lifecycle and cleanup (07 §4). Fake pose backends; no camera, no model."""
import dataclasses
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from kineedge import app as appmod
from kineedge import config
from kineedge.pipeline import Pipeline
from kineedge.sessions import SessionManager
from kineedge.vlm import VLMWorker
from test_core import landmarks, trace

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "reference_v1.json"
JPG = cv2.imencode(".jpg", np.full((64, 64, 3), 100, np.uint8))[1].tobytes()


class Scripted:
    """Fake backend replaying an angle sequence by call order; records whether it was closed."""
    instances: list = []

    def __init__(self, angles=None, delay=0.0):
        self.angles, self.delay, self.i, self.closed = list(angles or []), delay, 0, False
        Scripted.instances.append(self)

    def infer(self, frame, t):
        time.sleep(self.delay)
        a = self.angles[min(self.i, len(self.angles) - 1)] if self.angles else 20
        self.i += 1
        return landmarks(a)

    def close(self):
        self.closed = True


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def api(monkeypatch, tmp_path):
    shutil.copy(FIXTURE, tmp_path / "ref_0123456789ab.json")
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, ref_dir=tmp_path))
    monkeypatch.setattr(appmod, "vlm", VLMWorker(enabled=False))
    clock = Clock()
    manager = SessionManager(4, 120, clock=clock, on_drop=appmod._forget)
    monkeypatch.setattr(appmod, "sessions", manager)
    Scripted.instances = []
    return TestClient(appmod.app), manager, clock


def start(client, mode="practice", **kw):
    body = {"mode": mode, "side": "left", "consent": True, "scheduler": "fixed", **kw}
    if mode == "practice":
        body.setdefault("reference_id", "ref_0123456789ab")
    res = client.post("/api/session", json=body)
    assert res.status_code == 200, res.text
    return res.json()["session_id"]


def send(client, sid, t):
    return client.post(f"/api/session/{sid}/frame?t_ms={t}", content=JPG)


def test_interleaved_sessions_keep_independent_counts_and_phases(api, monkeypatch):
    client, _, _ = api
    reps2 = [a for _, a in trace(reps=2, peak=119.76)]
    still = [15.0] * len(reps2)
    scripts = iter([reps2, still])
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted(next(scripts)))
    a, b = start(client), start(client)
    for i in range(len(reps2)):
        ra, rb = send(client, a, i * 66).json(), send(client, b, i * 66).json()
    assert ra["rep_count"] == 2 and rb["rep_count"] == 0
    assert ra["session_id"] == a and rb["session_id"] == b
    done = client.post(f"/api/session/{a}/finish").json()
    assert done["summary"]["rep_count"] == 2
    assert send(client, b, 10**6).json()["rep_count"] == 0  # b unaffected by a finishing
    assert send(client, a, 10**6).status_code == 404


def test_teach_sessions_do_not_share_recordings(api, monkeypatch):
    client, manager, _ = api
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted())
    a, b = start(client, "teach"), start(client, "teach")
    for t in range(0, 660, 66):
        send(client, a, t)
    send(client, b, 0)
    pa, pb = manager.get(a).pipeline, manager.get(b).pipeline
    assert len(pa.recording.times) == 10 and len(pb.recording.times) == 1
    assert pa.recording is not pb.recording and pa.backend is not pb.backend


def test_idle_session_expires_and_is_cleaned_up(api, monkeypatch):
    client, manager, clock = api
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted())
    a = start(client, "teach")
    send(client, a, 0)
    clock.now += 60
    assert send(client, a, 66).status_code == 200  # used within the TTL: still alive, timer restarts
    clock.now += 121
    assert send(client, a, 132).status_code == 404
    assert len(manager) == 0 and Scripted.instances[0].closed


def test_oldest_session_is_evicted_beyond_the_limit(api, monkeypatch):
    client, manager, _ = api
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted())
    ids = [start(client, "preview") for _ in range(5)]
    assert len(manager) == 4 and Scripted.instances[0].closed
    assert send(client, ids[0], 0).status_code == 404 and send(client, ids[4], 0).status_code == 200


def test_vlm_results_are_per_session(api, monkeypatch):
    client, _, _ = api
    done = threading.Event()

    def classify(frame, side, model, base, **kw):
        done.set()
        return {"category": "no_obvious_issue", "observation": "", "valid_output": True, "explanation": "x"}

    monkeypatch.setattr(appmod, "vlm", VLMWorker(enabled=True, classify_fn=classify, find_fn=lambda b: "m", cooldown_s=0))
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted())
    a, b = start(client, "preview"), start(client, "preview")
    send(client, a, 0), send(client, b, 0)
    assert client.post(f"/api/session/{a}/context").json()["status"] == "pending"
    assert done.wait(2)
    for _ in range(50):
        if client.get(f"/api/session/{a}/context").json()["status"] == "ok":
            break
        time.sleep(0.02)
    assert client.get(f"/api/session/{a}/context").json()["status"] == "ok"
    assert client.get(f"/api/session/{b}/context").json()["status"] == "idle"
    client.post(f"/api/session/{a}/stop")
    assert a not in appmod.vlm.results  # forgotten with the session


def test_concurrent_frames_to_one_session_are_single_flight(api, monkeypatch):
    _, manager, _ = api
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted(delay=0.2))
    client = api[0]
    sid = start(client, "preview")
    s = manager.get(sid)

    def one(t):
        try:
            appmod._process(s, sid, JPG, t)
            return 200
        except HTTPException as exc:
            return exc.status_code

    with ThreadPoolExecutor(6) as pool:
        codes = list(pool.map(one, [100 + i for i in range(6)]))
    assert sorted(codes) == [200, 409, 409, 409, 409, 409]


def test_different_sessions_process_in_parallel(api, monkeypatch):
    client, manager, _ = api
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted(delay=0.2))
    ids = [start(client, "preview") for _ in range(3)]
    started = time.perf_counter()
    with ThreadPoolExecutor(3) as pool:
        codes = list(pool.map(lambda sid: send(client, sid, 0).status_code, ids))
    assert codes == [200, 200, 200] and time.perf_counter() - started < 0.55  # not serialised (3 x 0.2 s)


def test_idle_sweep_does_not_close_a_busy_session():
    clock = Clock()
    manager = SessionManager(4, 10, clock=clock)
    s = manager.create(Pipeline(Scripted(), "preview", "left", "fixed"), "x", "personal_reference", False)
    with s.lock:
        clock.now += 100
        manager.create(Pipeline(Scripted(), "preview", "left", "fixed"), "y", "personal_reference", False)
        assert s.id in manager and not s.closed
    clock.now += 1
    manager.create(Pipeline(Scripted(), "preview", "left", "fixed"), "z", "personal_reference", False)
    assert s.id not in manager and s.closed


def test_shutdown_closes_every_session(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, ref_dir=tmp_path))
    monkeypatch.setattr(appmod, "vlm", VLMWorker(enabled=False))
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted())
    Scripted.instances = []
    appmod.sessions.clear()
    with TestClient(appmod.app) as client:  # runs the lifespan
        for mode in ("preview", "teach"):
            assert client.post("/api/session", json={"mode": mode, "side": "left", "consent": True}).status_code == 200
        assert len(appmod.sessions) == 2
    assert len(appmod.sessions) == 0 and all(b.closed for b in Scripted.instances)


def test_closing_a_session_releases_its_memory(api, monkeypatch):
    client, manager, _ = api
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted())
    sid = start(client, "teach")
    for t in range(0, 3300, 66):
        send(client, sid, t)
    s = manager.get(sid)
    held = manager.stats()["memory_bytes"]
    assert held > 50 * 33 * 3 * 4  # landmarks for 50 pose calls, plus keyframes and the last frame
    rec = s.pipeline.recording
    client.post(f"/api/session/{sid}/stop")
    assert s.closed and s.keyframe is None and rec.times == [] and rec.keyframes == []
    assert manager.stats() == {"live": 0, "max": 4, "idle_ttl_s": 120, "memory_bytes": 0}


def test_experimental_exercise_is_offered_unless_switched_off(api, monkeypatch):
    client, _, _ = api
    monkeypatch.setattr(appmod, "backend_factory", lambda: Scripted())
    body = {"mode": "teach", "side": "left", "consent": True, "exercise_id": "squat_knee_side"}
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, experimental=False))
    assert client.post("/api/session", json=body).status_code == 400
    assert [e["id"] for e in client.get("/api/exercises").json()["exercises"]] == ["single_arm_raise_front"]
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, experimental=True))
    listed = {e["id"]: e["status"] for e in client.get("/api/exercises").json()["exercises"]}
    assert listed == {"single_arm_raise_front": "supported", "squat_knee_side": "experimental"}
    sid = client.post("/api/session", json=body).json()["session_id"]
    assert list(send(client, sid, 0).json()["required"]) == ["hip", "knee", "ankle"]  # the squat's joints, not the arm's
    assert client.post(f"/api/session/{sid}/context").json()["status"] == "disabled"  # framing check now per exercise
    assert client.post("/api/session", json={**body, "exercise_id": "nope"}).status_code == 400
