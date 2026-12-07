"""Wire contract of the session API and the loopback security guards.

web/app.js (Arm Lab) is the regression client until the unified UI replaces it (Phase 4), so every field it
reads must stay present with the same meaning. Fields may be added, never removed or renamed.
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from kineedge import app as appmod
from kineedge import reference as refs
from kineedge.vlm import VLMWorker
from test_core import landmarks

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "reference_v1.json"
JPG = cv2.imencode(".jpg", np.full((64, 64, 3), 100, np.uint8))[1].tobytes()

# Read by web/app.js from a frame response (grep of app.js, Phase 2).
FRAME_FIELDS = {"session_id", "t_ms", "pose_ran", "fresh", "pose_age_ms", "tracking", "phase", "observed_angle_deg",
                "reference_peak_deg", "rep_count", "last_rep", "interrupted_count", "unassessable_ms", "landmarks",
                "required", "body", "thresholds", "detector", "reached_high", "captured", "feedback", "scheduler",
                "metrics", "vlm"}
REP_FIELDS = {"index", "assessable", "peak_deg", "peak_delta_deg", "range_delta_deg", "shape_error_deg", "duration_ms",
              "reference_duration_ms", "start_ms", "end_ms"}
REFERENCE_FIELDS = {"reference_id", "side", "label", "peak_deg", "rest_deg", "duration_ms", "source_type", "created_at"}


class Arm:
    """Fake pose backend: arm at rest, so every frame is usable."""

    def infer(self, frame, t):
        return landmarks(20)

    def close(self):
        pass


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(appmod, "backend_factory", Arm)
    monkeypatch.setattr(appmod, "vlm", VLMWorker(enabled=False))
    appmod.sessions.clear()
    return TestClient(appmod.app)


def test_security_headers_on_every_response(client):
    for res in (client.get("/api/health"), client.get("/api/references"), client.get("/missing")):
        assert res.headers["cache-control"] == "no-store"
        csp = res.headers["content-security-policy"]
        assert "default-src 'self'" in csp and "script-src" not in csp  # scripts fall back to 'self' only


def test_non_loopback_host_and_cross_origin_writes_are_refused(client):
    assert client.get("/api/health", headers={"host": "attacker.example"}).status_code == 400
    for path in ("/api/session", "/api/session/x/stop", "/api/vlm/history"):
        method = client.delete if path.endswith("history") else client.post
        assert method(path, headers={"origin": "http://evil.example"}).status_code == 403
    # same-origin and origin-less writes pass the guard (they may still fail validation)
    assert client.post("/api/session", json={}, headers={"origin": "http://127.0.0.1:8000"}).status_code == 422


def test_frame_and_finish_fields_used_by_the_page(client):
    sid = client.post("/api/session", json={"mode": "teach", "side": "left", "consent": True}).json()["session_id"]
    r = client.post(f"/api/session/{sid}/frame?t_ms=0", content=JPG).json()
    assert FRAME_FIELDS <= set(r)
    assert set(r["required"]) == {"shoulder", "elbow", "hip"}
    assert {"head", "shoulders", "hips", "knees", "ankles"} == set(r["body"])
    assert {"code", "text"} <= set(r["feedback"]) and {"mode", "state", "target_hz"} <= set(r["scheduler"])
    assert {"frames_received", "pose_calls"} <= set(r["metrics"])
    json.dumps(r, allow_nan=False)
    done = client.post(f"/api/session/{sid}/finish").json()
    assert {"mode", "summary", "vlm", "saved", "reason"} <= set(done) and done["saved"] is False
    assert {"rep_count", "reps", "interrupted", "metrics", "usable_frame_coverage"} <= set(done["summary"])


def test_v1_reference_file_still_loads_and_lists(tmp_path):
    shutil.copy(FIXTURE, tmp_path / FIXTURE.name.replace("reference_v1", "ref_0123456789ab"))
    ref = refs.load("ref_0123456789ab", tmp_path)
    assert ref["side"] == "left" and ref["exercise_id"] == "single_arm_raise_front"
    listed = refs.list_refs(tmp_path)
    assert len(listed) == 1 and REFERENCE_FIELDS <= set(listed[0])


def test_rep_fields_used_by_the_page():
    from kineedge.movement import compare
    from test_core import trace
    ref = json.loads(FIXTURE.read_text())
    rep = compare(trace()[10:30], ref)
    rep.update(index=1, start_ms=0, end_ms=1)
    assert REP_FIELDS <= set(rep)
