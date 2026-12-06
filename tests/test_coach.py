"""Characterization tests for the full-body coach (kineedge/coach.py) as it behaves today.

They pin current behaviour before the planned refactor (P0-03), including heuristics that the review
questions; passing them does not mean the behaviour is right. Synthetic landmarks, no real model.
"""
import math

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from kineedge import app as appmod
from kineedge import coach

W, H = 200, 400


def body(arm=0.0, elbow=180.0, lean_px=0.0, knee=180.0, vis=0.9, sides=("left", "right")):
    """Front-view person in normalised coordinates. `arm`: angle hip-shoulder-elbow; `elbow`: shoulder-elbow-wrist.

    Person's left is image right (camera not mirrored), as in the frames the coach receives.
    """
    pts = [(0.5, 0.1, vis)] * 33
    for side in sides:
        sh, el, wr, hp, kn, an = {"left": (11, 13, 15, 23, 25, 27), "right": (12, 14, 16, 24, 26, 28)}[side]
        out = 1 if side == "left" else -1  # sideways direction away from the body, in image x
        hx, hy = W / 2 + out * 20, 200.0
        sx, sy = hx + lean_px, 100.0
        a = math.radians(arm)
        ex, ey = sx + out * 50 * math.sin(a), sy + 50 * math.cos(a)
        # wrist continues from the elbow, turned by (180 - elbow) degrees towards the body midline
        b = a - math.radians(180 - elbow)
        wx, wy = ex + out * 50 * math.sin(b), ey + 50 * math.cos(b)
        k = math.radians(180 - knee)
        kx, ky = hx, hy + 80
        ax, ay = kx + out * 80 * math.sin(k), ky + 80 * math.cos(k)
        for i, (x, y) in {sh: (sx, sy), el: (ex, ey), wr: (wx, wy), hp: (hx, hy), kn: (kx, ky), an: (ax, ay)}.items():
            pts[i] = (x / W, y / H, vis)
    return pts


def test_measure_standing_pose():
    m = coach.measure(body(), W, H)
    assert set(m) == {f"{s} {j}" for s in ("left", "right") for j in ("arm", "elbow", "hip", "knee")} | {"lean"}
    assert m["left arm"] == pytest.approx(0, abs=0.5) and m["right elbow"] == pytest.approx(180, abs=0.5)
    assert m["left knee"] == pytest.approx(180, abs=0.5) and m["lean"] == pytest.approx(0, abs=0.5)


def test_measure_angles_and_lean_sign():
    m = coach.measure(body(arm=90, elbow=90, knee=150), W, H)
    assert m["left arm"] == pytest.approx(90, abs=0.5) and m["right arm"] == pytest.approx(90, abs=0.5)
    assert m["left elbow"] == pytest.approx(90, abs=0.5) and m["left knee"] == pytest.approx(150, abs=0.5)
    # Shoulders shifted to image right = towards the person's own left = positive lean.
    assert coach.measure(body(lean_px=30), W, H)["lean"] > 0


def test_measure_skips_hidden_joints():
    assert coach.measure(None, W, H) == {}
    assert coach.measure(body(vis=0.2), W, H) == {}
    one_side = coach.measure(body(sides=("left",)), W, H)
    assert "right arm" not in one_side and "left arm" in one_side


def test_differences_wording_size_and_order():
    target = {"left arm": 90.0, "right arm": 90.0, "left knee": 180.0, "right knee": 180.0}
    now = {"left arm": 40.0, "right arm": 80.0, "left knee": 150.0, "right knee": 178.0}
    closeness, matched, cues = coach.differences(target, now)
    assert not matched
    assert cues == ["raise your left arm higher (much, 50 degrees)", "straighten your left knee (a little, 30 degrees)"]
    expected = int(100 - 22 * np.mean([50 / 20, 10 / 20, 30 / 18, 2 / 18]))
    assert closeness == expected


def test_differences_match_and_missing_body():
    target = {"left arm": 90.0, "right arm": 90.0, "left knee": 180.0}
    assert coach.differences(target, dict(target)) == (100, True, [])
    assert coach.differences(target, {"left arm": 90.0}) == (0, False, ["step back so your whole body is in the picture"])


def test_distance_ignores_single_worst_joint():
    a = {"left arm": 0.0, "right arm": 0.0, "left knee": 180.0, "right knee": 180.0}
    b = dict(a, **{"left arm": 120.0})
    assert coach.distance(a, b) == 0
    assert coach.distance(a, {"left arm": 0.0}) == 99.0


def test_is_neutral():
    assert coach.is_neutral(coach.measure(body(), W, H))
    assert not coach.is_neutral(coach.measure(body(arm=90), W, H))
    assert not coach.is_neutral(coach.measure(body(lean_px=40), W, H))


def samples(spec):
    """spec: [(start_ms, end_ms, arm_angle)] -> scan samples every 200 ms."""
    out = []
    for start, end, arm in spec:
        for t in range(start, end, 200):
            out.append({"t": t, "angles": coach.measure(body(arm=arm), W, H), "image": arm})
    return out


def test_extract_keeps_held_poses_and_drops_neutral():
    found = coach.extract(samples([(0, 1200, 0), (1200, 2600, 90), (2600, 2800, 130), (2800, 4000, 170)]))
    assert [s["image"] for s in found] == [90, 170]


def test_extract_without_holds_takes_furthest_pose():
    moving = [{"t": i * 200, "angles": coach.measure(body(arm=a), W, H), "image": a} for i, a in enumerate((0, 60, 120, 60))]
    assert [s["image"] for s in coach.extract(moving)] == [120]
    assert coach.extract(samples([(0, 2000, 0)])) == []


class FakePose:
    def __init__(self, *a):
        self.next = None

    def infer(self, frame, t):
        return self.next

    def close(self):
        pass


@pytest.fixture
def state(monkeypatch, tmp_path):
    """Fresh coach state, private pose store, fake pose model and a controllable clock."""
    monkeypatch.setattr(coach, "STORE", tmp_path / "coach_poses.json")
    monkeypatch.setattr(coach, "S", coach.State())
    pose = FakePose()
    monkeypatch.setattr(coach, "PoseBackend", lambda: pose)
    clock = {"now": 1000.0}
    monkeypatch.setattr(coach.time, "monotonic", lambda: clock["now"])
    return coach.S, pose, clock


JPG = cv2.imencode(".jpg", np.full((H, W, 3), 100, np.uint8))[1].tobytes()


def frame(pose, clock, landmarks, dt_ms=100):
    pose.next = landmarks
    clock["now"] += dt_ms / 1000
    return coach._frame(JPG)


def test_single_pose_hold_counts_once_until_left(state):
    S, pose, clock = state
    S.poses = [{"angles": coach.measure(body(arm=90), W, H), "image": np.zeros((384, 192, 3), np.uint8)}]
    first = frame(pose, clock, body(arm=90))
    assert first["matched"] and first["hold"] == 0
    reached = [frame(pose, clock, body(arm=90)) for _ in range(10)]
    assert sum(r.get("reached", False) for r in reached) == 1 and reached[-1]["reps"] == 1
    # Still holding: does not count again until the pose is clearly left (closeness < 65).
    assert all(not frame(pose, clock, body(arm=90)).get("reached") for _ in range(20))
    # Questionable but current: dropping both arms by 90 degrees still scores 71% (the error is averaged over
    # 9 angles), above the 65% re-arm threshold, so it does NOT re-arm. More of the body has to change.
    assert frame(pose, clock, body(arm=0))["closeness"] == 71
    assert all(not frame(pose, clock, body(arm=90)).get("reached") for _ in range(11))
    assert frame(pose, clock, body(arm=0, knee=120))["closeness"] < 65
    again = [frame(pose, clock, body(arm=90)) for _ in range(11)]
    assert again[-1]["reps"] == 2


def test_routine_steps_through_poses(state):
    S, pose, clock = state
    img = np.zeros((384, 192, 3), np.uint8)
    S.poses = [{"angles": coach.measure(body(arm=a), W, H), "image": img} for a in (60, 150)]
    for arm, step_after in ((60, 1), (150, 0)):
        for _ in range(11):
            r = frame(pose, clock, body(arm=arm))
        assert r["step"] == step_after
    assert r["reps"] == 1


@pytest.fixture
def client(state, monkeypatch):
    monkeypatch.setattr(appmod, "vlm", appmod.VLMWorker(enabled=False))
    return TestClient(appmod.app), state


def test_capture_needs_a_visible_body(client):
    c, (S, pose, clock) = client
    assert c.post("/api/coach/capture").status_code == 409
    pose.next = body(arm=90)
    assert c.post("/api/coach/frame", content=JPG).status_code == 200
    assert len(c.post("/api/coach/capture").json()["poses"]) == 1
    assert coach.STORE.is_file() and len(coach.load()) == 1
    assert c.delete("/api/coach/poses").json() == {"poses": []}


def advice_setup(c, pose, now_arm):
    pose.next = body(arm=90)
    c.post("/api/coach/frame", content=JPG)
    c.post("/api/coach/capture")
    pose.next = body(arm=now_arm)
    c.post("/api/coach/frame", content=JPG)


def test_advice_falls_back_to_rules_when_vlm_is_down(client, monkeypatch):
    c, (S, pose, clock) = client
    assert c.post("/api/coach/advice").status_code == 409
    advice_setup(c, pose, now_arm=20)

    def down(*a, **k):
        raise OSError("no server")
    monkeypatch.setattr(coach.vlm, "find_model", down)
    out = c.post("/api/coach/advice").json()
    # Both arms are equally far off; ties are ordered by cue text, descending, so "right" comes first.
    assert out["source"].startswith("rules (VLM unavailable") and out["say"] == "Raise your right arm higher."


@pytest.mark.parametrize("reply, used", [("Great job, keep holding!", False), ("Lift your left arm up.", True)])
def test_advice_rejects_praise_while_joints_are_off(client, monkeypatch, reply, used):
    c, (S, pose, clock) = client
    advice_setup(c, pose, now_arm=20)
    monkeypatch.setattr(coach.vlm, "find_model", lambda *a: "local-model")
    monkeypatch.setattr(coach.vlm, "_http", lambda *a, **k: {"choices": [{"message": {"content": reply}}]})
    out = c.post("/api/coach/advice").json()
    assert (out["say"], out["source"]) == ((reply, "local-model") if used else ("Raise your right arm higher.", "rules"))
