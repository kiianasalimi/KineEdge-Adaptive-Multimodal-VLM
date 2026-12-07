"""Synthetic full-body landmarks, a scripted pose backend and a scripted Qwen stand-in for the v1 tests.

The scripted Qwen is for development testing only (D-20): final v1 acceptance needs the real model.
"""
from __future__ import annotations

import math

import numpy as np

from kineedge import understanding
from kineedge.teach import Demonstration

W, H, STEP = 400, 600, 66
FRAME = np.zeros((H, W, 3), np.uint8)


def body(arm_left=8.0, arm_right=8.0, knee=180.0, view="front", vis=0.95, cut=()):
    """33 normalised landmarks. Front view: facing the camera (the person's left is on the image right).
    Side view: the person's left side towards the camera. Arm angles are the hip-shoulder-elbow angle at the
    shoulder; knee is the hip-knee-ankle angle (180 = straight). `cut` = landmark indices pushed out of frame."""
    p = {}
    if view == "front":
        drop = 0.0
        p[11], p[12] = (255, 150), (145, 150)
        p[23], p[24] = (235, 330), (165, 330)
        p[25], p[26] = (235, 450), (165, 450)
        p[27], p[28] = (235, 560), (165, 560)
        p[0] = (200, 90)
        for sh, hp, el, wr, ang, out in ((11, 23, 13, 15, arm_left, 1), (12, 24, 14, 16, arm_right, -1)):
            sx, sy = p[sh]
            base = math.atan2(p[hp][0] - sx, p[hp][1] - sy)  # direction shoulder -> hip
            a = base + out * math.radians(ang)
            p[el] = (sx + 110 * math.sin(a), sy + 110 * math.cos(a))
            p[wr] = (sx + 210 * math.sin(a), sy + 210 * math.cos(a))
    else:
        r, kx, ky = 115, 205, 450
        k = math.radians(knee)
        hip = (kx - r * math.sin(k), ky + r * math.cos(k))  # hips move back and down as the knee closes
        drop = hip[1] - (ky - r)
        for side, dx in ((0, 0), (1, 8)):
            p[25 + side] = (kx + dx, ky)
            p[27 + side] = (kx + dx, ky + 110)
            p[23 + side] = (hip[0] + dx, hip[1])
            sh = p[11 + side] = (hip[0] + 15 + dx, hip[1] - 180)
            ang = math.radians(arm_left if side == 0 else arm_right)  # arm swings forward (towards image right)
            base = math.atan2(hip[0] + dx - sh[0], hip[1] - sh[1])
            p[13 + side] = (sh[0] + 110 * math.sin(base + ang), sh[1] + 110 * math.cos(base + ang))
            p[15 + side] = (sh[0] + 210 * math.sin(base + ang), sh[1] + 210 * math.cos(base + ang))
        p[0] = (p[11][0] + 20, p[11][1] - 60)
    out = []
    for i in range(33):
        x, y = p.get(i, (200, 300 + drop))
        if i in cut:
            x = -80
        out.append((x / W, y / H, vis))
    return out


def profile(reps=1, peaks=(120,), rest=8.0, rep_ms=1600, lead_ms=1000, gap_ms=600, tail_ms=2000):
    """Signal values over time: rest, then `reps` smooth excursions (peaks cycle), rest in between and after."""
    t, out = 0, []
    for _ in range(lead_ms // STEP):
        out.append((t, rest)); t += STEP
    for r in range(reps):
        peak = peaks[r % len(peaks)]
        n = rep_ms // STEP
        for i in range(n):
            out.append((t, rest + (peak - rest) * math.sin(math.pi * i / (n - 1)))); t += STEP
        for _ in range((gap_ms if r < reps - 1 else tail_ms) // STEP):
            out.append((t, rest)); t += STEP
    return out


class Scripted:
    """Pose backend replaying landmark lists in call order (None = no person)."""

    def __init__(self, frames):
        self.frames, self.i, self.closed = list(frames), 0, False

    def infer(self, frame, t):
        lm = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return lm

    def close(self):
        self.closed = True


def arm_frames(side="left", **kw):
    view = kw.pop("view", "front")
    return [body(**{f"arm_{side}": a}, view=view) for _, a in profile(**kw)]


def squat_frames(**kw):
    kw.setdefault("rest", 176.0)
    kw.setdefault("peaks", (90,))
    return [body(knee=a, view="side") for _, a in profile(**kw)]


def run_demo(frames, reps=1, stop_at_end=False, **kw) -> Demonstration:
    demo = Demonstration(Scripted(frames), reps, include_experimental=True, **kw)
    for i in range(len(frames)):
        if demo.finished:
            break
        demo.process(FRAME, i * STEP)
    if stop_at_end:
        demo.stop("done")
    return demo


def qwen(exercise_id="single_arm_raise_front", side="left", view="front", posture="standing", framing=("no_obvious_issue",)):
    """Scripted stand-in for one Qwen exercise proposal (development tests only)."""
    def fn(strip, model, base, spec_ids):
        assert strip[:2] == b"\xff\xd8"  # a real JPEG strip is passed on
        return {"proposal": {"exercise_id": exercise_id, "side": side, "view": view, "posture": posture,
                             "framing": list(framing), "observation": "a person standing"},
                "model": "scripted-qwen", "latency_ms": 1.0, "raw_reply": "{}"}
    return fn


def decide(demo, proposal_fn=None, enabled=True, find=lambda b: "qwen3.5-4b"):
    return understanding.understand(demo, enabled=enabled, find_fn=find, propose_fn=proposal_fn or qwen(),
                                    base="http://127.0.0.1:1234/v1")
