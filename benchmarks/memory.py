"""Memory use of live sessions with the real pose model, on one machine.

  uv run python benchmarks/memory.py --out DIR/memory.json

Measures process resident memory (RSS) after imports, with 1..max live sessions (each its own MediaPipe pose
backend, fed real frames), during a full-length teach recording of the long benchmark clip, after closing every
session, and over repeated create/close cycles (leak check). RSS is what the OS reports for this process; it
includes allocator caches, so "after close" shows what is returned to the OS, not only what is freed.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.parity import frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cycles", type=int, default=5)
    a = ap.parse_args()

    import psutil
    proc = psutil.Process()
    mib = lambda: round(proc.memory_info().rss / 2**20, 1)  # noqa: E731
    out = {"device": {"machine": platform.machine(), "system": platform.platform(),
                      "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)}, "rss_mib": {}}
    rss = out["rss_mib"]

    import cv2, numpy  # noqa: E401,F401
    rss["after_numpy_opencv"] = mib()
    from kineedge.config import settings
    from kineedge.pipeline import Pipeline
    from kineedge.pose import PoseBackend
    from kineedge.sessions import SessionManager
    import mediapipe  # noqa: F401
    rss["after_kineedge_mediapipe_import"] = mib()

    manifest = json.loads((ROOT / "benchmarks" / "manifest.json").read_text())
    sweat = [f for _, f in frames(ROOT / manifest["clips"]["jj_sweat"]["path"], 0, 2000)]
    manager = SessionManager(settings.max_sessions, settings.idle_ttl_s)

    def feed(pipe, n=len(sweat)):
        t0 = (pipe.last_t or 0) + 66
        for i, f in enumerate(sweat[:n]):
            pipe.process(f, t0 + i * 66)

    ids = []
    for n in range(1, settings.max_sessions + 1):
        s = manager.create(Pipeline(PoseBackend(), "preview", "left", "fixed"), "m", "personal_reference", False)
        feed(s.pipeline)
        ids.append(s.id)
        rss[f"live_sessions_{n}"] = mib()
    per_session = round((rss[f"live_sessions_{settings.max_sessions}"] - rss["live_sessions_1"]) / (settings.max_sessions - 1), 1)
    manager.close_all()
    gc.collect()
    rss["after_closing_all"] = mib()

    # Full teach recording on the 39 s clip (the teach limit is 60 s): landmarks + keyframes, never video.
    s = manager.create(Pipeline(PoseBackend(), "teach", "left", "fixed"), "m", "personal_reference", False)
    for t, f in frames(ROOT / manifest["clips"]["jj_long"]["path"], 0, None):
        s.pipeline.process(f, t)
    rec = s.pipeline.recording.status()
    rss["during_teach_of_long_clip"] = mib()
    out["teach_recording"] = {**rec, "session_memory_bytes": s.memory_bytes()}
    manager.close_all()
    gc.collect()

    cycles = []
    for _ in range(a.cycles):
        for _ in range(settings.max_sessions):
            p = manager.create(Pipeline(PoseBackend(), "preview", "left", "fixed"), "m", "personal_reference", False).pipeline
            feed(p, 10)
        manager.close_all()
        gc.collect()
        cycles.append(mib())
    rss["after_each_create_close_cycle"] = cycles
    out["estimate"] = {"per_additional_live_session_mib": per_session,
                       "cycle_growth_mib": round(cycles[-1] - cycles[0], 1),
                       "note": "Per-session RSS is dominated by the MediaPipe model and its buffers; the teach "
                               "recording itself is the bytes reported under teach_recording."}
    print(json.dumps(out, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
