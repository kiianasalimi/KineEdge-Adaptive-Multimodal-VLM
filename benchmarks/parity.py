"""Behavioural parity on the real benchmark clips: does a given copy of the engine make the same decisions?

Runs the reference build and every manifest test once per scheduler mode, with a fresh pose backend each time,
and records what the engine decided (pose calls, tracking state, reason codes, repetitions, interruptions).
Timings are deliberately excluded: they are machine-dependent and are not part of behaviour.

  uv run python benchmarks/parity.py --out local_data/parity/head.json              # this working tree
  uv run python benchmarks/parity.py --src /path/to/exported/tree --out other.json   # another copy (e.g. git archive main)
  uv run python benchmarks/parity.py --compare a.json b.json                         # exit 1 if behaviour differs

The source copy is imported from --src, so an exported older commit can be measured with today's harness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
WIDTH = 640  # same candidate downscale as benchmarks/run.py
# Per-frame fields that describe a decision. Free-text feedback is excluded on purpose: Phase 1 changed one sentence.
FRAME_KEYS = ("t_ms", "pose_ran", "tracking", "code", "phase", "rep_count", "interrupted_count", "angle")


def frames(path: Path, start_ms: int, end_ms: int | None):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        fps, i = cap.get(cv2.CAP_PROP_FPS), 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = int(round(i * 1000 / fps))
            i += 1
            if t < start_ms or (end_ms is not None and t > end_ms):
                continue
            h, w = f.shape[:2]
            if w > WIDTH:
                f = cv2.resize(f, (WIDTH, int(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
            yield t, f
    finally:
        cap.release()


def frame_record(r: dict) -> dict:
    angle = r.get("observed_angle_deg")
    return {"t_ms": r["t_ms"], "pose_ran": r["pose_ran"], "tracking": r["tracking"], "code": r["feedback"]["code"],
            "phase": r["phase"], "rep_count": r["rep_count"], "interrupted_count": r["interrupted_count"],
            "angle": None if angle is None else round(angle, 1)}


def digest(records) -> str:
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()[:16]


def run(src: Path) -> dict:
    sys.path.insert(0, str(src))
    import cv2, mediapipe, numpy  # noqa: E401
    from kineedge import reference as refs
    from kineedge.pipeline import Pipeline
    from kineedge.pose import PoseBackend
    from kineedge.scheduler import SchedulerConfig

    manifest = json.loads((BENCH / "manifest.json").read_text())
    r = manifest["reference"]
    clip = ROOT / manifest["clips"][r["clip"]]["path"]
    backend = PoseBackend()
    teach = Pipeline(backend, "teach", "left", "fixed")
    teach_trace = [frame_record(teach.process(f, t)) for t, f in frames(clip, r["start_ms"], r["end_ms"])]
    backend.close()
    ref = refs.build_reference(teach.samples, "left", "team_demo", "benchmark reference (public clip)")
    out = {"source": str(src), "versions": {"mediapipe": mediapipe.__version__, "opencv": cv2.__version__,
                                            "numpy": numpy.__version__},
           "reference": {"teach_frames": len(teach_trace), "teach_samples": len(teach.samples),
                         "captured_during_teach": bool(getattr(teach, "captured", False)),
                         "rest_deg": ref["rest_deg"], "peak_deg": ref["peak_deg"], "duration_ms": ref["duration_ms"],
                         "n_points": len(ref["angle_deg"]), "teach_digest": digest(teach_trace)},
           "tests": []}
    for test in manifest["tests"]:
        path = ROOT / manifest["clips"][test["clip"]]["path"]
        for mode in ("fixed", "adaptive"):
            backend = PoseBackend()
            pipe = Pipeline(backend, "practice", "left", mode, ref, SchedulerConfig())
            trace = [frame_record(pipe.process(f, t)) for t, f in frames(path, test["start_ms"], test["end_ms"])]
            backend.close()
            s = pipe.summary()
            codes: dict[str, int] = {}
            for fr in trace:
                codes[fr["code"]] = codes.get(fr["code"], 0) + 1
            out["tests"].append({
                "test": test["id"], "mode": mode, "expected_reps": test["expected_reps"],
                "frames": s["metrics"]["frames_received"], "eligible": s["metrics"]["frames_eligible"],
                "pose_calls": s["metrics"]["pose_calls"], "valid": s["metrics"]["valid_pose_samples"],
                "invalid": s["metrics"]["invalid_pose_samples"], "usable_coverage": s["usable_frame_coverage"],
                "reps": s["rep_count"], "interrupted": [i["reason"] for i in s["interrupted"]],
                "rep_peaks_deg": [x.get("peak_deg") for x in s["reps"]],
                "rep_shape_error_deg": [x.get("shape_error_deg") for x in s["reps"]],
                "rep_durations_ms": [x.get("duration_ms") for x in s["reps"]],
                "transitions": s["scheduler"]["transitions"], "codes": dict(sorted(codes.items())),
                "trace_digest": digest(trace), "trace": trace})
    return out


def compare(a: dict, b: dict) -> list[str]:
    """Behavioural differences between two parity files (empty list = identical behaviour)."""
    diffs = []
    for k in ("rest_deg", "peak_deg", "duration_ms", "n_points", "teach_samples"):
        if a["reference"][k] != b["reference"][k]:
            diffs.append(f"reference.{k}: {a['reference'][k]} != {b['reference'][k]}")
    for x, y in zip(a["tests"], b["tests"]):
        name = f"{x['test']}/{x['mode']}"
        for k in ("pose_calls", "valid", "invalid", "reps", "interrupted", "rep_peaks_deg", "rep_shape_error_deg",
                  "rep_durations_ms", "transitions", "codes"):
            if x[k] != y[k]:
                diffs.append(f"{name}.{k}: {x[k]} != {y[k]}")
        first = next((i for i, (p, q) in enumerate(zip(x["trace"], y["trace"]))
                      if any(p[k] != q[k] for k in FRAME_KEYS)), None)
        if first is not None:
            diffs.append(f"{name}: first differing frame #{first}: {x['trace'][first]} != {y['trace'][first]}")
    return diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compare", nargs=2, type=Path)
    a = ap.parse_args()
    if a.compare:
        diffs = compare(*(json.loads(p.read_text()) for p in a.compare))
        print("\n".join(diffs) if diffs else "identical behaviour")
        sys.exit(1 if diffs else 0)
    out = run(a.src.resolve())
    for t in out["tests"]:
        print(f"{t['test']:22} {t['mode']:8} pose {t['pose_calls']:4}/{t['eligible']:4}  reps {t['reps']:2}/{t['expected_reps']:2}"
              f"  interrupted {t['interrupted']}  digest {t['trace_digest']}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
