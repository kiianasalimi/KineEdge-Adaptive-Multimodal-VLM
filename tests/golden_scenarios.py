"""Deterministic synthetic scenarios for golden-trace regression tests of the movement engine.

The goldens in tests/golden/traces.json.gz (gzip, deterministic, ~40 KB) were recorded from the engine *before* the Phase 2 refactor
(commit cb4e98e, Phase 1). The refactored engine must reproduce every recorded field exactly.

What is frozen and why:
- Decisions: pose scheduling, tracking state, reason codes, repetition and interruption events, thresholds,
  counters. These are intended behaviour.
- Repetition metrics (peak, shape error, durations): the *current method's* output. The method itself is
  known to conflate tempo with shape (02 F-B3) and is due to be replaced in Phase 5; when it is, these
  goldens are regenerated deliberately, not "fixed".
- Not frozen: pose latency (timing), reference ids and creation times (random/clock), and raw landmarks
  (an echo of the fake backend; only their count is kept).

Scenarios were reviewed before freezing so that no known bug is enforced; see docs/post_hackathon_review/
HANDOFF.md (Phase 2, golden review). Synthetic landmarks test logic only, never real-world accuracy.

Regenerate (only when a behaviour change is intended and reviewed):
  uv run python tests/golden_scenarios.py --write
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from test_core import Backend, landmarks, trace  # noqa: E402

from kineedge import reference as refs  # noqa: E402
from kineedge.pipeline import Pipeline  # noqa: E402
from kineedge.scheduler import SchedulerConfig  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / "golden" / "traces.json.gz"
STEP = 66
STILL = np.full((100, 200, 3), 120, np.uint8)
VOLATILE_SUMMARY = ("pose_latency_ms",)


def reference():
    return refs.build_reference(trace(), "left")


def project(result: dict) -> dict:
    """Everything the engine returns for one frame, except raw landmarks (kept as a count)."""
    out = {k: v for k, v in result.items() if k != "landmarks"}
    out["n_landmarks"] = len(result["landmarks"])
    return out


def _angles_scenario(angles: dict, rest: float, seed: int):
    """Frames change only while the synthetic arm moves, so the adaptive scheduler can rest."""
    moving = {t for t, a in angles.items() if a > rest + 1}
    rng = np.random.default_rng(seed)
    noise = {t: rng.integers(0, 255, (100, 200, 3), dtype=np.uint8) for t in sorted(moving)}
    return sorted(angles), (lambda t: noise.get(t, STILL))


def build(name: str):
    """(pipeline kwargs without scheduler, landmark fn, timestamps, frame fn, schedulers) for one scenario."""
    ref = reference()
    rest, peak = ref["rest_deg"], ref["peak_deg"]
    amp = peak - rest

    def angles_backend(angles, **kw):
        return lambda t: landmarks(angles[t], **kw)

    if name == "practice_reps_with_rests":
        angles = dict(trace(reps=3, peak=peak, lead=2000))
        times, ff = _angles_scenario(angles, rest, 1)
        return dict(mode="practice", reference=ref), angles_backend(angles), times, ff, ("fixed", "adaptive")
    if name == "practice_continuous_reps":
        angles = dict(trace(reps=4, peak=peak, lead=200))
        times, ff = _angles_scenario(angles, rest, 2)
        return dict(mode="practice", reference=ref), angles_backend(angles), times, ff, ("fixed", "adaptive")
    if name == "practice_short_rep":
        angles = dict(trace(reps=1, peak=rest + 0.7 * amp))
        times, ff = _angles_scenario(angles, rest, 3)
        return dict(mode="practice", reference=ref), angles_backend(angles), times, ff, ("fixed",)
    if name == "practice_partial_raise_not_counted":
        angles = dict(trace(reps=2, peak=rest + 0.35 * amp))
        times, ff = _angles_scenario(angles, rest, 4)
        return dict(mode="practice", reference=ref), angles_backend(angles), times, ff, ("fixed",)
    if name == "practice_no_person":
        times = [i * STEP for i in range(60)]
        return dict(mode="practice", reference=ref), (lambda t: None), times, (lambda t: STILL), ("fixed", "adaptive")
    if name == "practice_reason_codes":
        # 0-1s fine, then one second each of: low visibility, out of frame, missing joint, non-finite, degenerate.
        def lm(t):
            base = landmarks(rest)
            k = t // 1000
            if k == 1:
                return landmarks(rest, vis=0.2)
            if k == 2:
                base[13] = (1.5, 0.5, 0.9)
            elif k == 3:
                return base[:20]
            elif k == 4:
                base[13] = (float("nan"), 0.5, 0.9)
            elif k == 5:
                base[13] = base[11]
            return base
        times = [i * STEP for i in range(int(6500 / STEP))]
        return dict(mode="practice", reference=ref), lm, times, (lambda t: STILL), ("fixed",)
    if name == "practice_tracking_gap_then_rep":
        angles = dict(trace(reps=2, peak=peak))
        first_rep = sorted(t for t, a in angles.items() if a > rest + 1)[:24]
        gap = set(first_rep[8:20])  # person lost for ~800 ms in the middle of the first raise
        times, ff = _angles_scenario(angles, rest, 5)
        return (dict(mode="practice", reference=ref), (lambda t: None if t in gap else landmarks(angles[t])),
                times, ff, ("fixed", "adaptive"))
    if name == "practice_too_long_rep":
        angles = dict(trace(reps=1, peak=peak, rep_ms=20000))
        times, ff = _angles_scenario(angles, rest, 6)
        return dict(mode="practice", reference=ref), angles_backend(angles), times, ff, ("fixed",)
    if name == "practice_stale_observation":
        # Pose at 2 Hz while frames arrive at 15 Hz: between pose calls the observation goes stale (> 400 ms).
        angles = dict(trace(reps=1, peak=peak))
        times, ff = _angles_scenario(angles, rest, 7)
        return (dict(mode="practice", reference=ref, cfg=SchedulerConfig(fixed_hz=2.0)), angles_backend(angles),
                times, ff, ("fixed",))
    if name == "teach_auto_capture":
        angles = dict(trace(reps=2))
        times, ff = _angles_scenario(angles, 15, 8)
        return dict(mode="teach"), angles_backend(angles), times, ff, ("fixed",)
    if name == "preview":
        times = [i * STEP for i in range(20)]
        return dict(mode="preview"), (lambda t: landmarks(40)), times, (lambda t: STILL), ("fixed",)
    raise KeyError(name)


SCENARIOS = ("practice_reps_with_rests", "practice_continuous_reps", "practice_short_rep",
             "practice_partial_raise_not_counted", "practice_no_person", "practice_reason_codes",
             "practice_tracking_gap_then_rep", "practice_too_long_rep", "practice_stale_observation",
             "teach_auto_capture", "preview")


def run_scenario(name: str, scheduler: str, pipeline_factory=Pipeline) -> dict:
    kwargs, lm, times, frame_for, _ = build(name)
    cfg = kwargs.pop("cfg", SchedulerConfig())
    pipe = pipeline_factory(Backend(lm), kwargs["mode"], "left", scheduler, kwargs.get("reference"), cfg)
    frames = [project(pipe.process(frame_for(t), t)) for t in times]
    summary = {k: v for k, v in pipe.summary().items() if k not in VOLATILE_SUMMARY}
    out = {"frames": frames, "summary": summary}
    if kwargs["mode"] == "teach":
        ref = refs.build_reference(pipe.samples, "left")
        out["reference"] = {k: ref[k] for k in ("rest_deg", "peak_deg", "duration_ms", "sample_times_ms", "angle_deg")}
    return out


def all_runs() -> dict:
    return {f"{name}/{sched}": run_scenario(name, sched) for name in SCENARIOS for sched in build(name)[4]}


def _columns(frames: list[dict]) -> dict:
    keys = list(frames[0])
    return {"keys": keys, "rows": [[f[k] for k in keys] for f in frames]}


def load_golden() -> dict:
    data = json.loads(gzip.decompress(GOLDEN.read_bytes()).decode("utf-8"))
    for run in data["runs"].values():
        keys = run["frames"]["keys"]
        run["frames"] = [dict(zip(keys, row)) for row in run["frames"]["rows"]]
    return data


def write_golden():
    runs = all_runs()
    data = {"note": __doc__.strip().splitlines()[0], "runs": {k: {**v, "frames": _columns(v["frames"])} for k, v in runs.items()}}
    GOLDEN.parent.mkdir(exist_ok=True)
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf-8")
    GOLDEN.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))  # mtime=0: identical bytes for identical data
    for k, v in runs.items():
        s = v["summary"]
        print(f"{k:45} frames {len(v['frames']):4} pose {s['metrics']['pose_calls']:4} reps {s['rep_count']}"
              f" interrupted {[i['reason'] for i in s['interrupted']]}")
    print(GOLDEN, GOLDEN.stat().st_size, "bytes")


if __name__ == "__main__":
    if "--write" in sys.argv:
        write_golden()
    else:
        print("dry run; pass --write to regenerate", file=sys.stderr)
        for k, v in all_runs().items():
            print(k, len(v["frames"]), v["summary"]["rep_count"], [i["reason"] for i in v["summary"]["interrupted"]])
