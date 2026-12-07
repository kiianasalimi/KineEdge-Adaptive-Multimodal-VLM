"""Paired fixed-vs-adaptive benchmark on identical decoded frames. Each run is a fresh subprocess.

  python benchmarks/run.py                        # full run, writes benchmarks/results.json and RESULTS.md
  python benchmarks/run.py --out-dir DIR          # writes DIR/results.json and DIR/RESULTS.md instead
                                                  # (used for new baselines, so published results stay untouched)
"""
from __future__ import annotations

import argparse, datetime, hashlib, json, platform, shutil, statistics, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
BENCH = ROOT / "benchmarks"
REF_PATH = ROOT / "local_data" / "bench_reference.json"
WIDTH = 640  # candidate frames are downscaled identically for every mode (the browser sends ~640 px wide JPEGs)
REPEATS = 3


def frames(path, start_ms, end_ms):
    import cv2
    cap = cv2.VideoCapture(str(ROOT / path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = int(round(i * 1000 / fps)); i += 1
            if t < start_ms or (end_ms is not None and t > end_ms):
                continue
            h, w = f.shape[:2]
            if w > WIDTH:
                f = cv2.resize(f, (WIDTH, int(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
            yield t, f
    finally:
        cap.release()


def warm_up():
    import numpy as np
    from kineedge.pose import PoseBackend
    b = PoseBackend()
    for t in range(0, 300, 100):
        b.infer(np.zeros((360, 640, 3), np.uint8), t)
    b.close()


def worker(args):
    import psutil
    from kineedge import reference as refs
    from kineedge.pipeline import Pipeline
    from kineedge.pose import PoseBackend
    from kineedge.scheduler import SchedulerConfig
    manifest = json.loads((BENCH / "manifest.json").read_text())
    test = next(t for t in manifest["tests"] if t["id"] == args.test)
    ref = json.loads(REF_PATH.read_text())
    warm_up()
    proc = psutil.Process()
    backend = PoseBackend()
    pipe = Pipeline(backend, "practice", "left", args.mode, ref, SchedulerConfig())
    vlm_log, stop = [], threading.Event()
    if args.vlm_active:
        from kineedge import vlm
        model = vlm.find_model()
        probe = next(frames(manifest["clips"][test["clip"]]["path"], test["start_ms"], None))[1]

        def hammer():  # worst case: a VLM request issued back to back for the whole run
            while not stop.is_set():
                out = vlm.classify(probe, "left", model)
                vlm_log.append({"latency_ms": out["latency_ms"], "gpu_mem_mib": gpu_mem_mib(),
                                "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"]})
        th = threading.Thread(target=hammer, daemon=True); th.start()
    cpu0 = proc.cpu_times(); wall0 = time.perf_counter(); busy = 0.0
    for t, f in frames(manifest["clips"][test["clip"]]["path"], test["start_ms"], test["end_ms"]):
        s = time.perf_counter(); pipe.process(f, t); busy += time.perf_counter() - s
    wall = time.perf_counter() - wall0; cpu1 = proc.cpu_times()
    stop.set()
    if args.vlm_active:
        th.join(timeout=30)
    summary = pipe.summary()
    mem = proc.memory_info()
    out = {"test": args.test, "mode": args.mode, "vlm_active": bool(args.vlm_active),
           "pose_calls": summary["metrics"]["pose_calls"], "frames_received": summary["metrics"]["frames_received"],
           "frames_eligible": summary["metrics"]["frames_eligible"], "valid_pose_samples": summary["metrics"]["valid_pose_samples"],
           "invalid_pose_samples": summary["metrics"]["invalid_pose_samples"],
           "reps": summary["rep_count"], "interrupted": len(summary["interrupted"]), "expected_reps": test["expected_reps"],
           "usable_coverage": summary["usable_frame_coverage"], "latency": summary["pose_latency_ms"],
           "pipeline_wall_s": round(busy, 3), "run_wall_s": round(wall, 3),
           "process_cpu_s": round((cpu1.user + cpu1.system) - (cpu0.user + cpu0.system), 3),
           "peak_rss_mb": peak_rss_mb(mem),
           "scheduler_transitions": summary["scheduler"]["transitions"],
           "shape_error_deg_median": round(statistics.median([r["shape_error_deg"] for r in summary["reps"] if r["assessable"]]), 1) if summary["reps"] else None,
           "vlm_requests": vlm_log}
    print("RESULT " + json.dumps(out))


def build_reference():
    from kineedge import reference as refs
    from kineedge.pipeline import Pipeline
    from kineedge.pose import PoseBackend
    manifest = json.loads((BENCH / "manifest.json").read_text())
    r = manifest["reference"]; clip = manifest["clips"][r["clip"]]
    pipe = Pipeline(PoseBackend(), "teach", "left", "fixed")
    for t, f in frames(clip["path"], r["start_ms"], r["end_ms"]):
        pipe.process(f, t)
    ref = refs.build_reference(pipe.samples, "left", "team_demo", "benchmark reference (public clip)")
    REF_PATH.parent.mkdir(exist_ok=True)
    REF_PATH.write_text(json.dumps(ref))
    return ref


def spawn(test, mode, vlm_active=False):
    cmd = [sys.executable, "-I", str(Path(__file__)), "--worker", "--test", test, "--mode", mode] + (["--vlm-active"] if vlm_active else [])
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
    if not line:
        raise RuntimeError("worker failed: " + p.stderr[-600:])
    return json.loads(line[7:])


def med(v):
    v = [x for x in v if x is not None]
    return round(statistics.median(v), 3) if v else None


def _run(cmd):
    """Output of a helper command, or "" if it is missing or fails (keeps the runner cross-platform)."""
    if not shutil.which(cmd[0]):
        return ""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_name():
    system = platform.system()
    if system == "Windows":
        name = _run(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name"])
    elif system == "Darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    else:
        info = Path("/proc/cpuinfo")
        name = next((l.split(":", 1)[1].strip() for l in (info.read_text().splitlines() if info.is_file() else [])
                     if l.startswith("model name")), "")
    return name or platform.processor() or platform.machine()


def gpu_mem_mib():
    """Whole-GPU memory in use (NVIDIA only); None where nvidia-smi is unavailable."""
    out = _run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(out.split()[0]) if out else None


def peak_rss_mb(mem):
    """Peak resident memory of this process: Windows peak working set, else getrusage (KB on Linux, bytes on macOS)."""
    if hasattr(mem, "peak_wset"):
        return round(mem.peak_wset / 1e6, 1)
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / 1e6 if platform.system() == "Darwin" else peak * 1024 / 1e6, 1)
    except ImportError:
        return round(mem.rss / 1e6, 1)


def hardware():
    import psutil
    return {"cpu": cpu_name(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "os": platform.platform(),
            "pose_runs_on": "CPU (MediaPipe Tasks)",
            "note": "Benchmark machine only; results do not describe other hardware or affordable edge devices."}


def versions():
    import cv2, mediapipe, numpy
    return {"python": platform.python_version(), "mediapipe": mediapipe.__version__, "opencv": cv2.__version__, "numpy": numpy.__version__}


def main(out_dir: Path = BENCH):
    results = out_dir / "results.json"
    manifest = json.loads((BENCH / "manifest.json").read_text())
    ref = build_reference()
    from kineedge.pose import MODEL_PATH, MODEL_NAME
    from kineedge.scheduler import SchedulerConfig
    cfg = SchedulerConfig().as_dict()
    runs = []
    for test in manifest["tests"]:
        for k in range(REPEATS):
            order = ("fixed", "adaptive") if k % 2 == 0 else ("adaptive", "fixed")
            for mode in order:
                r = spawn(test["id"], mode); r["repeat"] = k + 1; r["order"] = "/".join(order); runs.append(r)
                print(test["id"], mode, k + 1, r["pose_calls"], r["reps"], r["process_cpu_s"], flush=True)
    summary, comparisons = [], []
    for test in manifest["tests"]:
        per = {}
        for mode in ("fixed", "adaptive"):
            rs = [r for r in runs if r["test"] == test["id"] and r["mode"] == mode]
            per[mode] = {"input_id": test["id"], "mode": mode, "n_runs": len(rs), "pose_calls": rs[0]["pose_calls"],
                         "pose_calls_all_runs": sorted({r["pose_calls"] for r in rs}), "eligible_frames": rs[0]["frames_eligible"],
                         "reps": rs[0]["reps"], "reps_all_runs": sorted({r["reps"] for r in rs}), "expected_reps": test["expected_reps"],
                         "usable_coverage": med([r["usable_coverage"] for r in rs]),
                         "process_cpu_s": med([r["process_cpu_s"] for r in rs]), "pipeline_wall_s": med([r["pipeline_wall_s"] for r in rs]),
                         "latency_p50_ms": med([r["latency"]["median"] for r in rs]), "latency_p95_ms": med([r["latency"]["p95"] for r in rs]),
                         "latency_n": rs[0]["latency"]["n"], "peak_rss_mb": med([r["peak_rss_mb"] for r in rs]),
                         "median_shape_error_deg": med([r["shape_error_deg_median"] for r in rs])}
            summary.append(per[mode])
        pct = lambda key: None if not per["fixed"][key] else round((per["fixed"][key] - per["adaptive"][key]) / per["fixed"][key] * 100, 1)
        comparisons.append({"input_id": test["id"], "pose_calls_reduction_pct": pct("pose_calls"), "process_cpu_reduction_pct": pct("process_cpu_s"),
                            "pipeline_wall_reduction_pct": pct("pipeline_wall_s"), "rep_count_fixed": per["fixed"]["reps"],
                            "rep_count_adaptive": per["adaptive"]["reps"], "expected_reps": test["expected_reps"],
                            "note": "(fixed - adaptive) / fixed; median of runs; CPU time includes identical video decoding"})
    contention = None
    try:
        idle = [r for r in runs if r["test"] == "long_after_reference" and r["mode"] == "fixed"]
        active = spawn("long_after_reference", "fixed", vlm_active=True)
        v = active["vlm_requests"]
        contention = {"test": "long_after_reference", "mode": "fixed", "vlm_requests_during_run": len(v),
                      "vlm_latency_ms_median": med([x["latency_ms"] for x in v]), "gpu_mem_mib_max": max([x["gpu_mem_mib"] for x in v if x["gpu_mem_mib"]], default=None),
                      "pose_latency_p50_ms_idle": med([r["latency"]["median"] for r in idle]), "pose_latency_p95_ms_idle": med([r["latency"]["p95"] for r in idle]),
                      "pose_latency_p50_ms_vlm_active": active["latency"]["median"], "pose_latency_p95_ms_vlm_active": active["latency"]["p95"],
                      "reps_idle": idle[0]["reps"], "reps_vlm_active": active["reps"], "expected_reps": 39,
                      "note": "VLM requests issued back to back (worst case) from a thread in the same process; pose stays on CPU, VLM runs in LM Studio on the GPU"}
    except Exception as exc:
        contention = {"status": "failed", "error": str(exc)[:300]}
    old = json.loads(results.read_text()) if results.is_file() else {}
    out = {"schema_version": 1, "status": "measured", "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "device": hardware(), "software": versions(),
           "model": {"name": MODEL_NAME, "sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()},
           "protocol": {"candidate_hz": cfg["candidate_hz"], "candidate_width_px": WIDTH, "repeats_per_mode": REPEATS, "scheduler_config": cfg,
                        "reference": manifest["reference"], "command": "python benchmarks/run.py",
                        "notes": "identical decoded frames, reference, thresholds and feature logic in both modes; only pose scheduling differs; fresh subprocess per run; model warm-up excluded"},
           "runs": runs, "summary": summary, "comparisons": comparisons, "vlm_contention": contention,
           "vlm_eval": old.get("vlm_eval"),
           "limitations": ["Public jumping-jack clips, not rehabilitation footage; small N (2 people, 3 clips); rep counts from a single machine-assisted pass, not independently verified.",
                           "The first test clip shares its person and session with the reference, so it is not independent of calibration.",
                           "Call-count and CPU-time reductions are not energy measurements.",
                           "Continuous jumping jacks leave almost no rest, so little saving is expected on them; the no-person clip shows the idle case.",
                           "Results describe one machine only (see device); no range of edge devices was measured.",
                           "Figures come from this offline runner, not the browser; live camera accuracy is not measured.",
                           "LM Studio logs VLM requests (prompts and replies; image data was truncated in the log checked)."]}
    out_dir.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps(out, indent=1, allow_nan=False))
    report(out, out_dir)


def report(out, out_dir: Path = BENCH):
    L = ["# KineEdge benchmark results", "", f"Generated {out['generated_at']} by `python benchmarks/run.py`. Device: {out['device']['cpu']}, {out['device']['ram_gb']} GB RAM, pose on CPU.", "",
         "| Clip | Mode | Pose calls / eligible | Reps found / hand count | Usable coverage | CPU s | Pipeline wall s | Pose p50 / p95 ms |", "|---|---|---|---|---|---|---|---|"]
    for s in out["summary"]:
        L.append(f"| {s['input_id']} | {s['mode']} | {s['pose_calls']} / {s['eligible_frames']} | {s['reps']} / {s['expected_reps']} | {s['usable_coverage']} | {s['process_cpu_s']} | {s['pipeline_wall_s']} | {s['latency_p50_ms']} / {s['latency_p95_ms']} |")
    L += ["", "Paired reductions (fixed minus adaptive, over fixed): "] + [f"- {c['input_id']}: pose calls {c['pose_calls_reduction_pct']}%, process CPU {c['process_cpu_reduction_pct']}%, pipeline wall {c['pipeline_wall_reduction_pct']}%" for c in out["comparisons"]]
    L += ["", "## VLM while tracking", "", "```json", json.dumps(out["vlm_contention"], indent=1), "```", "", "## Limitations", ""] + ["- " + x for x in out["limitations"]]
    (out_dir / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true"); ap.add_argument("--test"); ap.add_argument("--mode"); ap.add_argument("--vlm-active", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=BENCH)
    a = ap.parse_args()
    worker(a) if a.worker else main(a.out_dir.resolve())
