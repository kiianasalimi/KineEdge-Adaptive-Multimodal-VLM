"""The committed benchmark results still serve every field the story page (web/story.js) reads.

benchmarks/run.py renamed the per-run field peak_shape_error_deg_median -> shape_error_deg_median in Phase 1.
No page reads that per-run field; the summary field it feeds (median_shape_error_deg) kept its name.
"""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from kineedge.app import app

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"


def test_story_page_fields_present():
    res = TestClient(app).get("/api/results").json()
    assert res == json.loads(RESULTS.read_text(encoding="utf-8"))
    assert {"name"} <= set(res["model"]) and {"cpu", "note"} <= set(res["device"])
    comparison_keys = {"input_id", "rep_count_fixed", "rep_count_adaptive", "expected_reps", "pose_calls_reduction_pct"}
    assert all(comparison_keys <= set(c) for c in res["comparisons"])
    summary_keys = {"input_id", "mode", "reps", "expected_reps", "usable_coverage", "pose_calls", "process_cpu_s",
                    "latency_p95_ms", "median_shape_error_deg"}
    assert all(summary_keys <= set(s) for s in res["summary"])
    assert {"model", "runtime", "n", "cases"} <= set(res["vlm_eval"])


def test_no_reader_uses_the_old_per_run_field():
    root = RESULTS.parent.parent
    readers = [p for d in ("kineedge", "web", "benchmarks", "presentation") for p in (root / d).rglob("*")
               if p.suffix in {".py", ".js", ".html"}]
    assert [str(p.relative_to(root)) for p in readers if "peak_shape_error_deg_median" in p.read_text(encoding="utf-8")] == []
