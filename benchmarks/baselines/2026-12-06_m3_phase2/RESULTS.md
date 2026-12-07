# KineEdge benchmark results

Generated 2026-12-06T16:15:33 by `python benchmarks/run.py`. Device: Apple M3, 8.0 GB RAM, pose on CPU.

| Clip | Mode | Pose calls / eligible | Reps found / hand count | Usable coverage | CPU s | Pipeline wall s | Pose p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| long_after_reference | fixed | 546 / 546 | 39 / 39 | 1.0 | 12.546 | 5.157 | 8.17 / 8.48 |
| long_after_reference | adaptive | 546 / 546 | 39 / 39 | 1.0 | 12.728 | 5.217 | 8.23 / 8.76 |
| sweat_independent | fixed | 90 / 90 | 8 / 8 | 1.0 | 1.898 | 0.866 | 8.22 / 8.87 |
| sweat_independent | adaptive | 90 / 90 | 8 / 8 | 1.0 | 1.879 | 0.859 | 8.19 / 8.47 |
| ants_no_person | fixed | 174 / 174 | 0 / 0 | 0.0 | 2.453 | 1.593 | 7.87 / 8.34 |
| ants_no_person | adaptive | 66 / 174 | 0 / 0 | 0.0 | 1.516 | 0.715 | 7.9 / 8.25 |

Paired reductions (fixed minus adaptive, over fixed): 
- long_after_reference: pose calls 0.0%, process CPU -1.5%, pipeline wall -1.2%
- sweat_independent: pose calls 0.0%, process CPU 1.0%, pipeline wall 0.8%
- ants_no_person: pose calls 62.1%, process CPU 38.2%, pipeline wall 55.1%

## VLM while tracking

```json
{
 "status": "failed",
 "error": "worker failed: h64-none/lib/python3.12/urllib/request.py\", line 492, in _call_chain\n    result = func(*args)\n             ^^^^^^^^^^^\n  File \"/Users/kiana/.local/share/uv/python/cpython-3.12.13-macos-aarch64-none/lib/python3.12/urllib/request.py\", line 1373, in http_open\n    return self.do_open(http"
}
```

## Limitations

- Public jumping-jack clips, not rehabilitation footage; small N (2 people, 3 clips); rep counts from a single machine-assisted pass, not independently verified.
- The first test clip shares its person and session with the reference, so it is not independent of calibration.
- Call-count and CPU-time reductions are not energy measurements.
- Continuous jumping jacks leave almost no rest, so little saving is expected on them; the no-person clip shows the idle case.
- Results describe one machine only (see device); no range of edge devices was measured.
- Figures come from this offline runner, not the browser; live camera accuracy is not measured.
- LM Studio logs VLM requests (prompts and replies; image data was truncated in the log checked).
