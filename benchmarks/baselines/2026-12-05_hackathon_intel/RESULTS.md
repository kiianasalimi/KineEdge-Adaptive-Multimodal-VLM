# KineEdge benchmark results

Generated 2026-12-05T14:20:25 by `python benchmarks/run.py`. Device: Intel(R) Core(TM) Ultra 9 275HX, 31.4 GB RAM, pose on CPU.

| Clip | Mode | Pose calls / eligible | Reps found / hand count | Usable coverage | CPU s | Pipeline wall s | Pose p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| long_after_reference | fixed | 546 / 546 | 39 / 39 | 1.0 | 20.172 | 6.974 | 11.98 / 12.71 |
| long_after_reference | adaptive | 546 / 546 | 39 / 39 | 1.0 | 19.719 | 7.031 | 12.08 / 12.82 |
| sweat_independent | fixed | 90 / 90 | 8 / 8 | 1.0 | 2.766 | 1.155 | 11.94 / 12.52 |
| sweat_independent | adaptive | 90 / 90 | 8 / 8 | 1.0 | 2.828 | 1.127 | 11.62 / 12.41 |
| ants_no_person | fixed | 174 / 174 | 0 / 0 | 0.0 | 4.734 | 2.737 | 14.89 / 16.03 |
| ants_no_person | adaptive | 66 / 174 | 0 / 0 | 0.0 | 3.141 | 1.087 | 14.83 / 15.5 |

Paired reductions (fixed minus adaptive, over fixed): 
- long_after_reference: pose calls 0.0%, process CPU 2.2%, pipeline wall -0.8%
- sweat_independent: pose calls 0.0%, process CPU -2.2%, pipeline wall 2.4%
- ants_no_person: pose calls 62.1%, process CPU 33.7%, pipeline wall 60.3%

## VLM while tracking

```json
{
 "test": "long_after_reference",
 "mode": "fixed",
 "vlm_requests_during_run": 33,
 "vlm_latency_ms_median": 309.7,
 "gpu_mem_mib_max": 8008,
 "pose_latency_p50_ms_idle": 11.98,
 "pose_latency_p95_ms_idle": 12.71,
 "pose_latency_p50_ms_vlm_active": 13.45,
 "pose_latency_p95_ms_vlm_active": 14.19,
 "reps_idle": 39,
 "reps_vlm_active": 39,
 "expected_reps": 39,
 "note": "VLM requests issued back to back (worst case) from a thread in the same process; pose stays on CPU, VLM runs in LM Studio on the GPU"
}
```

## Limitations

- Public jumping-jack clips, not rehabilitation footage; small N (2 people, 3 clips); rep counts from a single machine-assisted pass, not independently verified.
- The first test clip shares its person and session with the reference, so it is not independent of calibration.
- Call-count and CPU-time reductions are not energy measurements.
- Continuous jumping jacks leave almost no rest, so little saving is expected on them; the no-person clip shows the idle case.
- Hardware is a high-end laptop, not an affordable edge device.
- Other work was active on the same machine during the final run (a second local copy of the app was being built and served), so CPU and latency figures may carry contention.
- VLM framing result is not stable: 5/8 in an earlier run (different MediaPipe/OpenCV versions) and 6/8 in this one; the obstruction case flipped. Rules scored 7/8 both times.

## Framing check (N=8): VLM 6, rules 7

| Image | Origin | Label | Rules | VLM | VLM ms |
|---|---|---|---|---|---|
| long_full | real frame | no_obvious_issue | no_obvious_issue | no_obvious_issue | 444.4 |
| sweat_full | real frame | no_obvious_issue | no_obvious_issue | no_obvious_issue | 380.2 |
| ants_floor | real frame, no person | person_outside_frame | person_outside_frame | person_outside_frame | 373.3 |
| long_empty_edge | derived: crop without person | person_outside_frame | person_outside_frame | person_outside_frame | 330.6 |
| long_crop_side | derived: crop cuts off left shoulder/arm | limb_cropped | limb_cropped | no_obvious_issue | 408.5 |
| long_crop_hip | derived: frame ends above hip | limb_cropped | limb_cropped | no_obvious_issue | 403.0 |
| long_dark | derived: darkened to 5% | insufficient_lighting | insufficient_lighting | insufficient_lighting | 386.6 |
| long_blocked | derived: opaque box over left shoulder/elbow | possible_obstruction | no_obvious_issue | possible_obstruction | 373.6 |

## Additional limitations

- Figures come from the offline runner at a 15 Hz candidate rate. Browser replay (half speed) counted 8 of 8 on the second clip in one run after a frame-encoding fix; before it, 5 and 7. Live camera accuracy is not measured.
- LM Studio logs VLM requests (prompts and replies; image data was truncated in the log checked).
