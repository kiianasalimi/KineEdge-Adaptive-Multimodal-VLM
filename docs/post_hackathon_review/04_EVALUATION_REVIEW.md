# 04 — Evaluation Review

## 1. Existing experiments

| Experiment | Script | Executed? | Nature of numbers |
|---|---|---|---|
| Fixed vs adaptive scheduling, 3 clips × 2 modes × 3 repeats | `benchmarks/run.py` | Yes (2026-12-05 14:20, Windows, Core Ultra 9 275HX) | **Measured** (`results.json` has 18 raw runs) |
| VLM contention (back-to-back VLM while tracking) | `run.py` (`--vlm-active`) | Yes, 1 run | Measured, n=1 |
| Framing classification, VLM vs rules, 8 images | `benchmarks/vlm_eval.py` | Yes (2 runs reported: 5/8, 6/8) | Measured, N=8 |
| API smoke test with real clips | `benchmarks/smoke_api.py` | Unknown (prints only, no stored output) | — |
| Calibration contact sheets | `benchmarks/probe.py` | Unknown | Used to create labels |
| Browser replay rep counts (8/8, earlier 5 and 7) | none | Reported in `RESULTS.md:64` | Anecdotal, no artefact |
| Presentation "workload simulation" | presentation JS | — | **Simulated**, labelled as such |
| Presentation "one real coach exchange" (463 ms) | none | Reported | Single sample, labelled as such |
| Full-body coach accuracy / sentence quality | none | **Not executed** | Disclosed as missing |
| Unit tests (23 cases) | `tests/` | Not run in this audit (deps missing) | Logic only |

Nothing found is fabricated or hard-coded as a result; the hackathon documents are notably candid about limitations. The problem is **what the evidence can support**, not honesty.

## 2. Validity of existing results

| Claim | Supported? | Why |
|---|---|---|
| "62.1% fewer pose calls when nobody is in view" | Yes, narrowly | Measured; but a presence gate would achieve the same; one clip of ants |
| Adaptive scheduling saves compute **during exercise** | **No** | 0 transitions, identical calls on both person clips (F-C1) |
| Adaptive keeps quality (39/39, 8/8) | Trivially | Because adaptive ≡ fixed on these clips |
| Rep counting accuracy 47/47 | Weakly | Labels machine-assisted in a single pass, not by a person; `sweat` label corrected **after** seeing system output (`manifest.json:45`); long clip shares person/session with the reference (`manifest.json:15`); jumping jacks are high-amplitude, easy reps |
| Movement comparison quality ("shape error ~8°") | **Not evaluated** | No ground truth for movement differences; metric conflates timing (F-B3) |
| VLM framing usefulness | Negative | Rules 7/8 > VLM 6/8; 4/8 images synthetic edits; labels by construction; result unstable across runs |
| VLM does not hurt pose latency (p95 12.7→14.2 ms) | Plausible | n=1 run, other workloads active on machine (`RESULTS.md:46`) |
| Coach quality | Not claimed | Disclosed |
| Energy | Not claimed | Disclosed correctly |

## 3. Baseline weaknesses
- Fixed baseline at 15 Hz equals the adaptive *active* rate, so adaptive can only ever reduce calls — fine — but a fairer set of baselines is: fixed 15 Hz, fixed 7.5 Hz, fixed 4 Hz, presence-gated, and adaptive. Without the low fixed rates we cannot tell whether 15 Hz is necessary at all.
- Motion meter cost is charged to both modes (fair), but frame capture/encode/upload/decode is excluded from the offline runner (so end-to-end cost in the app is unknown — F-C6).
- CPU time includes video decoding (disclosed).
- No baseline for the VLM's role in coaching (rule sentence only vs VLM sentence) — the obvious A/B.
- Framing baseline is reasonable, but the VLM is given no pose information, while rules are given landmarks — an apples-to-oranges comparison that favours rules; neither is evaluated against the actual downstream need (does the user fix the problem?).

## 4. Calibration vs evaluation separation
- Reference taken from `jj_long` 0–2400 ms; test `long_after_reference` starts at 2350 ms of the **same clip** (50 ms overlap). Disclosed, but it means only `sweat_independent` (8 reps, 6 s, one person) is independent.
- Thresholds/constants (F-B9) were tuned during development on the same clips (`probe.py` exists for this); no held-out set.

## 5. Missing experiments
1. Adaptive scheduling on realistic sessions **with rests** (between reps and sets, set-up time, walking in/out of frame).
2. Quality–cost curves across fixed rates and policies (rep F1, timing error vs pose calls).
3. End-to-end cost in the real app (browser encode + network + server), not only pose calls.
4. Movement-difference detection: controlled deviations (reduced ROM, faster/slower tempo, compensation) recorded deliberately, with known labels.
5. Angle accuracy against a reference measurement (goniometer or marker-based / IMU, or at least a 3D dataset).
6. Viewpoint, distance, lighting, occlusion, clothing robustness.
7. VLM tasks that matter: exercise identification, relevant-joint selection, view/posture classification, configuration proposal accuracy, and whether the system's final configuration is correct after validation.
8. Abstention quality: precision/recall of "cannot assess" against human-judged assessability.
9. Coaching sentence quality (if VLM phrasing is kept): faithfulness to measured cues, no hallucinated corrections, latency — scored by blinded raters or a rubric.
10. Cross-hardware runs (the user's Mac, a low-end laptop).

## 6. Recommended datasets and protocol

### Public datasets (to investigate; licences must be checked before use)
> Descriptions below are from the reviewer's background knowledge and were **not verified online in this session**. Confirm content, access terms and licence before planning around any of them.

| Dataset | Content | Fit | Caveats |
|---|---|---|---|
| **UI-PRMD** (Univ. of Idaho, physical rehab movements) | 10 rehab exercises, 10 subjects, correct + incorrect executions, Vicon & Kinect skeletons | Correct/incorrect labels are directly relevant to "difference from reference" | Skeleton-only (no RGB) → tests algorithms, not the pose model |
| **KIMORE** | 5 low-back rehab exercises, healthy + patients, RGB-D + Kinect skeleton + clinical scores | RGB available; quality scores | Access by request; clinical scores ≠ observable-difference labels |
| **IRDS / similar rehab sets** | Kinect skeletons of rehab exercises | Algorithms | Skeleton only |
| **Fit3D** / **AIFit** | Fitness exercises with 3D ground truth from mocap | Angle accuracy, rep segmentation | Licence restrictions, gym exercises |
| **RepCount / Countix** | Videos with repetition counts | Rep counting at scale | Generic actions, not rehab; labels are counts only |
| **Penn Action / MM-Fit** | Exercise videos / multimodal (MM-Fit has video + IMU) | Rep counting, multi-sensor | Not rehab |

None is a perfect match for "personal reference vs own practice", so a **small, self-recorded, consented protocol dataset** is still needed.

### Self-recorded protocol dataset (recommended core)
- 5–10 volunteers (consented, non-patients), 4–6 exercises from a fixed list (e.g. shoulder abduction, shoulder flexion, sit-to-stand, squat, heel raise, elbow flexion), 2 viewpoints (front, 45°), 2 lighting conditions.
- Per exercise: 1–3 teach demos; practice sets with **scripted deviations** (≈70% ROM, 2× slower, faster, trunk lean compensation, pauses/rests, walking out of frame).
- Labels by a person, **blind to system output**, with a second annotator on ≥20% for agreement (Cohen's κ / ICC).
- Strict split: calibration/tuning subjects vs held-out evaluation subjects.

## 7. Proposed metrics
| Area | Metric |
|---|---|
| Rep counting | Count MAE, off-by-one rate; event-level precision/recall/F1 of rep start/end within tolerance |
| Phase detection | Boundary timing error (ms) |
| Angle / trajectory | Angle MAE vs reference measurement; DTW distance; ROM error |
| Difference detection | Precision/recall of scripted deviations (ROM, tempo, compensation) |
| Abstention | Valid-observation coverage; abstention rate; abstention precision/recall vs human assessability; false-feedback rate under occlusion |
| Robustness | Above metrics stratified by viewpoint, lighting, occlusion, distance |
| Compute | Pose calls, VLM calls, end-to-end latency (p50/p95), CPU/GPU utilisation, peak RSS / GPU memory, browser CPU, frames uploaded |
| VLM tasks | Accuracy / macro-F1 for exercise id, view, posture; joint-set Jaccard; configuration validity rate; latency |
| Energy | Only if measured (e.g. `powermetrics` on macOS, RAPL/Intel Power Gadget, external meter) |

Report **quality-vs-cost** jointly (Pareto plot), with paired comparisons per recording and bootstrap confidence intervals; do not report single percentage savings without the quality on the same runs.

## 8. Reproducibility requirements
- Lock dependencies (uv lockfile), pin opencv, record OS/CPU/GPU programmatically and cross-platform.
- Pin and checksum the pose model and the VLM (GGUF filename + SHA + runtime version).
- Store per-frame landmark caches so algorithm experiments are deterministic and fast, separate from model-inference timing experiments.
- Version the dataset manifest (clip SHA, licence, consent, split, annotator, blind flag).
- One command per experiment; outputs are raw per-run JSON + generated tables; never hand-edited.
- Fixed seeds; repeat runs; report variance.
- Keep the honest-limitations section in every generated report (the current practice is good).

## 9. Unresolved limitations (status updated 2026-12-06, after Phase 2)

These are open and must be stated wherever results are quoted (README carries a short version).

1. **Real-video benchmarks: partly resolved.** The three public clips were downloaded (D-16, provenance checked) and the benchmark was re-run on the Apple M3 (8 GB) for the hackathon code (`main` @ `a636ed8`), Phase 1 (`cb4e98e`) and Phase 2 (working tree):
   - `benchmarks/parity.py --compare`: per-frame decisions (pose call or skip, tracking state, reason code, phase, repetition and interruption counts, observed angle) are **identical** for all three versions, in both scheduler modes, on all three clips. The rebuilt reference is identical too (rest 23.63°, peak 150.6°, 734 ms), so the Phase 1 reference change did not alter the benchmark.
   - Pose calls and repetition counts equal the published Intel/Windows run: 546/39, 90/8, 174 (fixed) and 66 (adaptive)/0.
   - Timings are machine-specific (M3: pose p50 ≈ 8 ms vs 12 ms on the Intel PC) and are kept apart in `benchmarks/baselines/`.
   - **Still open:** the VLM-while-tracking (contention) measurement was not repeated (no LM Studio on the M3; to be run on the teammate's PC, D-18). All of §2–§4 still applies: three jumping-jack clips, machine-assisted counts, the long clip shares its person with the reference, and the scheduler still never adapts on clips with a person (F-C1).
2. **The VLM has not been validated for any task the product needs.** The only evaluation is the 8-image framing check (6/8 vs 7/8 for rules; labels machine-assisted, 4 images edited). There is no evaluation of exercise identification, view/side/posture classification, or configuration proposals (the role approved in D-04), and coaching sentences were never scored. Phase 1 found that the coach's praise filter never worked (F-B13), so any earlier impression of coaching quality is unsupported. Phase 2 only defines the proposal schema; it does not evaluate anything.
3. **No movement-quality ground truth** and **no independent repetition labels** (see §2, §4).
4. **No rehabilitation-like or self-recorded data** (D-08 proposed). The experimental squat spec is tested on synthetic landmarks only.
5. **Unit tests are synthetic.** Coverage (92% of `kineedge/`, 96.5% of the core movement modules after Phase 2) measures exercised code, not real-world accuracy. Golden traces freeze the current behaviour, which is evidence of *no change*, not of correctness.
