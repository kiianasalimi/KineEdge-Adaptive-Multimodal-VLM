# 02 — Technical Findings

Legend — **Severity**: Critical (undermines validity/core claim) · High · Medium · Low. **Status**: Confirmed (code evidence and/or executed probe) · Suspected (plausible, not verified) · Assumption.

Execution limits of this audit: the project's Python dependencies are not installed on this machine (no mediapipe/opencv/fastapi), and installation needs approval, so **the test suite, server and benchmarks were not run**. Probes P1–P6 below ran the numpy-only modules (`movement.py`, `reference.py`) on synthetic traces from a scratch script; no repository file was written. JS files pass `node --check`.

---

## A. AI models and model integration

| ID | Finding | Sev. | Status | Evidence |
|---|---|---|---|---|
| F-A1 | **The VLM does not influence any downstream decision.** In `/arm` its framing category is only rendered in the UI; it does not change scheduling, abstention, configuration, or recovery. In `/` it rephrases a rule-based cue that is already shown on screen and has a rule fallback. Neither role meets the requirement that the VLM be a "genuine component that influences the workflow". | Critical | Confirmed | `app.py:153-156` (result stored, returned, unused); `app.js:184-204` (display); `coach.py:304-321` |
| F-A2 | **On the one task the VLM has been evaluated on, it is worse than 20 lines of rules**: rules 7/8, Qwen 6/8 (5/8 in an earlier run); it missed both cropped-limb cases. A framing classifier whose inputs already include pose visibility is an inherently weak use of a VLM. | High | Confirmed (measured, N=8) | `benchmarks/RESULTS.md:49-60`, `framing.py` |
| F-A3 | **VLM is invoked continuously in the coach** (~every 3.5 s while coaching), contradicting "invoke selectively". The VLM call costs ~300–460 ms GPU time and an 8 GB GPU footprint (whole GPU measured) to produce one sentence. | High | Confirmed | `coach.js:125`; `results.json.vlm_contention` |
| F-A4 | Pose model: MediaPipe Pose Landmarker **Lite** float16, VIDEO mode, CPU, 1 person; 2D normalized x,y + visibility only. World landmarks (3D, metric-ish) and `presence` are discarded. | Medium | Confirmed | `pose.py:23-40` |
| F-A5 | VLM: LM Studio id `qwen3.5-4b`, reported Q4_K_M GGUF + BF16 mmproj; thinking disabled; temperature 0 for framing, 0.4 for coaching. Inference is real (no mocks outside tests). Model discovery calls `/models` on **every** request and every `/api/health`. | Low | Confirmed (code) / checkpoint unverified | `vlm.py:69-71,140-147,172-176` |
| F-A6 | Coach reaches into private `vlm._http` and duplicates request construction rather than going through the bounded `VLMWorker`, so the coach has no cooldown/busy accounting and its calls are not counted in `vlm.invocations`. | Medium | Confirmed | `coach.py:309-315` |
| F-A7 | Coach uses one VIDEO-mode landmarker for both video scanning (non-contiguous seeks) and live camera, with synthetic monotonic timestamps. VIDEO mode applies temporal tracking/smoothing that assumes contiguous frames; IMAGE mode is the correct mode for seeks. | Medium | Suspected (accuracy impact unmeasured) | `coach.py:158-162,253-260`; `coach.js:58-63` |
| F-A8 | Division of responsibilities is sound in principle (VLM never measures), but the *useful* VLM responsibilities from the vision — exercise/joint/view identification, configuration proposal, confirmation — are absent. | High | Confirmed | `features.py:8-9`; `reference.py:75` |

**Model suitability.** Pose Landmarker Lite is adequate for single-person, front-view, well-lit prototypes and is cheap (~12 ms p95 on the benchmark laptop). Candidates worth an *experiment* (not a blind swap): Pose Landmarker Full/Heavy (better accuracy, higher cost — directly relevant to an adaptive "model tier" policy), RTMPose/RTMO via ONNX (stronger accuracy/speed trade-off, more integration work), browser-side MediaPipe Tasks JS (moves pose to the client and makes computational adaptation end-to-end). For the VLM, the question is *task fit*, not size: a 2–4B local VLM is plausible for one-shot exercise understanding at Teach time; it is not justified for per-frame or per-3.5-s use.

## B. Movement-analysis algorithms

| ID | Finding | Sev. | Status | Evidence |
|---|---|---|---|---|
| F-B1 | Only **one feature** exists: 2D angle at the shoulder between hip and elbow vectors in pixel space. It measures frontal-plane arm elevation (abduction) from a front view; forward flexion is foreshortened and will under-read. The feature is labelled honestly ("not a clinical joint angle"). | High (scope) | Confirmed | `features.py:1,45` |
| F-B2 | No explicit temporal smoothing; relies on MediaPipe's internal VIDEO-mode filtering plus detector hysteresis. Acceptable for counting (P1) but not for trajectory comparison. | Low | Confirmed | `pipeline.py`, `features.py` |
| F-B3 | **Trajectory comparison conflates timing with shape.** Linear time normalisation + 32-point MAE: identical peak and duration but different up/down tempo gives 10–21° "shape error" (P3). The vision mentions DTW; none exists. | High | Confirmed (P3) | `movement.py:79-102` |
| F-B4 | Rep counting is robust to synthetic angle noise up to σ=12° (10/10 reps, 0 false interrupts, P1) and to 250 ms sampling on 600 ms reps (P4). This is a genuine strength. | — | Confirmed (synthetic) | `movement.py:11-76` |
| F-B5 | **Reference building is fragile and can mislead.** `_rest_window` requires a 400 ms window whose angle range ≤ 8°. Acceptance on a synthetic demo: σ=1° 50/50, σ=3° 38/50, σ=4° 20/50, σ=5° 10/50 (P6). Worse, when the pre-movement rest is noisy, the first steady window found is the *post*-movement rest, so the user is told "Movement too small" although they moved 105° (P6). | High | Confirmed (synthetic); real jitter level Suspected | `reference.py:30-40,53-60` |
| F-B6 | A reference is one single repetition; there is no averaging over several demos, no variability band, so per-rep "differences" cannot be distinguished from normal variability of the reference itself. | High | Confirmed | `reference.py:61-83` |
| F-B7 | Partial raises ≥50% of reference amplitude count as completed reps (P2). By design (peak delta reported separately) but should be explicit in UI/metrics. | Low | Confirmed | `movement.py:6` |
| F-B8 | Misleading live feedback: during every raise, until within 10° of the reference peak, the feedback text reads "Observed arm position is below the saved reference peak" — i.e. it is shown on every normal upward phase. | Medium | Confirmed | `pipeline.py:117-121` |
| F-B9 | Many unexplained constants: START/HIGH/FINISH 0.20/0.50/0.15, MAX_GAP 600 ms, MIN/MAX rep 300/15000 ms, STALE 400 ms, REST 400 ms/8°, MIN_AMPLITUDE 20°, AUTO_CAPTURE 30°, coach tolerances 18–25°, LEAN 9°, closeness `100 − 22·mean`, hold 900 ms, STABLE 700 ms. None are calibrated against data. | Medium | Confirmed | `movement.py:6-8`, `reference.py:21-23`, `pipeline.py:11-12`, `coach.py:25-35,72` |
| F-B10 | Coach comparison is **non-personalised**: fixed per-joint tolerances, a heuristic closeness score, and cue text that assumes the target was filmed from the same viewpoint, scale and mirroring as the user. A mirrored trainer video swaps left/right cues. | High | Confirmed (logic) / mirroring impact Suspected | `coach.py:29-73` |
| F-B11 | Coach held-pose extraction (`extract`) is heuristic (ignores worst joint, neutral-pose filter, max 6 poses). Sensible for a demo, unevaluated. | Medium | Confirmed | `coach.py:76-119` |
| F-B13 | **Coach praise filter never worked.** The regex meant to block praise while joints are off contained literal backspace bytes (0x08) instead of `\b`, so it matched nothing; the documented guarantee "no praise while joints are off" (README, presentation) was false. Found while writing characterization tests in Phase 1. **Fixed in Phase 1** (`coach.py:283-285`), regression tests added. | High | Confirmed, fixed | `git show main:kineedge/coach.py` line 283 |
| F-B14 | Coach single-pose re-arm threshold is hard to reach: closeness is the mean error over up to 9 angles, so dropping both arms 90° out of an arms-raised stretch still scores 71%, above the 65% re-arm threshold; the stretch does not count again until more of the body changes. Pinned by a characterization test, not fixed (coach redesign depends on D-01). | Medium | Confirmed (Phase 1 test) | `coach.py:72,173-174`; `tests/test_coach.py` |
| F-B15 | Coach cue ordering on ties is by cue text, descending (so "right" precedes "left"); arbitrary but harmless. | Low | Confirmed | `coach.py:73` |
| F-B12 | Extending to new exercises currently needs new code in `features.py`, `reference.py` (exercise id, view), `pipeline.py` (FEEDBACK texts mention shoulder/elbow/hip), and the UI. The underlying *mechanisms* (1-D signal → hysteresis rep detector → reference-relative comparison) are exercise-agnostic if the 1-D signal is configurable. | — | Confirmed | as cited |

**Limitation attribution.** Model: 2D landmarks, Lite accuracy, single person. Camera: one viewpoint, no depth, mirroring. Algorithm: single feature, no alignment, single-demo reference, rest-window heuristic. Task definition: "approved exercise" is not represented anywhere — there is no exercise specification object.

## C. Adaptive inference and decision-making

| ID | Finding | Sev. | Status | Evidence |
|---|---|---|---|---|
| F-C1 | **The scheduler never adapted on any clip with a person.** `scheduler_transitions = 0` for all 6 adaptive runs on the two person clips; pose calls identical to fixed (546/546, 90/90). The only saving (62%) is on a clip with **no person** (ants). | Critical (for the efficiency claim) | Confirmed (measured) | `results.json` runs; `RESULTS.md:7-17` |
| F-C2 | The no-person saving could be obtained by a trivial presence gate; it is not evidence that motion-adaptive scheduling helps during exercise. The benchmark clips (continuous jumping jacks) contain almost no rest, so the hypothesis was never tested where it matters (rest between reps/sets). README discloses this. | High | Confirmed | `manifest.json`, README.md:190 |
| F-C3 | Decisions actually made: (1) pose due or skipped from motion fraction, rep-active flag, and a 2-s reacquire window; (2) abstain on invalid/stale observation; (3) auto-VLM after 2 s unassessable. Signals: pixel-difference fraction, landmark visibility, detector phase. That is a reasonable deterministic FSM; it is simple, not simplistic. | — | Confirmed | `scheduler.py:56-72`, `pipeline.py:61-146` |
| F-C4 | Movement onset is handled well: the motion meter runs at the full 15 Hz candidate rate even in rest, and a due-check at active period fires immediately, so onset latency ≤ one candidate period (~66 ms). | — | Confirmed (code) | `pipeline.py:68-76`, `scheduler.py:68-71` |
| F-C5 | Motion threshold (0.4% of 96×72 pixels changing by >12 grey levels) is extremely sensitive; webcam noise, auto-exposure, compression or a moving background likely keep the scheduler permanently "active" in real use. | High | Suspected (consistent with F-C1) | `scheduler.py:16-17,32-37` |
| F-C6 | **Savings are not end-to-end.** The browser JPEG-encodes (synchronously) and uploads every frame at ~15 fps, and the server decodes and motion-scores each; only the ~12 ms pose call is skipped. Capture, encode, HTTP, decode costs are paid regardless. | High | Confirmed | `app.js:106-128`, `app.py:137-140` |
| F-C7 | Stale-observation reuse: skipped frames re-report the last observation as "usable" for up to 400 ms (angle displayed), flagged by `fresh: false`. Acceptable, but downstream consumers must respect `fresh`. | Low | Confirmed | `pipeline.py:99-125` |
| F-C8 | Teach sessions are always fixed-rate (UI hard-codes it); the adaptive mode only exists in practice. | Low | Confirmed | `app.js:68` |
| F-C9 | The main page (`/`) has **no** adaptive behaviour at all: pose on every frame (~12 Hz), VLM every ~3.5 s. The product users see first demonstrates none of the three adaptation dimensions except a weak form of personal targets. | Critical | Confirmed | `coach.js:106-130`, `coach.py:154-186` |
| F-C10 | VLM invoked at a sensible point in `/arm` (after persistent unreliability, with cooldown, one in flight) — but its answer is not used (F-A1). | — | Confirmed | `app.py:151-155`, `vlm.py:124-189` |

**Verdict:** the adaptive mechanism is a real, correctly engineered mechanism, but there is **no measured evidence that it adapts during exercise**, and the user-facing product does not use it. It currently *presents* adaptation more than it *demonstrates* it.

## D. Software architecture and engineering quality

| ID | Finding | Sev. | Status | Evidence |
|---|---|---|---|---|
| F-D1 | Two parallel engines (Pipeline vs coach) with duplicated concepts (angles, visibility checks, skeleton drawing, beeps, jpeg encoding, VLM calls). | High | Confirmed | `coach.py` vs `pipeline.py`; `coach.js` vs `app.js` |
| F-D2 | Coach uses a **process-global singleton** (`S = State()`): one target set, one pose backend, one step/rep counter for all tabs/users; state is shared across scan and live coaching. | High | Confirmed | `coach.py:122-151` |
| F-D3 | Race: `advice()` reads `S.frame`, `S.cues`, `S.step`, `S.poses` without `S.lock` while frames mutate them concurrently in the threadpool. | Medium | Confirmed (code) | `coach.py:295-306` |
| F-D4 | `_scan` runs the full coaching state machine (`_frame`) on every scan frame, mutating step/reps/hold of old targets. | Low | Confirmed | `coach.py:253-254` |
| F-D5 | Coach store: non-atomic `write_text`, path not configurable (unlike `KINEEDGE_REF_DIR`), images base64 in a single JSON. | Low | Confirmed | `coach.py:24,145-148` |
| F-D6 | No consent gate on the coach (Arm lab requires it). Coach stores pictures of the user and third-party video frames. | Medium | Confirmed | `coach.html`, `coach.py:214-222` |
| F-D7 | Configuration is module-level constants + a few env vars read at import time; no config object, no per-exercise config. | Medium | Confirmed | as cited |
| F-D8 | Data contracts are implicit dicts (frame result has ~25 keys); no Pydantic response models; UI couples to field names. | Medium | Confirmed | `pipeline.py:124-144` |
| F-D9 | No logging (only in-memory VLM log/history). Errors are swallowed into strings. | Medium | Confirmed | `vlm.py:181-184` |
| F-D10 | Reproducibility: no lockfile; opencv implicit; Windows-only benchmark helpers (`powershell`, `nvidia-smi`); pose model downloaded from a `latest` URL (SHA recorded only in results). | Medium | Confirmed | `requirements.txt`, `run.py:72,129-133`, README.md:116 |
| F-D11 | `vlm.invocations += 1` outside the lock; `vlm.history` cleared by assignment from another thread. Benign in practice. | Low | Confirmed | `vlm.py:177`, `app.py:217-220` |
| F-D12 | `/api/health` loads the pose model synchronously until it succeeds and does a blocking HTTP call to LM Studio on every request. | Low | Confirmed | `app.py:81-93` |
| F-D13 | Security posture is good for a local app: TrustedHost (DNS-rebinding), cross-origin refusal, CSP, loopback VLM, no proxies, upload size limits, ID regex. Keep it. | — | Confirmed | `app.py:31-78`, `vlm.py:53-59` |
| F-D14 | Test coverage: 0 tests for `coach.py` (326 lines, main page); no frontend tests; no integration test with the real pose model in CI. | High | Confirmed | `tests/` |
| F-D15 | Dense one-line JS (multiple statements per line, global mutable flags) makes UI state hard to reason about; no build/lint. | Low | Confirmed | `web/*.js` |
| F-D16 | `.gitignore` ignored `/docs`. **Resolved 2026-12-06 (D-00):** only `docs/post_hackathon_review/` is now tracked. | Low | Confirmed, resolved | `.gitignore:11-13` |
| F-D17 | FastAPI 0.165.1 ships OpenTelemetry hooks (`fastapi/telemetry`), enabled by default for tracing/metrics/logs against the global providers, with OTLP export possible via `FASTAPI_OTEL_AUTO_CONFIGURE=true`. Only `opentelemetry-api` is installed (no SDK, no exporter), so nothing is exported today. **Mitigated in Phase 2:** `app.py` passes `telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False}`; test added | Low (privacy hardening) | Confirmed (code reading; no network capture) | `.venv/.../fastapi/applications.py:1040-1053`, `telemetry/_runtime.py:86-127`; `app.py` |
| F-D18 | Process RSS does not return to its earlier level after pose backends are closed: 30 create/close cycles of 4 sessions level off at ~530–620 MiB on the M3, with the Python heap flat at 31.4 MiB (tracemalloc). Bare `PoseBackend` create/close shows the same pattern, so it comes from MediaPipe's native allocations, not KineEdge state. Bounded, not a growing leak in the measured range | Low–Medium (long-running server) | Confirmed (measured, M3) | `benchmarks/memory.py`, `baselines/2026-12-06_m3_phase2/memory.json` |

**Phase 2 status (2026-12-06):** F-D7 resolved (`config.py`: one `Settings` object; env vars read once). F-D9 partly resolved (JSON-line event log; VLM errors still returned as strings). F-D8 partly resolved (wire contract pinned by `tests/test_api_contract.py`; no pydantic response models, see 07 §14). Arm Lab sessions are isolated in `sessions.py` with idle expiry and shutdown cleanup; F-D2/F-D3 (coach singleton and races) remain by decision D-12 until the coach is removed in Phase 4. F-B12 resolved for the engine: a new exercise is a spec file (squat added without engine code); UI and VLM framing prompt are still arm-specific.

**Acceptable prototype shortcuts:** vanilla JS, single process, JSON files, LM Studio as runtime, one exercise. **Must fix before further development:** F-D1/F-D2 (one engine, per-session state), F-D14 (tests for anything kept), F-D10 (reproducible cross-platform setup).

## E. UI/UX and product experience

| ID | Finding | Sev. | Status | Evidence |
|---|---|---|---|---|
| F-E1 | Two products, three pages, inconsistent naming ("Coach", "Arm lab", "Movement studio", "Studio", "The story"); story page links to the wrong product. | High | Confirmed | `coach.html:18`, `index.html:5,11,14`, `story.html:6,12,29,60` |
| F-E2 | Developer/benchmark information exposed to end users: scheduler mode selector, frame/pose-call strip, VLM prompt/raw reply/tokens, benchmark evidence tables, "What Qwen sees" image. Useful for a demo, wrong for a product. | Medium | Confirmed | `index.html:68-69,76-83`, `app.js:166,200-201`, `coach.html:36` |
| F-E3 | Feedback is mostly instructional ("raise past the blue line") or numeric deltas; the per-rep summary is a dense table; there is no plain-language session summary. | Medium | Confirmed | `app.js:137-147,237-242` |
| F-E4 | Uncertainty communication is a strength in `/arm` (red "CANNOT ASSESS" veil with reason, joint chips); weaker in `/` (closeness 0% + "step back"). | — | Confirmed | `app.js:165`, `coach.py:58-59` |
| F-E5 | Accessibility: focus-visible outlines and reduced-motion are present; `aria-live` on feedback. Gaps: canvas-only skeleton with no text alternative of which joint is off in `/arm`; colour-coded meter marks (black/blue/red) without labels; spoken output only via OS voices with Windows-specific voice names. | Medium | Confirmed | `app.css:36,78`, `index.html:33-34`, `coach.js:9` |
| F-E6 | Visual language: neo-brutalist (acid yellow, hard shadows, Anton display). Coherent and distinctive, but fonts are not bundled (CSP `default-src 'self'`, no `@font-face`), so macOS renders Impact/Arial fallbacks; acid-on-video skeleton strokes can be low-contrast on bright scenes. | Low | Confirmed (fonts) / Suspected (contrast) | `app.css:1-2` |
| F-E7 | Consent UX differs between pages (checkbox in `/arm`, none in `/`). | Medium | Confirmed | as cited |
| F-E8 | Presentation deck is a separate artefact and honestly labels its simulation ("Illustrative workload simulation · not experimental data"). Keep separate from the app. | — | Confirmed | presentation HTML |

## F. Arm Lab
See 03_ARM_LAB_ANALYSIS.md. Key finding: **Arm Lab's backend is the original Teach & Repeat core**; its page is what should go.

## G. Evaluation
See 04_EVALUATION_REVIEW.md. Key findings: efficiency claim unsupported during exercise (F-C1); labels machine-assisted and partly non-blind; reference not independent; no movement-quality ground truth; VLM eval N=8 with synthetic edits; coach not evaluated.

## H. Product positioning and novelty
- **Problem:** practising an already-prescribed exercise alone, with no feedback on what you actually did. Real and relevant (home exercise adherence/quality), but crowded (Kaia, Hinge, Sword, many fitness apps).
- **Genuine technical contributions available:** (1) *personal-reference* comparison with explicit abstention; (2) *measured* adaptive compute with a quality-vs-cost trade-off; (3) a VLM used for one-shot **semantic configuration** (what exercise, which joints, which view) that is validated and then *drives* a deterministic analysis pipeline — "VLM as compiler, pose as runtime". (3) is the most distinctive and is currently missing.
- **Ordinary engineering features:** skeleton overlay, TTS, closeness bars, rep counters, video pose extraction.
- **Weaknesses:** VLM is ornamental today; adaptation unproven; one exercise; the main page is a generic pose-matching coach.
- The concept remains meaningful **if** the project is re-centred on Teach & Repeat with VLM-driven configuration and honest evaluation.

---

## Probes (executed, synthetic, read-only)
Script: scratch `probe_movement.py` importing `kineedge.movement` and `kineedge.reference` with numpy 2.4 (project pins 1.26; these modules use only basic numpy).

| Probe | Result |
|---|---|
| P1 noise σ∈{0,2,5,8,12}°, 10 reps × 3 seeds | 10/10 reps, 0 interrupts in every case |
| P2 partial raise at 30/45/55/70% of amplitude | 0, 0, 5/5, 5/5 reps counted |
| P3 same peak & duration, up-phase fraction 0.5/0.35/0.2 | shape error 0.0 / 10.1 / 21.2° |
| P4 600 ms reps sampled every 66/133/250 ms | 5/5 in all cases |
| P5 `build_reference` cost, n=200/600/2000 | 0.14 / 0.49 / 3.5 ms per call (not a bottleneck) |
| P6 reference acceptance, 50 seeds, σ=1/2/3/4/5° | 50, 49, 38, 20, 10 accepted; failures split between "No steady starting position" and misleading "Movement too small" |

These test **logic only**; they are not evidence of real-world accuracy.
