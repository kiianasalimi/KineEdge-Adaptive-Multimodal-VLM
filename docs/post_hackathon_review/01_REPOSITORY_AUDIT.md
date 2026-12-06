# 01 — Repository Audit

Baseline audited: `main` @ `a636ed8` (identical to `development/post-hackathon` at creation). Working tree was clean, no stashes, no untracked files.

## 1. Repository structure and component map

| Path | Lines/size | Responsibility | Status |
|---|---|---|---|
| `kineedge/app.py` | 265 | FastAPI app, loopback guards, Arm-lab session API, VLM endpoints, references API, results API, page routes (`/`, `/arm`, `/story`), static mount | Working; mixes two products |
| `kineedge/pipeline.py` | 185 | Per-session processing: scheduling → pose → observation → rep detection → feedback; also used by benchmark runner | Core of original vision; Arm-lab only |
| `kineedge/scheduler.py` | 72 | `MotionMeter` (frame differencing at 96×72) and fixed/adaptive `Scheduler` | Working; never leaves "active" on real person clips |
| `kineedge/pose.py` | 45 | MediaPipe Pose Landmarker Lite (VIDEO mode, CPU, 1 person) adapter | Working |
| `kineedge/features.py` | 48 | One feature: 2D hip–shoulder–elbow angle with visibility/frame gating | Single exercise only |
| `kineedge/movement.py` | 102 | `RepDetector` hysteresis state machine; time-normalised 32-pt MAE comparison | Robust counting; comparison conflates timing/shape |
| `kineedge/reference.py` | 134 | Build/validate/save/load/delete personal reference JSON | Working; fragile with noisy demos |
| `kineedge/framing.py` | 24 | Rule baseline for framing categories | Used only by `vlm_eval.py` and tests |
| `kineedge/vlm.py` | 189 | Loopback-only OpenAI-compatible client to LM Studio, framing prompt + JSON schema, bounded worker (1 in flight, 6 s cooldown) | Real inference; output display-only |
| `kineedge/coach.py` | 326 | Full-body coach: 9 angles, held-pose extraction from video, closeness score, hold/rep state machine, VLM advice sentence; **global singleton state** | Main page; untested, unbenchmarked |
| `web/coach.html/.js` | 38+138 | Full-body coach UI (served at `/`) | Main entry point |
| `web/index.html` + `web/app.js` | 89+258 | "Movement studio / Teach. Repeat." UI (served at `/arm`, labelled "Arm lab") | Original vision UI |
| `web/story.html/.js/.css` | | In-app scroll story describing the Arm-lab concept | Links to `/` (now the coach) — inconsistent |
| `web/common.js`, `web/app.css` | | Shared helpers (`$`, `api`, evidence tables), shared neo-brutalist styling | |
| `benchmarks/run.py` | 220 | Paired fixed-vs-adaptive offline runner (subprocess per run, 3 repeats) + VLM contention run; writes `results.json`, `RESULTS.md` | Windows-only helpers (`powershell`, `nvidia-smi`) |
| `benchmarks/vlm_eval.py` | 59 | 8-image framing evaluation, VLM vs rules | N=8, labels by construction |
| `benchmarks/smoke_api.py`, `vlm_smoke.py`, `probe.py` | | Manual smoke/calibration scripts | Not automated |
| `benchmarks/manifest.json` | | Clip list, expected reps, notes on label provenance | Discloses non-blind labels |
| `benchmarks/results.json`, `RESULTS.md` | | Measured results (Windows laptop, 2026-12-05) | Real measurements; limited validity |
| `tests/test_core.py`, `tests/test_api.py` | 15 + 2 test functions (23 cases with parametrisation) | Synthetic unit tests for Arm-lab modules + API guards | No coach tests |
| `presentation/KineEdge_Presentation.html` | 1028 | Self-contained pitch deck (also published externally) | Separate experience; contains a labelled simulation |
| `media/*.mp4, *.gif` | 12.5 MB | Presentation video/preview | Committed binaries |
| `requirements.txt` | 7 pins | mediapipe 0.10.21, numpy 1.26.4, fastapi, uvicorn, psutil, pytest, httpx | No opencv pin (transitive), no lockfile, test deps mixed with runtime |
| `.gitignore` | | Ignores `local_data/`, `*.task`, `*.mp4` (except media), **`/docs`** | `/docs` blocked committing this review (narrowed under D-00, 2026-12-06) |

Not in repo (expected locally): `local_data/models/pose_landmarker_lite.task`, `local_data/clips/*.webm`, `local_data/references/`, `local_data/coach_poses.json`, `local_data/bench_reference.json`, `.venv`.

## 2. Entry points and launch
- Server: `uvicorn kineedge.app:app --host 127.0.0.1 --port 8000` (README.md:129).
- External dependency: LM Studio serving `qwen3.5-4b` on `127.0.0.1:1234` (README.md:122-123); optional — app degrades to rules.
- Pages: `/` coach (`app.py:250-252`), `/arm` Arm lab (`app.py:255-257`), `/story` (`app.py:260-262`), `/static/*`.
- Benchmarks: `python benchmarks/run.py`, `python benchmarks/vlm_eval.py` (need local clips).
- Tests: `pytest -q`.

## 3. Execution paths

### 3a. Full-body coach (`/`) — the current main experience
1. Browser grabs a ≤640 px JPEG every ~80 ms (`web/coach.js:106-130`) and POSTs `/api/coach/frame`.
2. `coach._frame` (`coach.py:154-186`) lazily creates **one shared** `PoseBackend`, runs pose on **every** frame, computes up to 9 angles (`measure`, `coach.py:38-52`), compares with the current target (`differences`, `coach.py:55-73`), runs the hold/step/rep state machine.
3. Every ~3.5 s while coaching and not speaking (`coach.js:125`) the browser calls `/api/coach/advice` → `coach.advice` (`coach.py:295-326`) sends target|current image pair + rule cues to Qwen, gets one sentence; replaces it by the rule cue if banned words/praise-while-wrong/failure.
4. Browser speaks the sentence with `speechSynthesis` (`coach.js:6-11`).
- Target creation: video scan (`coach.js:53-69` → `/api/coach/scan` → `coach._scan` → `extract`) or 5-s timer capture (`/api/coach/capture`). Saved to `local_data/coach_poses.json` (images included).

### 3b. Arm lab / Teach & Repeat (`/arm`)
1. Consent checkbox → camera or local video (`app.js:46-62`).
2. Preview session (`mode=preview`) shows required-joint chips.
3. Teach: `POST /api/session {mode: teach, scheduler: "fixed"}` (`app.js:67-68`, teach always fixed). Frames at ≤15 fps (`app.js:106-128`) → `Pipeline.process` (`pipeline.py:61-146`). Auto-captures when samples contain a full raise-and-return ≥30° (`pipeline.py:148-156`), then `finish` builds and saves the reference (`app.py:172-187`, `reference.py:43-83`).
4. Practice: `mode=practice` with chosen scheduler (adaptive/fixed selectable in UI, `index.html:68-69`). `RepDetector` thresholds derived from the personal reference (`movement.py:11-20`). Per-rep comparison (`movement.py:84-102`) → feedback text (`pipeline.py:179-185`) → session summary table.
5. Abstention: invalid observations (no person, low visibility, out of frame, degenerate, stale >400 ms) → `tracking: unassessable`, angle withheld (`pipeline.py:99-116`).
6. VLM: after ≥2 s unassessable (`app.py:30,153-155`) or on button press, one keyframe is classified into 6 framing categories (`vlm.py:34-49`); the result is **only displayed** (`app.js:184-204`).

## 4. Confirmed functionality (by code reading + synthetic probes; not executed end-to-end in this session)
- Loopback-only server: TrustedHost, cross-origin refusal for non-GET, CSP, `no-store` (`app.py:31-34,69-78`); VLM URL must be loopback (`vlm.py:53-56`); proxies disabled (`vlm.py:59`).
- Per-session Arm-lab pipeline with timestamp monotonicity, frame size limits, single-flight lock.
- Robust rep counting under synthetic noise up to σ=12° (probe P1).
- Reference schema validation, path-traversal-safe IDs, atomic writes (`reference.py:86-109`).
- Real VLM calls with JSON-schema constrained output, banned-word filter, bounded worker.
- Fallback to rule sentences when the VLM is down (`coach.py:318-321`).
- Benchmark harness: fresh subprocess per run, alternating order, warm-up excluded, model SHA recorded.

## 5. Missing functionality (vs. original vision)
- **Semantic adaptation**: VLM never identifies the exercise, joints, posture or view, never proposes or selects an analysis configuration. Analysis config is hard-coded (`features.py:8-9`, `reference.py:75` `exercise_id: "single_arm_raise_front"`, `camera_view: "front"`).
- **Validation/confirmation step** for visual context (step 3 of Teach & Repeat) — absent.
- Multi-exercise support; joint selection; symmetry; ROM beyond one angle; movement phases beyond raise/return.
- DTW or any temporal alignment.
- Computational adaptation in the main (coach) experience; client-side gating (frames are always encoded and uploaded).
- Movement-quality evaluation; coach evaluation; live-camera evaluation; cross-platform setup.
- Recovery behaviour driven by VLM output (e.g. guided re-framing).

## 6. Documentation inconsistencies
| # | Documentation says | Code does | Evidence |
|---|---|---|---|
| DI-1 | Story page: "Open live studio" / "Try it in the studio" (Teach & Repeat of one arm raise) | `/` now serves the full-body coach, not the studio | `web/story.html:12,29,60` vs `app.py:250-252` |
| DI-2 | README: VLM "words the correction"; original vision: VLM selective & meaningful | Coach calls VLM every ~3.5 s, continuously, while coaching | `coach.js:125` |
| DI-3 | README mermaid: `Motion check → Scheduler → Pose` | Only true for `/arm`; coach bypasses scheduler entirely | README.md:74-87, `coach.py:154-163` |
| DI-4 | README "Adaptive pose scheduling: 15 Hz while moving, 4 Hz at rest" | Correct in config, but benchmark shows **0 transitions** on all clips with a person | `results.json` runs, `scheduler_transitions` |
| DI-5 | README badge "Platform-Windows"; user develops on macOS | Coach speaks with "local Windows voice" (`coach.html:24`, voice regex `zira|aria|jenny`) | `coach.js:9` |
| DI-6 | README "tests-23 passing" badge | 23 cases exist, but none cover `coach.py` (main page) | `tests/` |
| DI-7 | Presentation "Two modes. One engine." | Two separate engines: `Pipeline` vs `coach._frame`; no shared scheduler/abstention | `coach.py` vs `pipeline.py` |
| DI-8 | `results.json` field `peak_shape_error_deg_median` | It is the median *shape* error, not peak | `run.py:95` |
| DI-9 | Privacy: "KineEdge does not record video" | True for frames, but the coach stores full-body **pictures** (including frames of third-party trainer videos) in `local_data/coach_poses.json` without a consent step | `coach.py:24,145-148`; README.md:213 partially discloses |
| DI-10 | Requirements list | `cv2` imported everywhere but `opencv` not pinned (comes transitively from mediapipe) | `requirements.txt` |

## 7. Relevant Git history
```
a636ed8 2026-12-05 17:31:41 Sajjad-Shahali merge: docs/live-demo-link
3be0513 2026-12-05 17:31:41 Sajjad-Shahali docs: link live presentation in README
72e6890 2026-12-05 17:25:30 Sajjad-Shahali merge: docs/readme-presentation
f620025 2026-12-05 17:25:30 Sajjad-Shahali merge: feat/benchmarks
8dd7d82 2026-12-05 17:25:30 Sajjad-Shahali docs: add detailed README, presentation deck and video
5cda726 2026-12-05 17:25:30 Sajjad-Shahali test: add scheduling and framing benchmarks
79b367b 2026-12-05 17:25:29 Sajjad-Shahali merge: feat/core-app
1da0552 2026-12-05 17:25:29 Sajjad-Shahali feat: add local pose coaching app
18c5098 2026-12-05 12:15:11 Kiana              Initial commit
```
- All application code arrived in **one commit** (`1da0552`, 2,437 insertions), with merges one second apart: history was consolidated after the fact. Feature evolution (and why "Arm lab" exists) cannot be reconstructed from Git.
- Remote branches `feat/core-app`, `feat/benchmarks`, `docs/readme-presentation`, `docs/live-demo-link` exist on `origin`; all are merged into `main`.
- Local branches now: `main`, `development/post-hackathon` (current).
