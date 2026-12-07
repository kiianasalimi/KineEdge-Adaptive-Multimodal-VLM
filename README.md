<div align="center">

# KineEdge

**A full-body pose coach that watches you, and speaks. Running locally.**

### ▶ [Open the live presentation](https://sajjad-shahali.github.io/kineedge-showcase/)

[![KineEdge presentation](media/kineedge-presentation.gif)](https://sajjad-shahali.github.io/kineedge-showcase/)

[Watch the video (MP4, 55 s)](media/kineedge-presentation.mp4) · [Deck source](presentation/KineEdge_Presentation.html)

[![Live demo](https://img.shields.io/badge/Live%20demo-GitHub%20Pages-2ea44f?logo=github&logoColor=white)](https://sajjad-shahali.github.io/kineedge-showcase/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-0097A7?logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white)
![Qwen](https://img.shields.io/badge/VLM-Qwen3.5--4B-6F42C1)
![LM Studio](https://img.shields.io/badge/Runtime-LM%20Studio-4B32C3)
![JavaScript](https://img.shields.io/badge/Frontend-vanilla%20JS-F7DF1E?logo=javascript&logoColor=black)
![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows-555555)
![Inference](https://img.shields.io/badge/Inference-100%25%20local-2ea44f)
![Tests](https://img.shields.io/badge/tests-148%20passing-2ea44f?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)
![Status](https://img.shields.io/badge/Status-hackathon%20prototype-orange)
![Medical](https://img.shields.io/badge/Not%20a-medical%20device-red)

caLLMe Champ 2026 · Politecnico di Torino · Health & Accessibility track

</div>

---

## Contents

- [The problem](#the-problem)
- [What KineEdge does](#what-kineedge-does)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Configuration](#configuration)
- [HTTP API](#http-api)
- [Measured evidence](#measured-evidence)
- [What the evidence does and does not show](#what-the-evidence-does-and-does-not-show)
- [Privacy](#privacy)
- [Limitations](#limitations)
- [Project structure](#project-structure)
- [Credits and license](#credits-and-license)

## The problem

A trainer video can show you a stretch or an exercise. It cannot see whether you are doing it. KineEdge takes a target pose, watches you copy it through an ordinary camera and tells you what to change, without sending video to a cloud service.

## What KineEdge does

### Full-body coach (`/`)

- Choose a trainer video and the poses that are held still are extracted automatically (up to six), or capture your own pose with a timer.
- Arms, elbows, hips, knees and side lean are compared with the target.
- Skeleton overlay, closeness percentage and the target picture mirrored in the corner.
- One pose becomes a stretch with a hold timer; several poses become a routine with repetitions.
- A local vision-language model words one short correction, and the browser's local voice reads it aloud.

### Arm lab (`/arm`)

- Teach one front-view arm raise; capture finishes by itself.
- Angle bar with raise and return lines, repetition counter and beeps.
- Adaptive pose scheduling: 15 Hz while moving, 4 Hz at rest.
- Withholds assessment when the required joints are not visible.
- After 2 s of unreliable tracking, one keyframe goes to the vision-language model to describe the framing.

## How it works

```mermaid
flowchart LR
    C[Camera or video] --> M[Motion check]
    M --> S[Scheduler<br/>Arm lab]
    S --> P[MediaPipe Pose Lite<br/>CPU]
    C -. full-body coach .-> P
    P --> F[Joint angles]
    F --> K[Compare with target]
    K --> Q[Qwen3.5-4B<br/>local VLM]
    Q --> V[Local text-to-speech]
    K --> U[On-screen feedback]
    P -- joints unreliable --> A[Abstain]
    A -- Arm lab, after 2 s --> Q
```

| Component | Role |
|---|---|
| MediaPipe Pose Landmarker Lite (float16) | Body landmarks, on the CPU |
| KineEdge geometry | 2D joint angles, matching, holds and repetitions |
| Qwen3.5-4B (Q4_K_M GGUF + mmproj) | Words the correction from the target picture, the current picture and the measured differences; checks framing in the Arm lab |
| Browser speech synthesis | Reads the sentence with a local Windows voice |
| FastAPI + vanilla HTML/CSS/JS | Loopback-only server and interface |

The vision-language model never changes a measurement, counts a repetition or judges safety. If it praises while a joint is still off, or is unavailable, a rule-based sentence is used instead.

### Movement engine (post-hackathon, Phase 2)

The Arm lab engine is now the single movement engine that later phases build on:

- **Exercise definitions** are developer-written data files in `kineedge/specs/`, checked against a schema: which three landmarks form the measured angle, which direction is a repetition, which joints must be visible, and the detector settings. The arm raise behaves exactly as before. An experimental side-view squat shows that a new exercise needs a file, not engine code. In the v1 work in progress it is offered through the API by default (`KINEEDGE_EXPERIMENTAL=off` hides it), it is tested on synthetic data and recorded-clip plumbing only, and no interface offers it yet.
- **Sessions** are isolated: each has its own pose model instance, repetition state, teach recording and model result. Unused sessions close after 120 s, all sessions close when the server stops.
- **Teach recordings** keep landmark positions and at most 8 small still images in memory, never video, and are dropped when the session ends.
- **Regression checks:** golden traces recorded before the refactor (`tests/golden/`) and a behaviour comparison on the real benchmark clips (`benchmarks/parity.py`) both show identical decisions to the hackathon version.

**Current role of the vision-language model, stated plainly:** in the full-body coach it rephrases a correction that the joint rules have already decided; in the Arm lab its framing answer is shown to the user but does not change scheduling, abstention or any other decision. In the v1 backend (API only; no interface uses it yet) Qwen's exercise proposal does change the configuration: together with the pose evidence it decides which exercise and side are measured, and the person confirms. That path has been tested only with a scripted stand-in for Qwen, not with the real model.

## Quick start

**Requirements:** macOS or Windows, [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 if needed), Chrome or Edge, a webcam. Optional: [LM Studio](https://lmstudio.ai) with `qwen/qwen3.5-4b` downloaded, or any local OpenAI-compatible server on `127.0.0.1`. Without it the app runs with rule-based sentences only.

Dependencies are pinned in `pyproject.toml` and locked in `uv.lock`. `requirements.txt` mirrors the pins for pip users.

**1. Install** (same on macOS and Windows)

```bash
git clone https://github.com/kiianasalimi/KineEdge-Adaptive-Multimodal-VLM.git
cd KineEdge-Adaptive-Multimodal-VLM
uv sync
```

**2. Download the pose model.** This fetches a fixed version and checks its SHA-256 (the same file used for the benchmarks).

```bash
uv run python scripts/fetch_pose_model.py
```

**3. Optional: start the vision-language model** (LM Studio)

macOS:

```bash
~/.lmstudio/bin/lms load qwen/qwen3.5-4b --gpu max -c 4096 --identifier qwen3.5-4b -y
~/.lmstudio/bin/lms server start
```

Windows (PowerShell):

```powershell
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" load qwen/qwen3.5-4b --gpu max -c 4096 --identifier qwen3.5-4b -y
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" server start
```

**4. Run KineEdge**

```bash
uv run uvicorn kineedge.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ and allow the camera. Set `KINEEDGE_VLM=off` to run without the vision-language model.

## Using the app

| Page | Address |
|---|---|
| Full-body coach | http://127.0.0.1:8000/ |
| Arm lab | http://127.0.0.1:8000/arm |
| In-app story (Arm lab) | http://127.0.0.1:8000/story |

1. Load a trainer video, or turn on the camera and capture a pose.
2. Remove any pose you do not want.
3. Press **Start coaching**, step back until your whole body is visible, and copy the target.
4. Listen for the spoken correction.

**Presentation deck:** open `presentation/KineEdge_Presentation.html` in a browser. `→` next, `←` back, `N` presenter notes, `M` technical mode, `F` fullscreen.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `KINEEDGE_VLM_URL` | `http://127.0.0.1:1234/v1` | Vision-language server (loopback only) |
| `KINEEDGE_VLM_MODEL` | `qwen3.5-4b` | Model identifier |
| `KINEEDGE_VLM` | `on` | `off` disables the model (degraded fallback) |
| `KINEEDGE_POSE_MODEL` | `local_data/models/pose_landmarker_lite.task` | Pose model file |
| `KINEEDGE_REF_DIR` | `local_data/references` | Saved Arm lab references |
| `KINEEDGE_MAX_SESSIONS` | `4` | Live sessions; one more closes the oldest |
| `KINEEDGE_SESSION_IDLE_S` | `120` | A session unused this long is closed |
| `KINEEDGE_TEACH_MAX_S` | `60` | Longest teach recording kept in memory |
| `KINEEDGE_EXPERIMENTAL` | `on` | `off` hides experimental exercise definitions (the v1 squat) from the API and from exercise understanding |
| `KINEEDGE_LOG` | `WARNING` | `INFO` prints session and reference events as JSON lines (no images, landmarks or angles) |

## HTTP API

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Pose and model status |
| `GET /api/exercises` | Exercise definitions available to sessions |
| `POST /api/session` | Start an Arm lab session (optional `exercise_id`; defaults to the arm raise) |
| `POST /api/session/{sid}/frame` | Send one frame |
| `POST /api/session/{sid}/finish`, `/stop` | End a recording or session |
| `GET`, `POST /api/session/{sid}/context` | Framing check |
| `GET`, `DELETE /api/vlm/history` | Recent model requests |
| `GET /api/references`, `DELETE /api/references/{id}` | Saved references |
| `GET /api/results` | Benchmark results |
| `POST /api/coach/frame` | Compare one frame with the target |
| `POST /api/coach/scan`, `/scan/finish` | Extract poses from a video |
| `GET`, `DELETE /api/coach/poses`, `DELETE /api/coach/poses/{index}` | Manage target poses |
| `POST /api/coach/capture`, `/restart` | Capture a pose, restart a routine |
| `POST /api/coach/advice` | One coaching sentence |

## Measured evidence

Arm lab only. Fixed-rate against adaptive pose scheduling on identical frames, median of 3 runs.

| Input | Mode | Pose calls | Reps | Pipeline s | CPU s | Pose p95 ms |
|---|---|---:|---:|---:|---:|---:|
| Long clip (39 reps) | fixed | 546 | 39 | 6.97 | 20.17 | 12.7 |
| Long clip (39 reps) | adaptive | 546 | 39 | 7.03 | 19.72 | 12.8 |
| Second person (8 reps) | fixed | 90 | 8 | 1.16 | 2.77 | 12.5 |
| Second person (8 reps) | adaptive | 90 | 8 | 1.13 | 2.83 | 12.4 |
| No person in view | fixed | 174 | 0 | 2.74 | 4.73 | 16.0 |
| No person in view | adaptive | 66 | 0 | 1.09 | 3.14 | 15.5 |

- **62.1 % fewer pose calls when nobody is in view; no saving on continuous repetitions**, where there is no rest to skip.
- Framing check on 8 images: simple rules 7/8, Qwen 6/8 (5/8 in an earlier run). Median reply 383 ms.
- With back-to-back model requests, pose p95 rose from 12.7 to 14.2 ms and repetitions stayed 39/39. Peak GPU memory 8008 MiB (whole GPU).
- Machine: Intel Core Ultra 9 275HX with an RTX 5070 Ti Laptop GPU.
- **Re-run 2026-12-06 on an Apple M3 (8 GB)** with the post-hackathon code: identical pose calls and repetition counts on every clip (546/39, 90/8, 174 and 66/0), and per-frame decisions identical to the hackathon version. Pose p50 about 8 ms, peak memory about 330 MB per benchmark process. The model-while-tracking test was not repeated (no LM Studio on that machine). Each run is kept separately in [`benchmarks/baselines/`](benchmarks/baselines/).

## What the evidence does and does not show

| Claim | Status | Basis |
|---|---|---|
| Fewer pose calls when nobody is in view (62.1 %) | Measured | One clip with no person (ants); a simple "is anyone there" check would give a similar saving |
| Adaptive scheduling saves pose calls **while someone exercises** | **Not shown** | On both clips with a person the scheduler never left its active state (0 state changes in all 6 runs), so fixed and adaptive made identical calls. The clips contain almost no rest between repetitions |
| Adaptive scheduling keeps repetition counts | Shown only trivially | Counts are equal because the two modes did the same work |
| End-to-end compute saving in the app | Not measured | The browser still encodes and uploads every frame; only the pose call is skipped |
| Repetition counts (39/39, 8/8) | Weak evidence | Expected counts come from one machine-assisted pass, not a person; the 8-rep count was corrected after seeing a system output; the 39-rep clip shares its person and recording with the reference |
| Movement comparison quality | Not measured | No ground truth for differences between a repetition and the reference |
| Vision-language framing check is useful | Not shown | On 8 images (4 edited) the model scored 6/8 (5/8 earlier), below simple rules at 7/8 |
| Full-body coach accuracy and sentence quality | Not measured | No benchmark exists |
| Energy saving | Not measured | Pose-call and CPU-time reductions are not energy measurements |

Unit tests use synthetic landmarks and check program logic only; they are not evidence of real-world accuracy. A post-hackathon review with the full reasoning is in [`docs/post_hackathon_review/`](docs/post_hackathon_review/).

Full data: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) and [`benchmarks/results.json`](benchmarks/results.json).

**Reproduce:** place the clips listed in [`benchmarks/manifest.json`](benchmarks/manifest.json) in `local_data/clips/`, then:

```bash
uv run python benchmarks/run.py
uv run python benchmarks/vlm_eval.py
```

The runner records CPU, RAM and OS on macOS, Windows and Linux; GPU memory is recorded only where `nvidia-smi` exists. The published results above were produced on Windows before this change.

**Tests:**

```bash
uv run pytest -q
```

With a coverage report (`kineedge/`, `benchmarks/`, `scripts/`): `uv run pytest --cov`.

## Privacy

- Frames go only to the loopback server and the loopback model. KineEdge does not record video. While teaching, landmark positions and up to 8 small still images are held in memory for that session only, and dropped when it ends.
- FastAPI's built-in OpenTelemetry hooks are switched off in code, so no environment variable can start exporting request data (no exporter is installed either).
- Target poses of the full-body coach, including their pictures, are saved in `local_data/coach_poses.json`. Arm lab references (angle trajectories) are saved in `local_data/references/`. Both can be deleted in the interface.
- LM Studio keeps its own request log under `.lmstudio/server-logs`. In the log checked during development, image data was truncated to a few characters, while prompts and replies were recorded.
- MediaPipe is pinned to 0.10.21 because 1.3.0 was observed contacting a Google logging endpoint.

## Limitations

- Not a medical device. No clinical validation, diagnosis, prescription or safety guarantee.
- One person. Comparison is 2D, so match the camera angle of the target.
- The full-body coach has no accuracy benchmark, and the quality of its sentences has not been scored.
- Benchmarks use public jumping-jack and ant videos, not rehabilitation footage. Repetition counts were produced in a single machine-assisted pass and not independently verified.
- Call and CPU-time reductions are not energy measurements.
- Results come from two laptops (Intel Core Ultra 9 with an NVIDIA GPU, Apple M3) and say nothing about affordable hardware or phones.
- The single-arm scope is a hackathon time limit, not the intended final scope.
- Running with the external network disabled has not been verified.
- The real-video benchmarks were re-run on the M3 after the post-hackathon changes and gave the same counts; they are still three public jumping-jack clips with machine-assisted counts, not rehabilitation footage. The model-while-tracking measurement exists only from the hackathon machine.
- Each live session loads its own pose model (about 50 MB). On macOS, process memory does not shrink fully after sessions close and levels off around 0.5 to 0.6 GB after many sessions; this was traced to the pose library, not to KineEdge state.
- The experimental squat definition has been checked on synthetic data only. No interface offers it yet, and it makes no accuracy claim. v1 validation with real recordings and real Qwen is prepared (`docs/post_hackathon_review/09_V1_VALIDATION_PROTOCOL.md`) but has not been run.
- The vision-language model has been evaluated only on the 8-image framing check above. Its accuracy at recognising exercises, camera view or side, and the quality of its coaching sentences, are untested.

## Project structure

```text
kineedge/       server, sessions, pose, signals, repetition detector, scheduler, coach, vision-language worker
kineedge/specs/ exercise definitions (JSON, schema in kineedge/exercises.py)
scripts/        setup helpers (pinned pose-model download)
web/            full-body coach, Arm lab and story pages
benchmarks/     offline runner, behaviour parity, memory, model evaluation, results; baselines/ per machine and version
tests/          unit, API, session-isolation and golden-trace tests
presentation/   interactive presentation deck
media/          presentation video and preview
```

## Credits and license

Test clips from Wikimedia Commons (not included in this repository): "Jumping Jacks-GcfADxQr0kI.webm" (CC BY 3.0), "The 6-Minute Sweat Workout. Jumping Jacks-NeN8c-94EOo.webm" (CC BY 3.0), "Jumping jack slow motion.webm" (CC0, footage of ants).

Built with [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker), [Qwen](https://github.com/QwenLM), [LM Studio](https://lmstudio.ai) and [FastAPI](https://fastapi.tiangolo.com).

Released under the [MIT License](LICENSE).
