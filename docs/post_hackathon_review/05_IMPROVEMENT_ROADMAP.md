# 05 — Improvement Roadmap

All items are **proposed** and need approval. Complexity: S (≤1 day), M (2–4 days), L (1–2 weeks), XL (>2 weeks). "Confirmed/Suspected" refers to the underlying problem (see 02).

Guiding target architecture ("VLM as compiler, pose as runtime"):

```
Teach video/camera ──► VLM (one-shot, selective) ──► ExerciseSpec proposal (JSON, schema)
                                                     │  validated by rules + pose evidence
                                                     ▼  confirmed by the user
                       Pose runtime (MediaPipe) ──► generic signals (angles from spec) ──► rep/phase engine ──► personal reference
                               ▲                                                                       │
Practice camera ──► Policy (FSM: presence / motion / rep phase / uncertainty) ── decides pose rate, model tier, VLM recovery check
                                                                                                       ▼
                                                                         descriptive feedback or abstention
```

---

## P0 — Critical corrections

### P0-01 Correct the project's public claims to match evidence
- **Problem:** README/story/presentation imply adaptive savings and a meaningful VLM; evidence shows 0 adaptation with a person (F-C1) and display-only/rephrasing VLM (F-A1).
- **Evidence:** `results.json` transitions=0; README.md:66-70,190; `app.py:153-156`; `coach.js:125`. Confirmed.
- **Why:** portfolio credibility; reviewers will read `results.json`.
- **Solution:** README "Status of claims" section: what is measured, what is not; mark adaptation "not yet demonstrated during exercise"; VLM role described as it is. No code change.
- **Alternatives:** wait until P1/P2 deliver new evidence (leaves misleading claims live meanwhile).
- **Benefits:** honesty, sets baseline. **Risks:** none. **Deps:** none. **Complexity:** S.
- **Validation:** reviewer reads README and can trace every number to `results.json`.
- **Acceptance:** no claim in README/story lacks a measured source or an explicit "not measured".

### P0-02 Reproducible, cross-platform environment
- **Problem:** Windows-only instructions/helpers, implicit opencv, no lockfile, `latest` model URL; user develops on macOS (F-D10, DI-5).
- **Evidence:** README.md:101-130; `run.py:72,129-133`; `requirements.txt`. Confirmed.
- **Solution:** `pyproject.toml` + `uv.lock` (Python 3.12), explicit `opencv-python` pin compatible with mediapipe 0.10.21, dev/test extras separate; model fetch script with pinned URL + SHA-256; cross-platform hardware info (`platform`, `psutil`, optional `nvidia-smi`/macOS `sysctl`); macOS/Linux/Windows run instructions; LM Studio *or* any OpenAI-compatible local server (llama.cpp server, Ollama) documented.
- **Alternatives:** Docker (camera access in Docker on macOS is awkward — not recommended for the app; fine for tests).
- **Risks:** mediapipe wheel availability for macOS arm64 / Python 3.12 must be checked; telemetry concern behind the 0.10.21 pin must be re-verified before any upgrade.
- **Deps:** none. **Complexity:** M.
- **Validation:** fresh clone → `uv sync` → `pytest` passes on macOS and Windows; server starts with VLM off.
- **Acceptance:** tests green on two OSes; setup ≤ 5 documented commands.

### P0-03 One engine, per-session state (remove the coach singleton)
- **Problem:** two engines; coach uses a process-global state with races (F-D1, F-D2, F-D3).
- **Evidence:** `coach.py:122-151,295-306`. Confirmed.
- **Solution:** all live analysis goes through session objects built on `Pipeline`; coach logic (if kept, D-01) becomes an exercise type/feature set inside it; all VLM calls via `VLMWorker`.
- **Alternatives:** add locks/session IDs to the coach only (keeps duplication).
- **Risks:** regressions in coach behaviour — mitigate with P0-04 first.
- **Deps:** P0-04. **Complexity:** L.
- **Validation:** concurrent-session API test; race test for advice vs frames.
- **Acceptance:** no module-level mutable session state; two tabs do not interfere.

### P0-04 Characterization tests before refactoring
- **Problem:** main page untested (F-D14).
- **Solution:** unit tests for `coach.measure/differences/distance/extract/is_neutral` and hold/step machine; replay tests using cached landmark sequences (JSON) so the real pipeline is tested without the model; keep existing 23 tests green.
- **Deps:** P0-02. **Complexity:** M.
- **Acceptance:** coverage of `kineedge/` ≥ 80% lines for kept modules; CI runs on push to the dev branch (GitHub Actions — needs user approval to add).

### P0-05 Fix confirmed algorithmic defects in kept code
- **Problems:** reference rest-window may anchor after the movement and report "Movement too small" (F-B5); noisy demos rejected; mid-raise "below reference peak" message (F-B8); `peak_shape_error_deg_median` misnamed (DI-8).
- **Solution:** search the rest window only *before* the peak (and pick the longest/most stable pre-peak window, with spread threshold derived from measured noise, e.g. robust MAD); show "below peak" only after the rep completes; rename field (results regenerated later, old file kept unchanged).
- **Complexity:** S–M. **Validation:** P6 probe turned into tests: acceptance ≥ 95% at σ=3°, never "too small" when amplitude ≥ 40°.
- **Acceptance:** probes as tests pass; no feedback during the rising phase claims a deficit.

---

## P1 — Core improvements

### P1-01 Remove Arm Lab as a feature, preserving its core
- See 03_ARM_LAB_ANALYSIS.md §7. **Deps:** P0-03, P0-04, P1-05. **Complexity:** M (after deps).
- **Acceptance:** no `/arm` route, no "Arm lab" string in `web/`, README, story; Teach & Repeat available in the single UI; benchmark results reproducible with the same pipeline.

### P1-02 Exercise specification layer (generalise beyond one arm)
- **Problem:** single hard-coded feature/exercise (F-B1, F-B12).
- **Solution:** `ExerciseSpec` (Pydantic): id, view(s), side(s)/bilateral, primary signal(s) defined as joint-angle triplets or segment-to-vertical angles, required landmarks, rep direction (increase/decrease), optional secondary checks (trunk lean, symmetry). A library of 4–6 validated specs (shoulder abduction, shoulder flexion [side view], elbow flexion, squat/sit-to-stand [knee/hip], heel raise). Generic observation + RepDetector on the primary signal; feedback text generated from spec metadata.
- **Alternatives:** learned rep counters (e.g. RepNet-like) — heavier, less explainable; keep as P3.
- **Risks:** some exercises need side view or 3D; specs must declare supported views and the system must abstain otherwise.
- **Deps:** P0-03. **Complexity:** L.
- **Acceptance:** adding a new exercise needs only a spec file + tests, no engine code; ≥4 specs pass replay tests.

### P1-03 Make the VLM a real decision input: Teach-time semantic configuration
- **Problem:** VLM ornamental (F-A1, F-A8).
- **Solution:** At Teach time, sample 3–6 keyframes from the demo (selected by pose motion energy) and ask the VLM for a **structured proposal**: exercise id (from the spec library, or "unsupported"), view (front/side/oblique), posture (standing/seated/lying), side(s) involved, framing issues. The orchestrator **validates** against pose evidence (e.g. which joints actually move most, landmark visibility, torso orientation from shoulder/hip widths) and resolves conflicts deterministically; the user **confirms** in plain language ("Looks like a standing left-shoulder side raise, filmed from the front. Correct?"). The confirmed spec configures the whole practice session.
- **Alternatives:** (a) pure rules from pose motion analysis (cheaper, may be enough — must be the ablation baseline); (b) user picks from a list (no AI).
- **Benefits:** semantic adaptation becomes real and measurable; VLM used once per teach (selective).
- **Risks:** VLM misclassification → mitigated by validation + confirmation + "unsupported" option; small VLM may be weak at view estimation.
- **Deps:** P1-02, P0-03. **Complexity:** L.
- **Validation:** accuracy of proposal vs labels on the protocol dataset; ablation: rules-only vs VLM-only vs hybrid; configuration correctness after validation.
- **Acceptance:** hybrid ≥ both single sources on configuration correctness, or the VLM role is re-scoped (honestly reported).

### P1-04 Redesign and re-evaluate the adaptive policy
- **Problem:** never adapts with a person (F-C1, F-C5); savings not end-to-end (F-C6); not used on main page (F-C9).
- **Solution:** explicit FSM with states `ABSENT → SETUP → READY(rest) → ACTIVE(rep) → RECOVERING`, driven by (i) person presence, (ii) **landmark-based** motion of the spec's relevant joints (cheap, from the last pose) plus a calibrated pixel-motion trigger (threshold from per-session noise floor measured during setup), (iii) rep phase, (iv) observation confidence. Actions: pose rate (e.g. 2/5/15 Hz), optional pose-model tier (Lite vs Full in ACTIVE if justified by data), VLM recovery check in RECOVERING. Move frame gating to the **client** (don't encode/upload frames the policy will skip; server tells client the next due time), so savings are end-to-end.
- **Alternatives:** learned policy (bandit/RL) — P3, only once a dataset exists; pose in the browser (MediaPipe JS) — makes adaptation purely client-side (P2-03).
- **Risks:** missed onsets → evaluate onset latency explicitly.
- **Deps:** P0-03, P1-02, P2-01 for evaluation. **Complexity:** L.
- **Acceptance:** on protocol recordings with rests, ≥30% fewer pose calls **and** frames uploaded vs fixed 15 Hz with rep F1 drop ≤ 1 point and onset latency p95 ≤ 150 ms (targets to be confirmed — D-05).

### P1-05 Single, coherent product UI
- **Problem:** two products, debug info exposed, inconsistent naming (F-E1–E3, E7).
- **Solution:** one flow: **Set up** (camera, consent, framing check with clear guidance) → **Teach** (record demo, auto-capture, VLM proposal + user confirmation) → **Practise** (large rep count, one current instruction, honest "can't see you" state) → **Summary** (plain-language: reps completed, consistent with your reference / larger-smaller range / slower-faster, with a small trajectory overlay). Diagnostics (scheduler, VLM prompt/tokens, timings) behind a developer toggle. Keep the existing distinctive visual identity but refine: bundle fonts locally (CSP-compliant), check contrast (WCAG AA), fewer bordered panels, labelled meter marks, text alternatives for visual cues, keyboard flow, voice optional.
- **Deps:** P0-03, P1-02, P1-03. **Complexity:** L.
- **Acceptance:** usability walkthrough with 3–5 people: complete teach+practice without help; axe/Lighthouse accessibility ≥ 95; no developer data visible by default.

### P1-06 Temporal alignment and reference variability
- **Problem:** time-normalised MAE conflates tempo with shape (F-B3); single-rep reference (F-B6).
- **Solution:** DTW (with window constraint) for shape distance + separate tempo metrics (phase durations from the alignment path); reference from 2–3 demo reps → mean trajectory + variability band; report differences only when outside the person's own band.
- **Complexity:** M. **Validation:** P3 probe becomes test (tempo change → low shape distance, tempo metric changes); protocol-dataset deviation detection.
- **Acceptance:** scripted ROM/tempo deviations detected with precision/recall ≥ targets set in D-05.

### P1-07 Observability & config
- Structured logging (JSON, local file, no images), a typed config object (env + file), Pydantic response models for frame results. **Complexity:** M.

---

## P2 — Meaningful enhancements

### P2-01 Evaluation suite and protocol dataset
- Build the consented protocol dataset and label tooling (04 §6); landmark caches; quality-vs-cost experiment runner; Pareto plots; bootstrap CIs. **Complexity:** XL (mostly data collection). **Deps:** P0-02.
- **Acceptance:** one command reproduces all tables/figures from raw data.

### P2-02 VLM-assisted recovery (RECOVERING state)
- When tracking is unreliable for N s, one keyframe + pose evidence → VLM picks a framing cause → system gives a **specific** fix ("step left so your right arm is in view") and resumes when the policy sees valid joints. Compare with the rule baseline; keep VLM only where it adds measured value (e.g. obstruction cases). **Complexity:** M.

### P2-03 Client-side pose option (MediaPipe Tasks for Web)
- Run pose in the browser; server only for references/VLM. Makes adaptation and privacy end-to-end; enables phones. Compare latency/accuracy with server Python. **Complexity:** L.

### P2-04 Pose model tiering experiment
- Lite vs Full vs Heavy (and optionally RTMPose ONNX) on the protocol dataset: angle error, rep F1, latency, CPU. Use the result to decide whether the policy should switch tiers. **Complexity:** M.

### P2-05 Bilateral symmetry and trunk-compensation checks
- From specs: left/right ROM symmetry; trunk lean as a compensation flag (descriptive only). **Complexity:** M.

### P2-06 Coaching language (if D-04 keeps VLM phrasing)
- Template-based feedback by default; optional VLM paraphrase evaluated for faithfulness (no new claims vs measured cues) and value; invoked at rep/set boundaries, not on a timer. **Complexity:** M.

---

## P3 — Optional future work
- P3-01 3D world landmarks for view-robust angles (evaluate first).
- P3-02 Learned scheduling policy (contextual bandit) once data exists.
- P3-03 Mobile/PWA packaging; offline-verified mode (network disabled test).
- P3-04 Session history and progress trends (local, encrypted at rest).
- P3-05 Clinician-authored exercise specs import/export (still no prescription by the app).
- P3-06 Energy measurement on laptop/phone.

---

## Implementation sequence (updated 2026-12-06: D-19 KineEdge v1, D-20 mandatory hybrid)

| Phase | Items | Outcome |
|---|---|---|
| **Phase 1 — Foundations** ✅ implemented 2026-12-05, accepted and committed | P0-01, P0-02, P0-04, P0-05 | Honest claims, reproducible env on macOS, tests around current behaviour, confirmed bugs fixed |
| **Phase 2 — Unify engine** ✅ implemented 2026-12-06, **provisionally accepted** 2026-12-06 | P0-03, P1-07, start of P1-02 | Spec-driven session engine; golden traces and real-clip parity identical to `main`; session isolation and cleanup; experimental squat spec. Record: 07 §14 |
| **KineEdge v1** — **approved 2026-12-06** (`08_KINEEDGE_V1_PLAN.md`). v1-A backend ✅ implemented, synthetically tested only (scripted Qwen). Validation prepared and corrected after the independent review (`09_V1_VALIDATION_PROTOCOL.md` §13); D-25, D-26, D-27 approved. **Demo-first (D-28): next is the three-clip real-Qwen smoke test on the teammate's PC (`10_SMOKE_TEST_QUICKSTART.md`, also the D-24 diagnostic); after the user's approval of its results, the unified frontend v1-B** | P1-03 (teach-time exercise understanding, product-scoped), P1-05, P1-01, D-06 | One app at `/`: Set up → Teach → Understand (Qwen + pose evidence) → Confirm → Practise → Summary; Technical details separate; Coach, Arm Lab and `/story` removed after hybrid verification. **Complete only with real Qwen + MediaPipe inference (D-20)**, verified on the teammate's PC (L2/L3). Order (D-28): v1-A ✅ → validation corrections ✅ → criteria approved ✅ → Stage A real-Qwen smoke (10) → user approval → v1-B UI → D-24 guard → demo. Post-demo: Stage B full prerecorded run (09 §9), Stage C live, v1-D removals. Previously planned: Stage A real-Qwen smoke (09 §5) → review → Stage B prerecorded validation (09 §9) → D-24 bilateral guard (required before the final product) → v1-B UI → Stop 1 → Stage C live (09 §12) → v1-D removals → Stop 2. Acceptance criteria fixed before results (D-25) |
| **Post-demo backlog (D-28)** | Stage B full recording set and validation run; extensive benchmarking (VLM contention, memory, latency sweeps); scheduler optimisation (F-C1/F-C5/F-C6); further non-critical improvements. Then: P1-02 (more specs), P1-06 (DTW, variability), P1-04 + P2-01 + P2-04 (adaptive v2 + evaluation), P2-02/03/05/06 | Former Phases 5–7 of D-17 |

History: D-17 (2026-12-06) approved the order 2 engine → 3 semantic configuration backend → 4 unified UI + removals → 5 specs + DTW → 6 adaptive v2 → 7. D-19 merges 3 and 4 into the v1 milestone with a product-first scope: the exercise-understanding backend is built only as far as the v1 workflow needs (two exercises, no general rules-vs-VLM research harness beyond the L2 report).

Dependency graph (short): P0-02 → P0-04 → P0-03 → v1 {P1-03 → P1-05 → P1-01}; post-v1: P1-02, P1-06, P1-04 (+ P2-01).

**Why Arm Lab and Coach are removed at the end of v1 and not first:** removing the pages first would delete the only working Teach & Repeat UI and the only current VLM interaction before their replacement is verified with both real models.
