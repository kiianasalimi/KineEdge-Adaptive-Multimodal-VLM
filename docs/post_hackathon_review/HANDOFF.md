# HANDOFF — KineEdge post-hackathon work

**Read this first in every new session. Keep it updated after every step.**
Last updated: 2026-12-07 (user reprioritised: **unified demo UI built at `/`; STOP: waiting for the user to test it**. The smoke test (`10_SMOKE_TEST_QUICKSTART.md`) is still to be run.)

## 0. Hard rules (persistent until the user changes them)

### Approval gate
- **Phase 1 accepted** (2026-12-06: "Phase 1 is accepted."). The user committed it (`b67701c`, `3609134`, `b48d657`, `cb4e98e`).
- **Phase 2 approved 2026-12-06 with D-12…D-17 and extra conditions, implemented the same day (uncommitted), and provisionally accepted** ("Phase 2 is provisionally accepted. Preserve the completed engineering improvements.").
- **Direction changed (D-19):** the next milestone is **KineEdge v1**, one simple working app; Phases 3–4 of D-17 are superseded. The v1 plan (`08_KINEEDGE_V1_PLAN.md`) was **approved 2026-12-06** (D-21 A + B camera-first, D-22, D-23, plus extra requirements).
- **Current stop and priority (D-28, user, 2026-12-06):** "Our priority is now a working, polished KineEdge demo, not further backend expansion." Next: the three-clip real-Qwen smoke test on the teammate's PC (`10_SMOKE_TEST_QUICKSTART.md`). **After successful smoke testing and the user's approval, go directly to the unified frontend (v1-B)** in the approved design (D-21) and workflow (08). Do not start the UI before that approval. **Superseded 2026-12-07 by the user:** "Build the new unified KineEdge demo UI first." Done; waiting for the user's test. Extensive benchmarking, optimisation and non-critical improvements are post-demo backlog. Real Qwen + MediaPipe stay mandatory (D-20). Keep reports concise.
- D-24 (user): keep the bilateral guard deferred until the smoke-test diagnostic and keep the unguarded baseline for comparison; "The known weakness is not acceptable for the final product."
- The user's MacBook LM Studio setup ("Bionic", Qwen3.5-4B, M3 8 GB) is investigated in another session: **do not troubleshoot it, do not contact 127.0.0.1:1234 on the Mac, do not change the local model configuration, and do not make MacBook VLM compatibility a dependency.** Tests use the closed port 127.0.0.1:9.
- Acceptance criteria in 09 §8 are fixed before results (D-25): "Do not adjust acceptance criteria after observing results merely to obtain a passing outcome." Scripted Qwen = development tests only.
- Implement only the approved phase; then report and stop. Never start the next phase without explicit authorization.

### Git workflow (mandatory)
- Branch for all work: **`development/post-hackathon`** (created from `main` @ `a636ed8`, 2026-12-05). `main` = preserved hackathon baseline: never modify it, never merge into it.
- Do not create other branches without discussing the reason with the user.
- **The user manages all commits.** Forbidden: `git add`/staging, commit, amend, push, merge, rebase, reset, discard/checkout of files, stash, deleting branches, rewriting history, any destructive Git command.
- Allowed: `git status`, `git diff`, `git log`, `git show`, `git branch` (read-only).
- Before any branch operation: inspect branch, status, uncommitted/untracked work; preserve everything; report unexpected changes and wait.
- After each approved phase, report: current branch · files created · files modified · files removed · explanation · tests executed + results · known issues/remaining work · suggested commit message · suggested files to include. Then let the user review, stage and commit.

### Other user requirements
- Be critical; do not trust prior decisions blindly. Distinguish confirmed vs suspected.
- No fabricated results; never present unexecuted experiments as evidence.
- No package installs or large model downloads without approval.
- **Hardware (D-18, 2026-12-06):** the MacBook (Apple M3, 8 GB) is for development and lightweight tests; the teammate's hackathon PC (Intel Core Ultra 9 275HX, 31 GB, NVIDIA RTX 5070 Ti Laptop GPU, Windows) is for demanding inference and experiments. Do not constrain architecture or model choice to the MacBook. Keep the cross-platform work and the reasonable memory limits (as configurable defaults). Always record which device produced a result.
- Not a medical device: no diagnosis, prescription, or safety judgement.
- **MANDATORY (D-20): KineEdge v1 is a hybrid VLM + MediaPipe product.** Qwen and MediaPipe must both run genuine inference and contribute to the workflow; the VLM must influence the exercise-analysis configuration (not only describe images or rephrase feedback). A pose-only mode may exist for development/debugging only and never counts as the completed product. Simplify the interface and unnecessary functionality, not the core AI architecture. Use the teammate's PC to run and validate the full hybrid system.
- The VLM must not produce numeric joint measurements or clinical thresholds (selection from developer-defined specs only, D-13).
- v1 scope (D-19): Teach & Repeat primary; Coach + Arm Lab consolidated then removed; `/story` out of the product, presentation kept separately (D-06); no extra exercises or AI models; technical information separate from the normal UI; minimal, professional, accessible UI inspired by premium healthcare/fitness apps; no aggressive typography, neon colours, heavy borders or distracting layout.
- Arm Lab must not remain a user-facing feature (not just renamed); preserve its useful algorithms.
- UI: professional, accessible, coherent; avoid glassmorphism, decorative gradients, card overload, gratuitous icons. Presentation storyboard stays separate from the app.

## 1. Project vision (short)
Personal, privacy-conscious, efficient movement-analysis assistant for practising already-approved exercises alone. Teach & Repeat: record a reference → system understands it (pose + VLM) → user confirms context → personal reference → practice is compared with it → descriptive feedback or abstention. Three adaptations: semantic, personal, computational. Full detail: `00_PROJECT_CONTEXT.md`.

## 2. Current repository state
- Branch `development/post-hackathon`, HEAD `cb4e98e` (Phase 1, committed by the user). **Phase 2 and v1-A are uncommitted** in the working tree; nothing staged.
- Phase 2 files — new: `kineedge/{config,exercises,signals,policy,sessions}.py`, `kineedge/specs/{single_arm_raise_front,squat_knee_side}.json`, `benchmarks/{parity,memory}.py`, `benchmarks/baselines/` (README + 3 runs), `tests/{golden_scenarios,test_golden,test_uncertainty,test_api_contract,test_exercises,test_sessions,test_config_vlm}.py`, `tests/golden/traces.json.gz`, `tests/fixtures/reference_v1.json`. Modified: `kineedge/{app,features,movement,pipeline,pose,reference,vlm}.py`, `benchmarks/{run.py,manifest.json}`, `pyproject.toml`, `uv.lock`, `requirements.txt`, `README.md`, review docs.
- v1-A files — new: `kineedge/teach.py`, `kineedge/understanding.py`, `benchmarks/v1_validate.py`, `benchmarks/v1_labels_template.json`, `tests/v1_helpers.py`, `tests/test_v1_supported.py`, `tests/test_v1_unsupported_and_failures.py`, `tests/test_v1_validate.py`, `docs/post_hackathon_review/08_KINEEDGE_V1_PLAN.md`, `09_V1_VALIDATION_PROTOCOL.md`. Modified (on top of Phase 2): `kineedge/{app,reference,vlm,sessions,exercises,config}.py`, `kineedge/specs/*.json` (`description`), `tests/test_config_vlm.py`, `tests/test_sessions.py`, `README.md`, 05, 06, 08, HANDOFF. Untouched: `kineedge/coach.py`, `web/*`.
- Local data (git-ignored): `local_data/clips/` (3 Commons clips, SHA-1 verified), `local_data/parity/*.json`. A `.claude/launch.json` exists **outside the repo** (parent folder) for the smoke server.
- Tests (MacBook M3, 2026-12-06, after the review corrections): `uv run pytest -q` → **275 passed, 1 xfailed** (after D-27; 273 after the review corrections; 148 after Phase 2). The xfail is strict and documents the D-24 weakness; no new expected failures.
- Golden traces: 17 tests pass (rerun after the corrections); `tests/golden/traces.json.gz` was not regenerated (unchanged since Phase 2).
- Real-clip parity of the v1 working tree vs Phase 2 (`benchmarks/parity.py --compare` against `local_data/parity/phase2_worktree.json`): **identical per-frame decisions** on all clips and modes (run before the review corrections; the corrections touched only `understanding.resolve`, which the legacy pipeline does not use, so it was not rerun).
- Benchmarks and memory: unchanged since Phase 2 (`benchmarks/baselines/2026-12-06_m3_phase2/`).
- `uv sync` / `uv run` still reinstall one package each time (mislabelled upstream mediapipe wheel, harmless).

### 2.1 v1 status by evidence level (2026-12-06, after the review corrections)

Columns: **Implemented** = code exists. **Synthetic** = pytest with synthetic landmarks and a scripted Qwen stand-in (development only). **Real models** = real MediaPipe and/or real Qwen on recordings. **Validated** = passed the pre-registered criteria in a complete run (V0).

| Item | Implemented | Synthetic verification | Real-model verification | Validated |
|---|---|---|---|---|
| Teach without choosing the exercise; 1–3 reps; auto-end after announced reps + 1.5 s stillness | yes | yes | real MediaPipe, plumbing only (3 Commons jumping-jack clips, Mac, Qwen off) | **no** (B6) |
| Multi-rep reference (median of ≤ 3 reps; 1 rep = old result) | yes | yes | no | no |
| Pose evidence + view estimate per candidate | yes | yes | real MediaPipe, plumbing only | no |
| Qwen exercise proposal (strict schema, 3-keyframe strip) | yes | yes (scripted) | **real Qwen never run** | no |
| Resolver (D-26): view must be confirmed and not contradicted; framing warning → conflict; `reason` + `next_step` on every decision | yes (corrected 2026-12-06) | yes: view rule table (9 cases), framing warnings (4), next steps, API confirm after a warning | **real Qwen never run** | no |
| Confirm (D-27): product mode saves only the `agreed` configuration or a `conflict` option; refused after unsupported, abstention or Qwen unavailable; development mode manual | yes | yes (API tests) | never run with real Qwen | no |
| VLM error explanations and recovery steps | yes | yes; `check` on closed port 127.0.0.1:9 | never run against a real server | no |
| Adaptive vs fixed on rest | unchanged engine | yes (Phase 1/2 tests) | real MediaPipe on Commons clips only: 0 transitions (F-C1) | no (B7–B9 need P1–P3) |
| Validation harness `v1_validate.py` (labels / check / understand / adaptive / e2e / all): every request graded, A2 all stages, A3 failed ≠ consistent, B8/B9 INSUFFICIENT, B2 per exercise, strict labels, 4-image exact vision probe, V0 completeness, exit 0/1/2, reports on abort | yes (corrected 2026-12-06) | 64 tests (`test_v1_validate.py`), incl. a regression test per review finding; old script shown to pass the flawed cases | command line run on the Mac with the Commons plumbing labels: `labels` exit 1 with the problems listed; `adaptive` aborted at labels, exit 2, report written. No Qwen contacted | — |
| Unified UI (v1-B) | **no** | — | — | — |

**Nothing in v1 has been tested with the real Qwen. Nothing in v1 is validated.** Mac pose-only results (Qwen off) are development-mode plumbing, not evidence about the hybrid system.

## 3. Completed investigation steps
1. Git state inspected (clean tree, no stashes, branches listed) → branch created.
2. Every source, web, test, benchmark, presentation and doc file read.
3. Execution paths traced for `/` (coach) and `/arm` (Teach & Repeat).
4. Arm Lab references enumerated (03 §3).
5. `results.json` raw runs inspected (scheduler transitions, pose calls).
6. Synthetic probes of `movement.py`/`reference.py` executed from a scratch script (02 §Probes). `node --check` on web JS (OK).
7. Session 1 could not run pytest, the server or benchmarks (dependencies missing). *Since Phase 1 all of these run on the Mac (§2).*

## 4. Important findings (top 10)
1. **Arm Lab (`/arm`) is the original Teach & Repeat implementation**; the full-body coach at `/` is a later pivot. Removing Arm Lab naively deletes the project's core.
2. The VLM influences nothing: display-only framing labels in `/arm`; sentence rephrasing every ~3.5 s in `/`. *(Hackathon baseline. The v1 backend now uses Qwen to choose the configuration, synthetically tested only, §2.1.)*
3. On its only evaluation, the VLM (6/8) is worse than a rule baseline (7/8).
4. The adaptive scheduler made **0 state transitions** on every clip containing a person; savings exist only on a no-person clip. *(Still true; B9 tests it on real rest.)*
5. Adaptation saves only the pose call; every frame is still encoded, uploaded and decoded.
6. The main page has no adaptive scheduling, a global singleton state with races, no consent step, and zero tests. *(Coach frozen, D-12; removed in v1-D.)*
7. Rep counting logic is robust (synthetic noise to σ=12°); reference building is fragile (acceptance 38/50 at σ=3°) and can report "movement too small" wrongly.
8. Trajectory comparison has no temporal alignment; tempo differences show up as 10–21° "shape error".
9. Evaluation labels are machine-assisted, partly non-blind; reference not independent of the main test clip; no movement-quality ground truth.
10. Windows-only setup and benchmarks; user is on macOS. *(Fixed in Phase 1: uv setup and benchmarks run on macOS and Windows.)*

Details with file:line evidence: `02_TECHNICAL_FINDINGS.md`.

## 5. Pending approvals and open questions
**Pending approval:** the smoke-test results (gate to v1-B).

**Open questions:**
- Who performs and who labels the three smoke clips (anonymous codes P1, P2; labeller ≠ performer).
- How the code gets to the PC: the user commits and pushes `development/post-hackathon`, or copies the folder. Claude does not commit.
- D-24 guard design, after the smoke-test diagnostic (required before the final product).
- The optional Commons clip U4: its CC BY licence review on Commons is still pending; use locally only.
- CI (GitHub Actions) still not approved.
- Is the external showcase site and co-author Sajjad Shahali's work to be kept in sync with this branch? (Not investigated.)

### 5.1 Weaknesses and risks (v1)
- **D-24:** if Qwen calls jumping jacks a single arm raise with side "both" or "unclear", the app agrees (pinned by a strict xfail test). Deliberately kept for the smoke-test diagnostic; **not acceptable for the final product** (user, D-24).
- **D-26 may cost success rate:** if real Qwen often reports `oblique`/`unclear` views or spurious framing problems, supported clips end in `unclear_framing` or `conflict` and B2 fails. That would be a real finding about Qwen; the rule must not be loosened after seeing it (D-25).
- **D-27 makes the demo stricter:** a person whose movement the app does not confirm can only teach again. If real Qwen abstains often, the demo flow stalls; that is a finding, not something to override.
- **Pose evidence alone accepts jumping jacks as a left arm raise** (Commons `jj_long`, Mac, Qwen off: 3 reps, auto-end at 20.7 s). The hybrid's safety on this case depends on real Qwen (B3).
- **Qwen may only repeat the pose evidence** (B5 fails). Then D-20's "VLM must influence the configuration" is met formally but not meaningfully; this has to be discussed, not hidden.
- **Adaptive scheduling may never adapt with a person in view** (F-C1, F-C5; 0 transitions on `jj_sweat`). B9 will then deny any efficiency claim. Counting is protected by B8.
- **Squat:** synthetic tests only; side-view MediaPipe quality is unknown. It stays experimental if B2 fails on squats (D-23).
- **Latency on the PC unknown.** Only measured after Stage A. The Mac is not representative (D-18).
- **Small n.** About 20 team recordings, 1–2 performers: no generalisation or clinical claim (09 §11).
- **Untested on real hardware:** the four-image vision probe and the `lms unload --all` / `lms server stop` commands of 09 §4.1 have not run against a real LM Studio; only their failure paths are tested.
- **Free text.** `results.json` holds Qwen's description of each person; the user reviews it before sharing.
- **Model build.** The LM Studio build must accept images; the vision probe (A1) is the only proof.

## 6. Known problems
See `02_TECHNICAL_FINDINGS.md` (IDs F-A*, F-B*, F-C*, F-D*, F-E*) and `01_REPOSITORY_AUDIT.md` §6 (DI-1…DI-10).

## 7. Decisions
- **Approved:** D-G1 Git workflow; D-11 Phase 1 (2026-12-05); D-00, D-01 (2026-12-06); D-12 coach frozen, D-13 developer-defined schema-validated specs, D-14 (with modifications), D-15 pydantic pin, D-16 clips after verification, D-17 revised phase order (phases 3–4 since superseded by D-19), D-18 MacBook = development / teammate PC = demanding inference; **D-06 `/story` out of the product, presentation kept; D-19 KineEdge v1 direction (plan approved the same day); D-20 mandatory hybrid VLM + MediaPipe** (all 2026-12-06).
- **Approved in principle:** D-02/D-03 migrate Arm Lab's core then remove Arm Lab; D-04 VLM as compiler, pose as runtime.
- **Deferred:** D-05 numeric targets until reliable baselines exist.
- **Approved 2026-12-06:** D-21 design A + B camera-first; D-22 loopback-only VLM, PC for hybrid validation; D-23 arm raise + squat (squat experimental if unreliable).
- **Approved 2026-12-06 (after the review):** D-24 guard deferred until the smoke-test diagnostic, unguarded baseline kept, weakness not acceptable for the final product; D-25 principle (criteria fixed before results).
- **Approved 2026-12-06 (latest):** D-25 final criteria (09 §8); D-26 resolver rule; D-27 product mode saves only what the app offered; D-28 demo-first priority, benchmarking and optimisation to the post-demo backlog.
- **Proposed:** D-07 … D-10.
- **Rejected:** none.

## 8. Pending work
- User commits Phase 2 and v1-A when ready (Claude does not stage or commit).
- **Next (user + teammate, on the PC):** the three-clip smoke test (`10_SMOKE_TEST_QUICKSTART.md`). Then the user reviews the results with Claude, including the D-24 diagnostic.
- **After the user's approval:** v1-B unified frontend (D-21 design, 08 workflow), then the D-24 guard, then the demo.
- **Post-demo backlog (D-28):** Stage B full recording set (09 §9), Stage C live, the model-unavailable check of 09 §4.1, v1-D removals, benchmarking and optimisation.
- (Superseded by D-28: the full set, Stage B and Stage C come after the demo build.)
- Known gaps kept on purpose: global `/api/vlm/history` and the coach singleton; `next_due_ms` unused (F-C6); RSS not returned after close (F-D18); the live app's Qwen-unavailable path is tested only synthetically until Stage C.
- On the PC later: VLM contention benchmark re-run. P2-04 model tiering is post-v1.
- Unresolved evaluation limitations: 04 §9.

## 9. Relevant files
- Core: `kineedge/pipeline.py` (+ `TeachRecording`), `sessions.py`, `exercises.py` + `specs/*.json`, `signals.py`, `movement.py`, `policy.py`, `scheduler.py`, `reference.py`, `config.py`, `vlm.py`, `app.py`; `features.py` is a compatibility wrapper.
- Coach: `kineedge/coach.py`, `web/coach.html`, `web/coach.js`.
- Arm Lab UI: `web/index.html`, `web/app.js`; story: `web/story.*`.
- v1: `kineedge/teach.py` (Demonstration), `kineedge/understanding.py` (evidence, Qwen proposal, resolver, recovery steps), `reference.build_reference(max_reps=3)`, API `/understand` and `/confirm` in `app.py`.
- v1 validation: `benchmarks/v1_validate.py`, `benchmarks/v1_labels_template.json`, protocol `09_V1_VALIDATION_PROTOCOL.md`; results go to `local_data/validation/<time>_<command>/`.
- Evidence: `benchmarks/run.py` (`--out-dir`), `parity.py`, `memory.py`, `vlm_eval.py`, `manifest.json`, `baselines/`, `results.json` (published, untouched).
- Tests: `tests/test_golden.py` + `golden_scenarios.py` (regenerate only deliberately), `test_sessions.py`, `test_exercises.py`, `test_api_contract.py`, `test_uncertainty.py`, v1: `test_v1_supported.py` (success), `test_v1_unsupported_and_failures.py` (unsupported and failure, kept apart), `test_v1_validate.py` (harness), plus the Phase 1 suites.
- Review docs: `docs/post_hackathon_review/00…08, HANDOFF.md` (07 §14 = Phase 2 implementation record; 08 = KineEdge v1 plan, approved; **09 = v1 validation protocol**).

## 10. Recommended next steps
1. Teammate follows `10_SMOKE_TEST_QUICKSTART.md` on the PC (setup, `check`, three clips, labels, `understand --repeats 3`) and returns the listed files.
2. User and Claude review the results (S1/S3 agreed correctly? S2 never agreed? latency?).
3. On the user's approval: build the unified frontend (v1-B), then the D-24 guard.

## 11. Reasons behind important recommendations
- *Migrate-then-delete for Arm Lab*: it is the only Teach & Repeat implementation.
- *VLM as configurator*: one call per teach is selective, verifiable against pose evidence, and changes what the system measures — the only role in which a VLM is both genuine and justified here. Since D-20 this role is mandatory for v1, not optional.
- *Teach without choosing the exercise first*: otherwise the user would pick the exercise and Qwen's proposal would only confirm it; letting Qwen + pose evidence propose the configuration is what makes the VLM decide what is measured.
- *Deterministic FSM policy*: explainable and testable; no data exists to train a learned policy.
- *Foundations first*: refactoring untested code on an unreproducible environment would make every later claim unverifiable.

## 12. Change log
- 2026-12-05 — Session 1: branch `development/post-hackathon` created; audit completed; review documents 00–06 and HANDOFF written. No code changed.
- 2026-12-05 — Phase 1 implemented (uncommitted): `pyproject.toml` + `uv.lock`, explicit OpenCV pin, pinned pose-model URL + SHA and fetch script, cross-platform benchmark hardware info; reference rest window searched only before the peak with a std-based steadiness test (accepts 98/100 noisy demos at 3° vs 71 before); no "below reference" message while still rising; result field renamed `shape_error_deg_median`; **coach praise-filter regex fixed (contained backspace bytes, never matched — F-B13)**; 26 new tests (coach characterization, pipeline behaviour incl. adaptive with rests, reference robustness, real-model smoke, control-character guard); README claims table and macOS setup.
- 2026-12-06 — Phase 1 provisionally accepted. Closing checks: D-00 `.gitignore` change; pytest-cov 7.1.0 added (dev group, `[tool.coverage]` config), coverage 84% `kineedge/`, 89% core; field-rename consumers checked + `tests/test_results_contract.py`; mediapipe reinstall traced to a mislabelled upstream wheel; README limitations for un-rerun benchmarks and unvalidated VLM; 04 §9 added. D-01 approved, D-02/03/04 approved in principle, D-05 deferred. Phase 2 migration plan written (07), decisions D-12…D-17 proposed. Phase 2 not started.
- 2026-12-06 — Phase 1 accepted and committed by the user. **Phase 2 approved (D-12…D-17 + conditions) and implemented (uncommitted).** Clips verified and downloaded; real-video baseline reproduced on the M3 *before* engine changes (parity `main` = Phase 1, identical; full run in `baselines/…_m3_phase1`); hackathon results preserved in `baselines/2026-12-05_hackathon_intel`. WP-0 safety net on the unchanged engine (golden traces, uncertainty paths, API/security contract, v1 fixture). Engine refactor: `config.py`, `exercises.py` + specs, `signals.py`, direction-aware `movement.py`, reference schema v2 with in-memory v1 upgrade, spec-driven `pipeline.py` with `TeachRecording`, `policy.py`, `sessions.py` (idle TTL, eviction, shutdown cleanup), VLM guard + unwired `ExerciseProposal` schema, FastAPI telemetry switched off (F-D17), pydantic pinned. Experimental squat spec works with no engine code. Results: 148 tests pass; goldens and real-clip parity identical; core coverage 96.5 %; memory measured (F-D18). User added D-18 (MacBook for development, teammate PC for inference). Coach untouched (D-12).
- 2026-12-06 — Phase 2 provisionally accepted. User redirected the work to a **KineEdge v1** milestone (D-19) and made the hybrid VLM + MediaPipe architecture a **mandatory requirement** (D-20); D-06 approved (`/story` out of the product). Proposed: `08_KINEEDGE_V1_PLAN.md` (workflow, preserve/integrate/simplify/remove table, v1-A…D plan with two stops, three UI directions, L0–L3 verification with both real models), D-21 design direction, D-22 loopback-only VLM, D-23 exercise set. 05 sequence rewritten; 06 updated. Documentation only — no code changed, nothing staged.
- 2026-12-06 — **v1 plan approved** (D-21 = A + camera-first practice from B; D-22, D-23 approved) with extra requirements (real Qwen + MediaPipe mandatory; test Qwen on the PC before extensive UI; 1–3 teach reps; auto-end must not truncate; separate success vs failure tests; never auto-delete user data). **v1-A backend done (uncommitted):** `kineedge/teach.py` (teach without choosing the exercise; auto-end only after the announced reps + 1.5 s whole-body stillness), `kineedge/understanding.py` (pose evidence, view estimate, Qwen proposal, resolver, recovery instructions), multi-rep reference (`reference.build_reference(max_reps=3)`, median; 1 rep identical to before), API `POST/GET /api/session/{id}/understand`, `POST …/confirm`, health `vlm_help`/`product_mode`, framing prompt per exercise (arm prompt word-for-word unchanged), squat on by default (`KINEEDGE_EXPERIMENTAL=off` hides it), spec `description` field. Tests: `tests/test_v1_supported.py`, `tests/test_v1_unsupported_and_failures.py`, `tests/v1_helpers.py` (scripted Qwen = development only). Validation: `benchmarks/v1_validate.py` (check / understand / adaptive / e2e) + `benchmarks/v1_labels_template.json`. Mac L1 (real MediaPipe, Qwen off) on the 3 Commons jumping-jack clips: pose evidence alone accepted the long clip as a left arm raise (3 reps) — the case Qwen must reject. Continued in the next entry.
- 2026-12-06 — **Validation preparation completed; stopped before any UI work.** Resumed after an interruption, without redoing finished work. Verified on the MacBook M3: branch correct, nothing staged, Phase 2 + v1-A uncommitted; `uv run pytest -q` → 203 passed (+1 strict xfail added for D-24); golden traces unchanged; real-clip parity v1 vs Phase 2 identical. `benchmarks/v1_validate.py` hardened:
  - new `labels` command (decodes clips, checks the label fields; exit 1 when anything is missing — verified);
  - vision probe in `check`;
  - Qwen-alone vs pose-alone vs app grading, `qwen_contribution`, `helped`/`harmed`;
  - adaptive pose calls in labelled rest vs movement;
  - e2e in a temporary reference folder;
  - pre-registered acceptance A1–A3, B1–B10; `--vlm off` never passes;
  - tests in `test_v1_validate.py` (11).
  Labels template rewritten: 20 entries (S smoke, T supported, U unsupported, F failure, P practice). Written: `09_V1_VALIDATION_PROTOCOL.md` (environment, Qwen/LM Studio configuration and recovery, Stage A0 check, model-unavailable check, Stage A smoke test with 3 clips, recording and labelling rules, criteria with consequences, Stage B, files to return). Decision log: D-21/22/23 approved with quotes; D-24 proposed (deferred); D-25 proposed (criteria fixed before results). README fixed: squat default `on`, VLM role in the v1 backend. 08 §4.2 updated to the implemented auto-end rule. **No real Qwen result exists. Nothing staged or committed.** The MacBook LM Studio was not contacted.
- 2026-12-06 — **Independent review: validation preparation provisionally accepted, with corrections; corrections done and verified; stopped.** User decisions: D-24 deferred until the real-Qwen smoke diagnostic, unguarded baseline kept, weakness not acceptable for the final product; D-25 principle approved, final criteria to be presented for approval before any real hybrid evaluation.
  - Resolver (`understanding.resolve`, proposed D-26): `agreed` now requires a camera view confirmed by Qwen or the pose estimate and contradicted by neither. Otherwise `unclear_framing` with `view_disagreement`, `wrong_view` or `view_unclear`. A Qwen framing warning on a measurable movement gives `conflict`/`framing_warning`, never `agreed`. Every decision has `reason` and `next_step`. The `note` field was removed.
  - `v1_validate.py`:
    - every repeated request is graded (`prediction()`); B1 and B3 cover all requests and e2e;
    - A2 covers the check, understand and e2e stages, with failures by code and stage; A3 never counts a failed request as consistent;
    - B8 is `INSUFFICIENT` when a peak is missing; B9 is `INSUFFICIENT` when no rest is observable; B2 is also reported per exercise;
    - full label validation, with anonymous `performer`/`labeled_by` codes;
    - four-image exact-answer vision probe;
    - V0 completeness: partial sets and edited pre-registered fields are reported as PARTIAL;
    - exit status 0/1/2; reports are written on abort, and aborted stages keep earlier rows.
  - Template: `performer` field, U4 `required: false`, new instructions.
  - Tests: 203 → 273 passed, 1 xfailed (unchanged D-24 xfail, no new expected failures). New tests: 21 resolver regression tests; `test_v1_validate.py` from 11 to 64 tests. Golden traces 17/17.
  - The old script was run on equivalent inputs and passed the flawed cases (B1/B3 with a later unsafe request, A3 with failed requests, B8 with missing peaks).
  - Command line checked on the Mac with the Commons plumbing labels (no Qwen): `labels` exit 1; `adaptive` aborted at labels, exit 2, report written.
  - Docs: 09 §0, §2, §4, §5, §7, §8 (rewritten: resolver behaviour, result values, final criteria), §9, §10, §13 revision log; 06 D-24, D-25, D-26; 05; this file (status table, pending approvals, outdated findings annotated).
  - No real Qwen contacted; MacBook LM Studio not contacted. Nothing staged or committed.
- 2026-12-06 — User approved D-25 (final criteria) and D-26 (resolver), decided D-27 (product mode blocks saving after unsupported or abstention) and D-28 (demo first; benchmarking and optimisation to the post-demo backlog; real Qwen + MediaPipe mandatory). `app.confirm` now accepts only the `agreed` configuration or a `conflict` option in product mode (409 "Teach again", nothing written); the old override test was replaced by 3 tests. Tests 275 passed, 1 xfailed (D-24); goldens 17/17. Added `10_SMOKE_TEST_QUICKSTART.md` (one page for the PC). 05, 06, 09 updated. Nothing staged or committed; no Qwen contacted.
- 2026-12-07 — User: "Do not work on more backend validation first… Build the new unified KineEdge demo UI first." New single-page app `web/kineedge.html/.css/.js` served at `/`: Setup → Teach → Confirm → Practice → Summary; purple brand; technical details in a collapsed panel. Coach moved to `/coach`, and `/arm` and `/story` kept; none is linked from the new app. Backend logic unchanged (only the `/` route). Browser-checked in development mode and in product mode with Qwen on the closed port 9: setup, teach on a real clip, Confirm (Qwen unavailable, Try again, development fallback). Practice and Summary were checked for layout only, with placeholder values (no arm or squat clip exists locally). Not yet run end to end: an agreed decision with real Qwen and a live camera. Tests 275 passed, 1 xfailed. Nothing staged or committed; LM Studio not contacted.
