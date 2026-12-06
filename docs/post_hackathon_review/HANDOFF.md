# HANDOFF — KineEdge post-hackathon work

**Read this first in every new session. Keep it updated after every step.**
Last updated: 2026-12-06 (session 1 continued: Phase 1 closing checks + Phase 2 plan).

## 0. Hard rules (persistent until the user changes them)

### Approval gate
- **Phase 1 (Foundations: P0-01, P0-02, P0-04, P0-05) was approved on 2026-12-05** and **provisionally accepted on 2026-12-06** ("Keep all completed fixes"). The user's closing checks (D-00, pytest-cov, field-rename consumers, MediaPipe reinstall, docs) are done; the user commits.
- **Phase 2 is NOT approved.** The user asked for a migration plan only ("Do not implement Phase 2 yet"). Plan: `07_PHASE2_MIGRATION_PLAN.md`. Decisions D-12…D-17 await approval. No Arm Lab removal, no engine unification, no UI work until then.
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
- Not a medical device: no diagnosis, prescription, or safety judgement.
- VLM must remain a genuine component that influences processing; it must not produce numeric joint measurements or clinical thresholds.
- Arm Lab must not remain a user-facing feature (not just renamed); preserve its useful algorithms.
- UI: professional, accessible, coherent; avoid glassmorphism, decorative gradients, card overload, gratuitous icons. Presentation storyboard stays separate from the app.

## 1. Project vision (short)
Personal, privacy-conscious, efficient movement-analysis assistant for practising already-approved exercises alone. Teach & Repeat: record a reference → system understands it (pose + VLM) → user confirms context → personal reference → practice is compared with it → descriptive feedback or abstention. Three adaptations: semantic, personal, computational. Full detail: `00_PROJECT_CONTEXT.md`.

## 2. Current repository state
- Branch `development/post-hackathon`, HEAD `a636ed8` (= `main`); Phase 1 changes are **uncommitted** in the working tree (user commits manually).
- `.gitignore` (D-00 approved): `/docs/*` + `!/docs/post_hackathon_review/`, so these review docs are now visible to Git (untracked until the user adds them); everything else under `docs/` stays ignored. `.coverage`, `.coverage.*`, `htmlcov/` added.
- Modified: `.gitignore`, `README.md`, `benchmarks/run.py`, `kineedge/coach.py`, `kineedge/pipeline.py`, `kineedge/pose.py`, `kineedge/reference.py`, `requirements.txt`. New: `pyproject.toml`, `uv.lock`, `scripts/fetch_pose_model.py`, `tests/test_coach.py`, `tests/test_environment.py`, `tests/test_pipeline_behaviour.py`, `tests/test_reference_robustness.py`, `tests/test_results_contract.py`, `docs/post_hackathon_review/*`.
- `benchmarks/results.json` and `RESULTS.md` were **not** modified (they still use the old field name `peak_shape_error_deg_median`; new runs write `shape_error_deg_median`).
- Local machine: macOS 14.4, Apple M3, 8 GB. `.venv` (Python 3.12.13, via `uv sync`) and `local_data/models/pose_landmarker_lite.task` (SHA verified) exist locally (both git-ignored). No LM Studio, no benchmark clips, so benchmarks cannot be re-run here.
- Tests: `uv run pytest -q` → 51 passed (baseline before Phase 1: 23 passed on the same machine).
- Coverage (`uv run pytest --cov`, pytest-cov 7.1.0 approved 2026-12-06): `kineedge/` 84% lines; core movement modules (pose, features, framing, movement, pipeline, reference, scheduler) 89%; `app.py` 78%, `vlm.py` 69%, `coach.py` 84%; `benchmarks/` and `scripts/` 0% (run manually). Untested core paths: TOO_LONG and interrupted-rep recording, STALE, MISSING_JOINT/NONFINITE/DEGENERATE, reference "interrupted during teach".
- `uv sync` reinstalls mediapipe every time: **cause found** — the `macosx_11_0_universal2` wheel of mediapipe 0.10.21 declares `Tag: cp312-cp312-macosx_14_0_x86_64` in its own `WHEEL` file (upstream packaging error, also in uv's cache copy). uv compares installed tags with the platform (arm64), sees a mismatch and reinstalls from cache. Harmless: the binary is universal (arm64 slice), Python runs natively (`platform.machine()` = arm64). No fix needed; disappears if mediapipe is upgraded (D-09).
- Results-field rename (`peak_shape_error_deg_median` → `shape_error_deg_median`) checked: the only reader is `run.py` itself in the same run (`run.py:205`); `story.js` reads summary/comparison fields only; `app.js` reads live per-rep `shape_error_deg`; `vlm_eval.py` rewrites only `vlm_eval`; presentation is static. Guarded by `tests/test_results_contract.py`.

## 3. Completed investigation steps
1. Git state inspected (clean tree, no stashes, branches listed) → branch created.
2. Every source, web, test, benchmark, presentation and doc file read.
3. Execution paths traced for `/` (coach) and `/arm` (Teach & Repeat).
4. Arm Lab references enumerated (03 §3).
5. `results.json` raw runs inspected (scheduler transitions, pose calls).
6. Synthetic probes of `movement.py`/`reference.py` executed from a scratch script (02 §Probes). `node --check` on web JS (OK).
7. Not done: pytest, server run, benchmarks (dependencies missing; install needs approval).

## 4. Important findings (top 10)
1. **Arm Lab (`/arm`) is the original Teach & Repeat implementation**; the full-body coach at `/` is a later pivot. Removing Arm Lab naively deletes the project's core.
2. The VLM influences nothing: display-only framing labels in `/arm`; sentence rephrasing every ~3.5 s in `/`.
3. On its only evaluation, the VLM (6/8) is worse than a rule baseline (7/8).
4. The adaptive scheduler made **0 state transitions** on every clip containing a person; savings exist only on a no-person clip.
5. Adaptation saves only the pose call; every frame is still encoded, uploaded and decoded.
6. The main page has no adaptive scheduling, a global singleton state with races, no consent step, and zero tests.
7. Rep counting logic is robust (synthetic noise to σ=12°); reference building is fragile (acceptance 38/50 at σ=3°) and can report "movement too small" wrongly.
8. Trajectory comparison has no temporal alignment; tempo differences show up as 10–21° "shape error".
9. Evaluation labels are machine-assisted, partly non-blind; reference not independent of the main test clip; no movement-quality ground truth.
10. Windows-only setup and benchmarks; user is on macOS.

Details with file:line evidence: `02_TECHNICAL_FINDINGS.md`.

## 5. Open questions for the user
- Approve Phase 2 as planned in 07, and decide D-12 (coach frozen then removed), D-13 (specs developer-authored, VLM selects), D-14 (teach landmarks kept in memory), D-15 (explicit pydantic pin), D-16 (download benchmark clips for parity), D-17 (revised phase order).
- D-08: Is collecting a small consented dataset (volunteers) feasible? (Needed to evaluate the VLM proposer in Phase 3.)
- D-06: Retire `/story`?
- CI (GitHub Actions) still not approved.
- Is the external showcase site (`sajjad-shahali.github.io/kineedge-showcase`) and co-author Sajjad Shahali's work to be kept in sync with this branch? (Not investigated.)

## 6. Known problems
See `02_TECHNICAL_FINDINGS.md` (IDs F-A*, F-B*, F-C*, F-D*, F-E*) and `01_REPOSITORY_AUDIT.md` §6 (DI-1…DI-10).

## 7. Decisions
- **Approved:** D-G1 Git workflow rules; D-11 Phase 1 first (2026-12-05); D-00 docs tracked, D-01 one unified Teach & Repeat app for dynamic movement (2026-12-06).
- **Approved in principle:** D-02/D-03 migrate Arm Lab's core then remove Arm Lab; D-04 VLM as compiler, pose as runtime (2026-12-06).
- **Deferred:** D-05 numeric targets until reliable baselines exist (2026-12-06).
- **Proposed (awaiting approval):** D-06 … D-10, D-12 … D-17 (`06_DECISIONS_AND_APPROVALS.md`).
- **Rejected:** none. (User brief already rejects "rename Arm Lab only".)

## 8. Pending work
- User reviews and commits Phase 1 including the closing checks (suggested commit message in the 2026-12-06 report).
- Phase 1 leftovers: CI (needs approval); F-B14 (coach re-arm threshold) and F-B15 (tie ordering) pinned by tests, not fixed — moot once the coach is removed (D-12).
- **Unresolved limitations** (04 §9): real-video benchmarks not re-run since the hackathon (and the benchmark reference is rebuilt with the Phase 1 reference code, so counts may change); VLM not validated for any task the product needs.
- Next phase (not approved): **Phase 2 — Unify engine**, detailed in `07_PHASE2_MIGRATION_PLAN.md` (WP-0 safety net first: golden traces on current code).

## 9. Relevant files
- Core: `kineedge/pipeline.py`, `scheduler.py`, `movement.py`, `reference.py`, `features.py`, `vlm.py`, `app.py`.
- Coach: `kineedge/coach.py`, `web/coach.html`, `web/coach.js`.
- Arm Lab UI: `web/index.html`, `web/app.js`; story: `web/story.*`.
- Evidence: `benchmarks/run.py`, `vlm_eval.py`, `manifest.json`, `results.json`, `RESULTS.md`.
- Tests: `tests/test_core.py`, `tests/test_api.py`.
- Review docs: `docs/post_hackathon_review/00…07, HANDOFF.md`.

## 10. Recommended next steps
1. User reviews `07_PHASE2_MIGRATION_PLAN.md` and decides D-12…D-17.
2. On Phase 2 approval: start with WP-0 (golden traces, API contract, v1 reference fixture, coverage gaps) against the **current** code, before any refactor; then WP-1…WP-8 in order; report per §0 and stop.

## 11. Reasons behind important recommendations
- *Migrate-then-delete for Arm Lab*: it is the only Teach & Repeat implementation.
- *VLM as configurator*: one call per teach is selective, verifiable against pose evidence, and changes what the system measures — the only role in which a VLM is both genuine and justified here.
- *Deterministic FSM policy*: explainable and testable; no data exists to train a learned policy.
- *Foundations first*: refactoring untested code on an unreproducible environment would make every later claim unverifiable.

## 12. Change log
- 2026-12-05 — Session 1: branch `development/post-hackathon` created; audit completed; review documents 00–06 and HANDOFF written. No code changed.
- 2026-12-05 — Phase 1 implemented (uncommitted): `pyproject.toml` + `uv.lock`, explicit OpenCV pin, pinned pose-model URL + SHA and fetch script, cross-platform benchmark hardware info; reference rest window searched only before the peak with a std-based steadiness test (accepts 98/100 noisy demos at 3° vs 71 before); no "below reference" message while still rising; result field renamed `shape_error_deg_median`; **coach praise-filter regex fixed (contained backspace bytes, never matched — F-B13)**; 26 new tests (coach characterization, pipeline behaviour incl. adaptive with rests, reference robustness, real-model smoke, control-character guard); README claims table and macOS setup.
- 2026-12-06 — Phase 1 provisionally accepted. Closing checks: D-00 `.gitignore` change; pytest-cov 7.1.0 added (dev group, `[tool.coverage]` config), coverage 84% `kineedge/`, 89% core; field-rename consumers checked + `tests/test_results_contract.py`; mediapipe reinstall traced to a mislabelled upstream wheel; README limitations for un-rerun benchmarks and unvalidated VLM; 04 §9 added. D-01 approved, D-02/03/04 approved in principle, D-05 deferred. Phase 2 migration plan written (07), decisions D-12…D-17 proposed. Phase 2 not started.
