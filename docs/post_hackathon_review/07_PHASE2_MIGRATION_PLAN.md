# 07 — Phase 2 Migration Plan

Status: **approved 2026-12-06 (D-12…D-17) and implemented 2026-12-06; awaiting the user's review.** §0–§13 are the plan as approved; §14 records what was built, the results and every deviation. Written 2026-12-06 after the user's decisions on D-01 to D-05 (see 06).

## 0. Decisions this plan builds on

| ID | Decision (user's words in 06) | What it means for the migration |
|---|---|---|
| D-01 | One unified Teach & Repeat application, focused on dynamic movement analysis rather than static pose matching | The full-body coach's static held-pose matching is **not** carried forward as a product mode. Its reusable parts are integrated; the rest is retired |
| D-02/D-03 | Preserve Arm Lab's useful core algorithms, integrate them into the main application, then eliminate Arm Lab as a separate feature | Arm Lab's backend becomes the engine of the single app. Its page goes only after the unified UI exists |
| D-04 | VLM as compiler, pose as runtime. The VLM must meaningfully influence the validated exercise configuration | Phase 2 must leave room for a teach-time exercise proposal that changes what the engine measures. Phase 2 does not build the proposer |
| D-05 | Numerical targets deferred until reliable baselines exist | Phase 2 acceptance is about equivalence and structure, not new performance numbers |

## 1. Goal and non-goals of Phase 2

**Goal:** one session-based movement engine that:
- runs every live analysis;
- is configured by a declarative exercise specification;
- isolates sessions from each other;
- reproduces today's arm-raise behaviour exactly.

The engine needs room for two later features:
- a VLM-proposed, user-confirmed configuration (Phase 3);
- an adaptive inference policy that can save work end to end (Phase 6).

**Non-goals in Phase 2:**
- no UI changes;
- no removal of `/arm` or of the coach;
- no VLM proposer;
- no DTW;
- no new adaptive policy;
- no new benchmark claims.

The main page and `/arm` keep working throughout.

## 2. Component disposition (both applications, whole migration)

Legend:
- **Preserve:** kept as is, apart from small adaptations.
- **Integrate:** moved into the unified engine or UI, generalised.
- **Replace:** superseded by a new design.
- **Remove:** deleted.

The phase is when the change happens (see §11).

### 2.1 Arm Lab (`/arm`) — backend

| Component | Today | Disposition | Phase | Notes |
|---|---|---|---|---|
| `Pipeline` (`pipeline.py`) | Single path for API and benchmarks, one hard-coded feature | **Integrate**: configured by an `ExerciseSpec`; same processing order | 2 | Must stay the single path shared by API and benchmarks (evaluation validity) |
| `Scheduler`/`MotionMeter` (`scheduler.py`) | Fixed/adaptive FSM, pixel motion | **Preserve** behind a `Policy` interface | 2 | Behaviour identical (D-10). Redesign is Phase 6 |
| `features.observe` + reason codes | Arm-to-torso angle with visibility gating | **Integrate** into a generic `signals` module driven by the spec; `features.py` stays as a compatibility wrapper | 2 | Reason codes (`NO_PERSON`, `MISSING_JOINT`, `LOW_VISIBILITY`, `OUT_OF_FRAME`, `NONFINITE`, `DEGENERATE`, `STALE`) unchanged |
| `RepDetector` (`movement.py`) | Hysteresis on an increasing angle | **Integrate**: direction-aware (increase/decrease), parameters from spec, same defaults | 2 | Robust in probes (σ up to 12°) |
| `compare` | 32-point time-normalised MAE | **Preserve** | 2 → replaced by DTW + tempo in Phase 5 | Phase 1 field rename already done |
| Reference store (`reference.py`) | Schema v1, atomic JSON per reference | **Integrate**: schema v2 adds `spec_version` and `direction`; v1 files stay loadable | 2 | v1 already records `exercise_id: single_arm_raise_front` and `feature_version`, so mapping is exact |
| Teach auto-capture | Builds a reference once a full raise-and-return is seen | **Preserve**; spec-aware | 2 | |
| `framing.py` rule baseline | Framing categories from landmarks | **Preserve**; later also used as pose evidence when validating VLM proposals | 2/3 | Still the baseline the VLM must beat |
| `VLMWorker` + framing task (`vlm.py`) | One request in flight, cooldown, schema-constrained, loopback only | **Integrate**: generalised to named tasks (framing now; exercise proposal and recovery check later). Exported helpers used by the coach keep their names | 2 | |
| Auto VLM after 2 s unreliable tracking (`app.py`) | Display-only framing check | **Preserve** in Phase 2. Becomes a policy-driven recovery check later | 2 → 6 | |
| Session model + `/api/session*` (`app.py`) | Per-session pipeline, consent, single-flight, max 4 sessions | **Integrate** into a `SessionManager`. Same URL paths and response fields | 2 | Basis for session isolation (§4) |
| `/api/vlm/history` | Global, in memory, keyframes from all sessions | **Preserve** in Phase 2 (Arm Lab UI uses it). **Replace** with a per-session diagnostics view | 4 | Isolation gap, documented in §4 |
| `/api/references` | List/delete | **Preserve** | — | |
| `/api/results` | Serves `results.json` | **Preserve** until D-06 is decided | — | Contract test added in Phase 1 closing |
| Benchmark harness (`benchmarks/run.py`) | Paired fixed vs adaptive, subprocess per run | **Preserve**; builds the pipeline through the spec registry | 2 | Parity check in §6 |

### 2.2 Arm Lab — frontend

| Component | Disposition | Phase |
|---|---|---|
| `/arm` route, `web/index.html`, `web/app.js` | **Remove** after the unified UI covers Teach → Practise → Summary | 4 |
| UX patterns: "cannot assess" overlay with reason, required-joint chips, hands-free teach capture, countdown, per-rep summary | **Integrate** into the unified UI | 4 |
| Scheduler selector, debug strip, call counters, VLM prompt/token panel | **Replace** with a developer diagnostics view behind a toggle | 4 |
| Benchmark evidence tables in the app (`common.js` `renderEvidence`, `renderVlmEval`) | **Remove** from the product UI. They stay in README and the presentation | 4 |
| "Arm lab" wording (nav, README, story, presentation) | **Remove** | 4 |

### 2.3 Full-body coach (`/`)

| Component | Today | Disposition | Phase | Notes |
|---|---|---|---|---|
| Global `coach.S` state and `/api/coach/*` routes | Process-wide singleton (races, no isolation) | **Frozen** in Phases 2–3, then **Remove** | 4 | Fixing isolation in code that will be deleted is wasted work (D-12) |
| `JOINTS` triplets + `measure` (9 angles + lean) | Full-body angle extraction | **Integrate** as signal definitions in the spec library (knee, hip, elbow, shoulder angles; trunk lean) | 2 (definitions), 5 (specs that use them) | Lean becomes a secondary "trunk compensation" check later (P2-05) |
| `differences` (fixed per-joint tolerances 18–25°) | Generic, not personal | **Replace** with comparison to the personal reference | 2 onward | The tolerances are not personal and not validated |
| Cue wording ("raise your left arm higher", "straighten your left knee") | Template strings | **Integrate** as spec feedback templates, driven by reference comparison | 4/5 | |
| Hold state machine (`HOLD_MS`, re-arm at 65%) | Static-pose matching | **Remove** | 4 | Out of scope under D-01 (see D-12 for isometric holds) |
| `extract`, `distance`, `is_neutral` (held-pose segmentation of uploaded video) | Static poses | **Remove** | 4 | Teaching from a video file is kept as a UI source (below), segmented by the dynamic engine |
| Timed VLM advice every ~3.5 s (`/api/coach/advice`) | VLM rephrases rule cues | **Remove** (D-04) | 4 | |
| Output guard (`vlm.BANNED`, praise filter) | Filters model text | **Integrate** as a shared output guard for any VLM text shown to the user | 2 | The praise filter is only relevant to coaching sentences, so it goes with them |
| Pose store `local_data/coach_poses.json` (contains pictures of the user) | Saved automatically | **Remove** the feature. The existing file is **not** deleted automatically; the README tells the user how to delete it | 4 | Deleting user data without consent is not acceptable |
| `coach.html`, `coach.js` | Main page | **Remove** | 4 | |
| UI pieces: full-body skeleton overlay, teach from a video file, countdown and beep, optional local voice, full screen, big rep counter | | **Integrate** into the unified UI | 4 | Voice wording will no longer say "Windows voice" |

### 2.4 Shared

| Component | Disposition |
|---|---|
| `pose.py` `PoseBackend` (VIDEO mode, per-session instance) | **Preserve**. A `tier` argument is reserved (Lite only for now) |
| Security middleware (TrustedHost, origin check, CSP, body limits) | **Preserve**; add tests for each header |
| `/story` page | Undecided (D-06). Not touched in Phase 2 |

## 3. Target module structure after Phase 2

The package stays flat to limit churn; existing modules keep their public names.

```
kineedge/
  config.py      NEW  Settings from env vars (5 existing + session limits, idle TTL, log options), one place
  exercises.py   NEW  ExerciseSpec (pydantic) + registry; loads kineedge/specs/*.json
  specs/         NEW  single_arm_raise_front.json (validated, parity), squat_knee_side.json (experimental)
  signals.py     NEW  generic landmark → signal extraction with the existing gating and reason codes
  policy.py      NEW  Policy interface; FixedPolicy and AdaptivePolicy wrap today's Scheduler unchanged
  sessions.py    NEW  Session + SessionManager (moved out of app.py; per-session state only)
  schemas.py     NEW  pydantic response models describing today's wire format (contract tests)
  pipeline.py    CHANGED  takes a spec; same order of operations
  movement.py    CHANGED  RepDetector direction-aware; defaults unchanged
  reference.py   CHANGED  schema v2 + v1 loading
  features.py    CHANGED  thin wrapper over signals for the arm-raise spec (keeps tests and benchmarks working)
  vlm.py         CHANGED  task registry; framing task unchanged; ExerciseProposal schema defined, not wired
  app.py         CHANGED  routes delegate to SessionManager; lifespan closes all sessions
  coach.py       UNCHANGED (frozen, D-12)
```

## 4. Session isolation

**Problems today:**
- **Coach:** one global state for every tab and request, with known races (F-D1–F-D3).
- **Arm Lab:**
  - Already per session, but the session table is a module global.
  - Sessions are evicted only by count, never by idle time.
  - VLM history is global, so keyframes from one session are visible to any page.

**Phase 2 design:**
- **One `SessionManager` held on `app.state`:**
  - No module-level mutable session state in `app.py`, `pipeline.py` or `sessions.py`.
  - Tests build a fresh manager per test instead of monkeypatching globals.
- **Each session owns:**
  - its pipeline and its own pose backend (MediaPipe VIDEO mode needs per-stream increasing timestamps);
  - a single-flight lock (a second concurrent frame gets 409, as today);
  - its last keyframe and VLM result;
  - created and last-seen times;
  - its teach buffer.
- **Lifecycle:**
  - explicit `finish` and `stop`;
  - a maximum session count (4, as today);
  - **new:** an idle TTL (proposed 120 s), swept on create and on frame;
  - **new:** all sessions closed on server shutdown (lifespan hook).
- **Deliberately shared resources:**
  - The VLM worker: one request in flight for the whole process. This is a resource limit, not session state, and results are keyed by session.
  - The reference store: one file per reference with atomic writes.
  - Read-only configuration.
- **Known gap kept in Phase 2:** global `/api/vlm/history`. The Arm Lab UI shows it across sessions, so changing it now breaks the page that is our regression client. It is replaced by per-session diagnostics in Phase 4. Risk is low: loopback-only, single user, in memory.
- **Coach:** stays a singleton until removed in Phase 4 (D-12). Documented as a known issue, not fixed.

**Tests:**
- Two sessions with interleaved frames keep independent counts, phases and references.
- Finishing one session leaves the other intact.
- An evicted or idle-expired session returns 404.
- A VLM result for session A never appears in B.
- Concurrent frames to one session: exactly one succeeds, the rest get 409, checked with a thread pool.
- After shutdown, every backend's `close()` has been called.

## 5. Exercise extensibility (start of P1-02)

**`ExerciseSpec`** is a developer-authored, schema-validated data file:

```
id, version, status (validated | experimental), name
views: [front | side]                  -- the engine abstains or refuses other views
sides: single (bilateral reserved)
signal: {type: angle, points: [hip, shoulder, elbow]}    (side-resolved to landmark indices)
        or {type: segment_to_vertical, from, to}            (reserved)
direction: increase | decrease
required_landmarks: names, used for gating and for the "keep your … visible" text
detection: min_amplitude_deg, start/high/finish fractions, max_gap_ms, min/max rep ms  (defaults = today's constants)
feedback: plain-language names for parts and movement ("raise", "bend")
```

**Rules:**
- The numbers in a spec are engineering detection parameters, not clinical thresholds.
- Personal values (rest, peak, duration, trajectory) always come from the user's own reference, measured by pose.

**Phase 2 delivers two specs:**
- `single_arm_raise_front`: must reproduce today's behaviour exactly (golden traces, §6).
- `squat_knee_side`: experimental, decreasing direction, side view.
  - It exists to prove that a new exercise needs only a spec file plus tests, with no engine code.
  - It is tested on synthetic traces only, hidden from every UI, and makes no accuracy claim.

**References:**
- v2 adds `spec_version` and `direction`.
- v1 files load as `single_arm_raise_front` v1.
- A reference whose spec is unknown or newer is refused with a clear "teach again" message, never silently reinterpreted.

**Teach buffer (needed by D-04):**
- A teach session keeps the full landmark sequence in memory (not on disk; the current cap of 2000 samples), not only one angle.
- This lets the exercise be confirmed after the demonstration (Phase 3) and the reference be computed for the confirmed spec.
- Without this, the VLM could not change what is measured.

## 6. Regression testing

**Order of work:** the safety net comes first (WP-0), before any refactor, and runs against the current code.

1. **Golden traces:**
   - The current `Pipeline` runs over about 10 deterministic synthetic scenarios, each in fixed and adaptive mode:
     - reps with rests;
     - continuous reps;
     - no person;
     - low visibility;
     - joint out of frame;
     - tracking gap (interrupted rep);
     - too-long rep;
     - stale observation;
     - teach with auto-capture;
     - practice with a short rep.
   - Every per-frame result and the summary are stored under `tests/golden/`. Timing-only fields (pose latency) are excluded.
   - The arm-raise spec must reproduce them **exactly**.
2. **API contract:**
   - The `/api/session*` request and response fields stay identical. `web/app.js` is the consumer until Phase 4.
   - `schemas.py` models are checked against real responses.
   - The `/api/results` contract test (Phase 1) stays.
3. **Reference compatibility:** a v1 reference fixture loads and can be used for practice under the new code.
4. **Coverage gaps closed first:**
   - Currently uncovered abstention and interruption paths get tests: `TOO_LONG`, interrupted-rep recording, `STALE`, `MISSING_JOINT`, `NONFINITE`, `DEGENERATE`, and the reference "interrupted during teach" path.
   - Target: ≥ 90% line coverage for core movement modules; today 89% for pose, features, framing, movement, pipeline, reference and scheduler together.
5. **Coach freeze:** the 15 coach tests stay green with no edits.
6. **Benchmark parity on real video (needs D-16):**
   - Run `benchmarks/run.py` on `main`'s pipeline and on the Phase 2 pipeline with the same clips.
   - Pose calls, rep counts and interruptions must be identical per run. Timings will differ and are not compared.
   - Without the clips, parity rests on synthetic golden traces only, and the report will say so.
7. **Security headers and loopback guards:** explicit tests (CSP, `no-store`, cross-origin refusal, body limits).

## 7. Compatibility with "VLM as compiler" (Phase 3)

**What Phase 2 adds:**
- `vlm.py` gets a task registry. Each task has a prompt, a strict JSON schema, a parser and an output guard.
- The existing framing task moves in unchanged.
- An `ExerciseProposal` schema is defined but not called:

  ```
  exercise_id: enum(spec ids) | "unsupported"
  side:        left | right | both | unclear
  view:        front | side | oblique | unclear
  posture:     standing | seated | lying | unclear
  framing:     list of framing categories
  observation: short text, guarded
  ```

  The schema contains **no numeric fields**. The VLM cannot emit joint measurements or thresholds by construction, as D-04 and the user brief require.

**How it will influence the engine (Phase 3):**
- The proposal selects the spec, side and view. These decide which signal is computed, which landmarks are required, which direction is a repetition, and when to abstain.
- Pose evidence validates the proposal:
  - which joints actually moved most in the teach buffer;
  - landmark visibility;
  - shoulder/hip width ratio for view.
- Conflicts are resolved deterministically, and the user confirms.
- The confirmed spec builds the reference from the in-memory teach buffer (§5).

**Ablation required later:** rules-only vs VLM-only vs hybrid proposal accuracy. If the VLM adds nothing, its role is re-scoped and reported honestly.

## 8. Compatibility with adaptive inference (Phase 6)

**Policy interface:** `Policy.decide(ctx) -> Decision`.
- **Context:**
  - time, pixel motion, tracking OK, repetition active;
  - reserved: presence, and landmark motion of the spec's relevant joints.
- **Decision:**
  - run pose or not, `next_due_ms`, state;
  - reserved: model tier, request a VLM recovery check.
- Phase 2 implements only today's fixed and adaptive behaviour behind it, unchanged (D-10).

**Frame responses gain two additive fields:** `policy.next_due_ms` and `policy.state`.
- The current UI ignores them.
- Phase 6 uses them to stop the browser encoding and uploading frames that would be skipped. This is the missing end-to-end saving (F-C6).

**Pose tier:** `PoseBackend` gets a reserved `tier` argument (Lite only) for the model-tiering experiment (P2-04).

## 9. Observability and configuration (P1-07)

- **`config.py`:** one `Settings` object built from environment variables:
  - `KINEEDGE_VLM`, `KINEEDGE_VLM_URL`, `KINEEDGE_VLM_MODEL`, `KINEEDGE_POSE_MODEL`, `KINEEDGE_REF_DIR`;
  - plus session limit and idle TTL.
  - Modules read settings instead of their own `os.environ` lookups.
- **Structured logs:**
  - JSON lines on stderr by default; writing to a file is opt-in.
  - Events only: session created/closed/evicted, reference saved/refused with reason, VLM task status and latency, errors.
  - **Never** images, landmarks or angle streams (privacy).
- **Pydantic response models** describe the existing wire format; no field changes.

## 10. Work packages for Phase 2

| WP | Content | Main files | Tests | Done when |
|---|---|---|---|---|
| WP-0 | Safety net on current code: golden traces, API contract, v1 reference fixture, coverage gaps, security-header tests | `tests/golden/*`, `tests/test_golden.py`, `tests/test_api_contract.py` | new | All green on current code, before any refactor |
| WP-1 | Settings + structured logging | `config.py`, small edits where env vars are read | config/log tests | Behaviour unchanged; golden traces identical |
| WP-2 | Spec layer + generic signals | `exercises.py`, `specs/*.json`, `signals.py`, `features.py` wrapper | spec validation, signal gating per reason code | Both specs load; invalid specs rejected with clear errors |
| WP-3 | Engine on specs; direction-aware detector; reference v2 + v1 load; teach landmark buffer | `pipeline.py`, `movement.py`, `reference.py` | golden traces, squat synthetic tests, v1/v2 references | Arm raise identical to golden; squat counts on synthetic data without engine changes |
| WP-4 | Policy interface + `next_due_ms` | `policy.py`, `pipeline.py` | fixed/adaptive parity, field present | Golden traces identical |
| WP-5 | SessionManager, idle TTL, lifespan cleanup | `sessions.py`, `app.py` | isolation tests (§4) | No module-level session state outside the frozen coach |
| WP-6 | VLM task registry, shared output guard, `ExerciseProposal` schema (unwired) | `vlm.py` | framing unchanged, guard, schema has no numbers | Existing VLM tests unchanged and green |
| WP-7 | Benchmarks through the spec registry; parity run if D-16 | `benchmarks/run.py` | dry-run import test | Synthetic parity; real-clip parity if approved |
| WP-8 | README architecture section, review docs, HANDOFF | docs | — | Docs match the code |

**Complexity:** L overall. WP-0 and WP-3 carry most of the risk.

**Acceptance for Phase 2 as a whole:**
- All existing tests pass unchanged, including the 15 coach tests.
- Golden traces are identical.
- Isolation tests pass.
- The experimental spec works without engine edits.
- v1 references load.
- `/` and `/arm` still work in a manual smoke test.
- Core coverage ≥ 90%.

## 11. Revised phase sequence after D-01 / D-04 (proposal, D-17)

| Phase | Content | Why in this order |
|---|---|---|
| 2 | Unified engine (this plan) | Foundation for everything else |
| 3 | Semantic configuration backend: rules proposer, VLM proposer, validator, confirm API; offline evaluation harness | Lets the unified UI ship with a real VLM step. Without labelled teach videos (D-08) it can be unit-tested with mocks and smoke-tested with LM Studio only |
| 4 | Unified UI at `/` (Set up → Teach → Confirm → Practise → Summary); remove Arm Lab and the coach; diagnostics view; D-06 | Arm Lab removal moves from Phase 5 to Phase 4, and the main page never loses a working flow |
| 5 | Exercise library (≥ 4 validated specs), DTW + tempo, reference variability band | Previously Phase 3. Needs the engine (2) and benefits from the UI (4) for recording |
| 6 | Adaptive policy v2 + evaluation; targets set once baselines exist (D-05) | Unchanged in substance |
| 7 | Enhancements (P2-02, P2-03, P2-05, P2-06) | Unchanged |

Compared with 05, the change is to swap the old Phase 3 (specs + alignment) with the semantic configuration and UI work.

## 12. Risks

| Risk | Mitigation |
|---|---|
| Refactor silently changes counts or abstention | Golden traces captured before refactoring; exact equality required |
| Benchmarks change meaning | Same pipeline path; parity run (D-16) or explicit statement that only synthetic parity was checked |
| Arm Lab UI breaks during Phase 2 | API contract test; Arm Lab UI is the regression client until Phase 4 |
| Spec layer over-engineered for one exercise | Only two specs, schema limited to fields the engine uses; reserved fields are documented, not implemented |
| Teach buffer increases memory | Capped at today's 2000 samples × 33 landmarks; in memory only, dropped on session end |
| Coach races remain for two phases | Documented; single local user; removed in Phase 4 |
| Old saved references become unusable | v1 loading test; clear "teach again" message for anything unknown |

## 13. Decisions needed before Phase 2 starts (all decided 2026-12-06, see 06)

See 06 for the full entries: D-12 (coach frozen, then removed), D-13 (specs are developer-authored; the VLM only selects), D-14 (teach keeps landmarks in memory), D-15 (explicit `pydantic` pin), D-16 (download benchmark clips for parity), D-17 (revised phase order).

## 14. Implementation record (2026-12-06)

Additional conditions from the approval: reproduce the real-video baseline before changing the engine and keep historical results separately; do not freeze known bugs in goldens; test concurrency, cleanup and memory; no exercise-specific logic in the core; squat experimental only; do not build later phases early; keep Arm Lab working. During the work the user added D-18 (MacBook for development, teammate's PC for demanding inference).

### 14.1 Order actually followed
1. Clips verified (Commons API: licence, size, SHA-1, review status) and downloaded (D-16).
2. **Baseline before any engine change:** `benchmarks/parity.py` on `git archive` exports of `main` and Phase 1 → identical behaviour; full `run.py` on the Phase 1 export → `benchmarks/baselines/2026-12-06_m3_phase1/`. Hackathon results copied unchanged to `baselines/2026-12-05_hackathon_intel/`; `benchmarks/results.json` untouched.
3. **WP-0 on the unchanged engine:** golden traces (11 scenarios, 17 runs, `tests/golden/traces.json.gz`), uncertainty-path tests, API contract + security tests, v1 reference fixture. All green before refactoring.
4. WP-1…WP-6, then parity, full benchmark, memory benchmark, live-server smoke test.

### 14.2 Golden review (no known bug frozen)
Every scenario was inspected before freezing. Frozen: decisions (scheduling, tracking, reason codes, phases, rep/interruption events, thresholds, counters) and the current comparison method's numbers (documented as method output to be regenerated deliberately in Phase 5, F-B3). Partial raises below 50 % not counting (F-B7) is intended behaviour. One scenario was corrected before freezing because my first version did not exercise its path (a 16 s raise finished inside 15 s after thresholds; changed to 20 s so TOO_LONG fires). No output was found that matches a known bug.

### 14.3 Acceptance results

| Criterion | Result |
|---|---|
| Existing tests unchanged and green (incl. 15 coach tests) | Yes: no existing test file edited; 148 passed |
| Golden traces identical | Yes, all 17 runs (additive fields allowed: `policy`, `exercise_id`, `teach_recording`) |
| Real-clip parity | Identical per-frame decisions vs `main` and Phase 1, both modes, all clips; identical rebuilt reference |
| Isolation tests (§4) | Interleaved sessions, teach recordings, idle expiry, eviction, per-session VLM results, single-flight (6 threads → 1×200, 5×409), parallel sessions not serialised, busy session never swept, shutdown closes all, memory released on close |
| Experimental spec without engine edits | Squat counts, abstains with its own joint names, auto-captures in teach; a test asserts no core module mentions it |
| v1 references load | Upgraded in memory (file untouched); same practice result as v2; unknown/changed definitions refused with "teach it again" |
| `/` and `/arm` work | Both pages load without console errors; real-model HTTP run: teach saved, practice 8/8, no-person abstains, auto VLM check fires. Live camera not tested |
| Core coverage ≥ 90 % | 96.5 % (same module set as before: was 89 %); 97.1 % incl. new modules; `kineedge/` 92.1 % (was 84 %) |

### 14.4 Measurements (Apple M3, 8 GB; development machine, D-18)
- Benchmark, Phase 2 vs Phase 1 on the same machine: pose calls and reps identical; process CPU and pipeline wall time within ±2 % (noise); pose p50 ≈ 8.2 ms.
- Memory (`benchmarks/memory.py`): imports ≈ 118 MiB RSS; each extra live session ≈ +52 MiB (one MediaPipe instance each); 4 live sessions ≈ 425 MiB. A 39 s teach of the long clip keeps 581 landmark frames + 5 keyframes = **0.34 MB** (limit: 60 s, 2000 pose calls, 8 keyframes; worst-case test with noise frames < 2 MB). RSS is not returned after close and plateaus around 530–620 MiB over 120 create/close cycles; Python heap flat (F-D18).

### 14.5 Deviations from the plan
| Plan | Done instead | Why |
|---|---|---|
| Spec `status: validated \| experimental` | `supported \| experimental` | "Validated" could be read as clinical validation |
| `schemas.py` with pydantic response models | Contract tests (`test_api_contract.py`, goldens) | Duplicating a 25-key dict adds no runtime check; models fit better with the Phase 4 API |
| VLM task registry | `guard_text`, `exercise_proposal_schema()`, `FRAMING_SPECS`; no registry | Only one task exists; the registry arrives with the second task in Phase 3 |
| `PoseBackend(tier=…)` reserved | Not added | P2-04 experiment; to run on the teammate's PC (D-18) |
| Teach buffer = all landmarks, 2000 samples | Landmarks (float32) + ≤ 8 small JPEG keyframes, 60 s / 2000-call limits, idle cleanup | D-14 approved with modifications |
| Benchmarks build the pipeline through the registry | Default spec (= arm raise) | Same object; keeps `parity.py` able to run older code |
| — | `GET /api/exercises`, `exercise_id` on session create, `KINEEDGE_EXPERIMENTAL` opt-in | Experimental specs must be reachable for tests but never by accident |
| — | VLM framing check refused for non-arm specs | Its prompt names the arm-raise joints |
| — | FastAPI telemetry switched off explicitly | F-D17 |
| — | `run.py --out-dir`, `parity.py`, `memory.py`, `baselines/` | Keep historical results separate; measure behaviour and memory |

### 14.6 Still open after Phase 2
- Global `/api/vlm/history` (cross-session keyframes, in memory) until Phase 4; coach singleton until Phase 4 (D-12).
- `next_due_ms` is reported but unused; the browser still uploads every frame (F-C6, Phase 6).
- Framing prompt and the Arm Lab UI are arm-specific.
- RSS not returned after sessions close (F-D18); a pool that reuses pose backends is an option for later.
- VLM contention benchmark not re-run (needs LM Studio; teammate's PC).
