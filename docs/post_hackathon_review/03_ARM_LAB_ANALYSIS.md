# 03 — Arm Lab Analysis

Status: **analysis only — nothing removed.** Removal is roadmap item P1-01 and requires approval (decisions D-02, D-03).

## 1. What Arm Lab is
"Arm lab" is the label of the page at `/arm`. The page itself is titled **"KineEdge — Movement Studio"** with the heading **"Teach. Repeat."** (`web/index.html:5,11,17`). It implements the original Teach & Repeat workflow for one front-view arm raise:

1. Consent + camera/video source + joint-visibility preview.
2. **Teach**: record one raise-and-return; auto-capture; save a personal reference (angle trajectory, rest/peak, duration).
3. **Practise**: count reps against thresholds derived from the personal reference; per-rep comparison (peak, range, shape, duration); abstain when joints are not reliably visible.
4. Fixed vs adaptive pose scheduling (user-selectable).
5. Local VLM framing check on request or after 2 s of unreliable tracking, with prompt/reply/tokens shown.
6. Benchmark evidence panel.

In other words, **Arm Lab is not an experimental side feature: it is the only implementation of the project's original vision** (personal adaptation, computational adaptation, abstention, selective VLM). The full-body coach at `/` is the later addition.

## 2. Why it appears to exist
- Git cannot tell (all code arrived in one commit, `1da0552`; see 01 §7).
- Circumstantial evidence: the story page (`web/story.html`) describes only the arm-raise Teach & Repeat and links to `/` as "the studio" — i.e. the studio used to be at `/`. The presentation has a slide "New in the app — Two modes. One engine." describing the full-body coach as new and noting "The benchmark in this deck covers the Arm lab only." The most likely history: the team built Teach & Repeat (arm raise) first, then late in the hackathon built a more demo-friendly full-body pose coach, moved it to `/`, and relabelled the original as "Arm lab".
- Its user-facing problems are real: single arm only, technical controls, dense debugging panels, a separate page that competes with the main product, and a name that frames the core idea as a lab experiment.

## 3. Where it is implemented (every reference)

### Frontend (user-facing — to be removed/replaced)
| File | Lines | Content |
|---|---|---|
| `web/index.html` | 1-89 (whole file) | Arm-lab page ("Movement studio", "Teach. Repeat.", nav link "Arm lab", scheduler selector, VLM history, evidence) |
| `web/app.js` | 1-258 (whole file) | Arm-lab client: consent, sources, preview/teach/practice sessions, meter, chips, VLM history, summary, evidence |
| `web/coach.html` | 18 | Nav link `<a href="/arm">Arm lab</a>` |
| `web/story.html` | 6, 12, 18, 22-29, 42, 58-60 | Story of the arm-raise studio; links "Studio" to `/` |
| `web/story.js` | 21-39 | Renders Arm-lab benchmark evidence |
| `web/common.js` | 15-29 | `renderEvidence`, `renderVlmEval` (only used by Arm-lab and story pages) |
| `web/app.css` | various | Shared; classes `.meter b`, `.chips`, `.strip`, `.veil`, `.shot` are used mainly by Arm lab |

### Backend
| File | Lines | Content | Arm-lab-specific? |
|---|---|---|---|
| `kineedge/app.py` | 255-257 | `GET /arm` route | Yes — page route only |
| `kineedge/app.py` | 41-66, 96-209 | Session model + `/api/session*` endpoints (preview/teach/practice, frame, finish, stop, context) | API used only by Arm lab, but it is the **Teach & Repeat API** |
| `kineedge/app.py` | 212-244 | VLM history, references CRUD, results | Used by Arm lab / story |
| `kineedge/pipeline.py` | whole | Pipeline (scheduling, observation, rep detection, abstention, feedback) | Core |
| `kineedge/scheduler.py` | whole | MotionMeter + Scheduler | Core |
| `kineedge/features.py` | whole | Arm-to-torso angle + visibility gating (`angle_between` also used by coach) | Core (single feature) |
| `kineedge/movement.py` | whole | RepDetector + compare | Core |
| `kineedge/reference.py` | whole | Personal reference | Core |
| `kineedge/framing.py` | whole | Rule baseline (eval + tests) | Evaluation |
| `kineedge/vlm.py` | whole | VLMWorker + framing classify (coach imports `_http`, `find_model`, `BANNED`, `check_loopback`) | Shared |

### Configuration
`KINEEDGE_REF_DIR` (README.md:157 "Saved Arm lab references"); `SchedulerConfig` defaults; `AUTO_VLM_AFTER_MS` (`app.py:30`); `STALE_MS`, `AUTO_CAPTURE_MIN_DEG` (`pipeline.py:11-12`).

### Docs/benchmarks/presentation
README.md lines 64-70, 77, 86, 93, 139-140, 157, 164, 179, 213, 231; `benchmarks/*` (all benchmarks exercise the Arm-lab pipeline); presentation lines 295-300, 341, 379-398, 452, 551, 564, 688.

Name variants searched: `Arm lab`, `Arm Lab`, `arm-lab`, `arm_lab`, `armlab`, `/arm`, `Movement studio`, `Studio`. Only the forms listed above occur.

## 4. Dependencies
- Main coach (`/`) depends on Arm-lab code only through `features.angle_between` and `vlm` helpers and `pose.PoseBackend`/`ROOT`.
- Benchmarks and all 21 core unit tests depend on the Arm-lab backend.
- Nothing in the coach depends on `/arm`, `app.js`, or `index.html`.

## 5. Problems
1. Separate user-facing feature competing with the main page; inconsistent naming.
2. Scope limited to one arm, front view, one feature.
3. Developer tooling exposed to users (scheduler toggle, call counters, VLM tokens/prompts, benchmark tables).
4. VLM output is display-only.
5. Reference building fragile (02 F-B5); misleading mid-raise feedback (F-B8).
6. Benchmarked adaptation is not demonstrated during exercise (F-C1).

## 6. Functionality to preserve (independently of the page)
| Keep | Why |
|---|---|
| `Pipeline` processing loop (generalised) | Single path shared by API and benchmarks — essential for valid evaluation |
| `Scheduler` / `MotionMeter` (as one policy behind an interface) | Core of computational adaptation |
| Observation validity gating + reason codes + staleness | Core of abstention |
| `RepDetector` (made signal-agnostic) | Robust (P1, P4) |
| Reference schema, validation, atomic storage | Personal adaptation |
| `VLMWorker` (bounded, loopback, schema-constrained) | Correct place for VLM calls |
| Session API concept (per-session state, consent, single-flight) | Replaces the coach's global singleton |
| Benchmark harness (`run.py`) | Paired, subprocess-isolated design is good |
| UI patterns: "CANNOT ASSESS" veil with reason, required-joint chips, teach auto-capture, countdown | Best uncertainty UX in the repo |

Drop: the `/arm` route and page, `app.js` as a separate client, the "Arm lab" label everywhere, scheduler selector and debug strip in the user UI (move to a developer/diagnostics view or the benchmark CLI), evidence tables in the product UI (keep in README/presentation).

## 7. Proposed removal strategy (P1-01, after approval)
Order matters: **migrate first, delete second**, so the Teach & Repeat workflow is never lost.

1. **Freeze behaviour**: add characterization tests for the current `Pipeline`/`RepDetector`/reference/API on synthetic data (most exist) plus a recorded-landmark replay fixture, so later refactors are checked.
2. **Unify the engine** (P0-03/P1-02): one session-based `Pipeline` that supports exercise specifications; coach-style held poses become another exercise type in the same engine (if D-01 keeps them).
3. **Build the single product UI** (P1-05) with the Teach → Confirm → Practise → Summary flow, reusing the preserved UX patterns.
4. **Remove the Arm-lab surface**: delete `/arm` route, `web/index.html`, `web/app.js`, nav links, Arm-lab wording in README/story/presentation; move evidence rendering out of the product; move scheduler choice to config/CLI.
5. Rename references/env vars (`KINEEDGE_REF_DIR` description), keep reference file format readable (schema v1 → v2 migration or explicit incompatibility notice).
6. Update README, story (or retire it — D-06), and presentation notes.

## 8. Risks and regression tests
| Risk | Mitigation / regression test |
|---|---|
| Losing Teach & Repeat entirely by deleting `/arm` before migration | Step order above; acceptance: new UI can teach, practise and summarise an arm raise end-to-end |
| Benchmarks silently change meaning | `run.py` must keep using the same `Pipeline` path; re-run and compare rep counts/pose calls with `results.json` before/after (expect identical on the same config) |
| Existing saved references become unreadable | Test loading a v1 reference or show a clear "re-teach required" message |
| Abstention regresses | Tests: no-person → unassessable, low visibility → reason code, stale → STALE, no angle shown |
| Coach regressions (if kept) | New tests for `measure`, `differences`, `extract`, hold/step state machine before refactor |
| Broken links | Test that `/arm` returns 404 (or redirects) and no page links to it; grep for "Arm lab" returns nothing in `web/` and README |
