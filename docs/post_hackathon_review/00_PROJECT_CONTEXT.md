# 00 — Project Context

Review date: 2026-12-05 · Branch: `development/post-hackathon` (created from `main` at `a636ed8`) · Reviewer: coding agent (audit/planning session only)

> **Git note.** Since D-00 (approved 2026-12-06) `.gitignore` ignores `/docs/*` except `docs/post_hackathon_review/`, so this directory can be committed normally. The user does all staging and committing.

---

## 1. Original project vision

KineEdge Hybrid was built for the Health Track of the CaLLMe Champ hackathon ("AI in Small Spaces"). Goal: a **personalized, privacy-conscious, computationally efficient movement-analysis assistant** for people practising *already approved* exercises independently. It must not diagnose, prescribe, or replace a physiotherapist.

### Teach & Repeat workflow (intended)
1. User provides an approved reference recording.
2. System analyses it with computer vision **and** visual-language understanding.
3. Visual context is validated and confirmed.
4. A personalized movement reference is created.
5. User performs the same exercise (recording or camera).
6. System compares observed movement with the personal reference.
7. User receives descriptive feedback on observable differences.
8. When observations are unreliable, the system **abstains**.

### Original hybrid architecture
| Component | Intended responsibility |
|---|---|
| MediaPipe pose estimation | Landmarks → joint angles, trajectories, ROM, rep counts, timing, symmetry, differences from reference |
| Qwen VLM | Exercise understanding, relevant joints, seated/standing, framing/obstruction, **proposing a supported analysis configuration** — must genuinely influence the workflow, never produce numeric joint measurements or clinical thresholds |
| Decision / orchestration engine | Validate VLM output, choose measurements, schedule inference, handle uncertainty, decide when feedback is reliable, manage failure/recovery |

### Three dimensions of adaptation
1. **Semantic** — analysis adapts to the understood exercise/context.
2. **Personal** — compare against an individual reference, not a universal standard.
3. **Computational** — adjust inference frequency/model use to actual need.

Principle: *the right intelligence, at the right moment, with the minimum necessary computational resources.*

### Efficiency strategy
VLM mandatory but selective; pose handles frequent tracking; reduce pose inference during minimal movement; increase during activity; avoid assessment during unreliable tracking and run recovery checks. Evaluate fixed vs adaptive on identical inputs/hardware/models/tasks, **jointly with movement-analysis quality**.

## 2. Hackathon compromises (known or inferred)
- Demo limited to a **single front-view arm raise** (time-driven, not the intended final scope).
- 30–45 min implementation windows; Git history was later consolidated into a few commits on 2026-12-05 between 17:25:29 and 17:31:41, so the order in which features were built cannot be recovered from Git (see 01_REPOSITORY_AUDIT.md §7).
- Evaluation used public jumping-jack clips and machine-assisted rep labels, not rehabilitation data.
- Windows-only setup (PowerShell commands, LM Studio paths, Windows voices).

## 3. Current understanding (summary of the audit)
The repository contains **two different applications sharing one server**:

| | "Arm lab" (`/arm`, `web/index.html` titled "Movement studio — Teach. Repeat.") | "Full-body coach" (`/`, `web/coach.html`) |
|---|---|---|
| Relation to original vision | **Is** the original Teach & Repeat implementation | A later pivot: static pose matching + spoken coaching |
| Personal reference | Yes (angle trajectory, own thresholds) | Target pose snapshots (angles + picture) |
| Adaptive scheduler | Yes (motion-gated 15/4 Hz) | **No** (fixed ~12 Hz loop) |
| Abstention | Yes (visibility/staleness gating, reason codes) | Partial ("step back" cue when <60% joints) |
| VLM role | Framing classification on unreliable tracking, **display-only** | Rewrites rule-based cue into a sentence **every ~3.5 s** |
| Sessions/state | Per-session pipeline objects | One global singleton (`coach.S`) |
| Tests | 21 unit + 2 API | **None** |
| Benchmarks | All existing benchmarks | **None** |

The user wants "Arm Lab" removed as a user-facing feature. The audit found that Arm Lab's **backend is the core of the original vision** (scheduler, reference, rep detection, abstention, VLM worker). Removal must therefore be a *re-architecture* that keeps those components and drops the separate page — see 03_ARM_LAB_ANALYSIS.md.

## 4. Long-term objectives (from the user's brief)
- Transform the prototype into a technically sound, professionally engineered, well-evaluated, portfolio-worthy AI project.
- Keep the VLM a **genuine** component that influences processing.
- Demonstrate real (measured) computational adaptation alongside quality.
- Support more than one arm movement without excessive per-exercise engineering.
- A coherent, accessible, professional product UI (no glassmorphism, decorative gradients, card overload, gratuitous icons); presentation storyboard kept separate from the functional app.

## 5. Explicit user requirements (persistent)
1. Be critical; prior decisions are context, not ground truth.
2. **No implementation without explicit approval** of the roadmap/phase.
3. Arm Lab must not exist as a separate user-facing feature in the final product; **not merely renamed**; useful algorithms preserved; removal only after approval.
4. Do not fabricate results or present unexecuted experiments as evidence.
5. Distinguish confirmed vs suspected problems.
6. Not a medical device; no diagnosis/prescription.

### Git workflow rules (mandatory, persistent until the user changes them)
- `main` is the **preserved hackathon baseline**. Do not modify `main`; do not merge into `main`.
- All post-hackathon work happens on **`development/post-hackathon`**. Do not create other branches without discussing the reason first.
- Creating the branch does **not** authorize implementation; the approval gate still applies.
- **The user manages all commits.** The agent must NOT: commit, `git add`/stage, amend, push, merge, rebase, reset, discard, stash, delete branches, rewrite history, or run any destructive Git command.
- Allowed: `git status`, `git diff`, `git log`, `git show`, `git branch` (read-only inspection). The only allowed state-changing operation was creating/switching to the agreed branch without disturbing work.
- Before any branch operation: inspect branch, working tree, uncommitted/untracked work; preserve everything; report unexpected changes and wait.
- After each approved implementation phase, report: current branch; files created/modified/removed; explanation; tests run + results; known issues/remaining work; suggested commit message; suggested files to include. Then stop and let the user stage/commit. Never move to the next phase without explicit authorization.

### Session execution restrictions (this audit)
No source modification, no feature/file removal, no refactor, no dependency/model config changes, no retraining, no edits to experimental results, no package installs or large downloads without approval.

## 6. Known uncertainties
- Why "Arm lab" was relabelled and the coach placed at `/` cannot be established from Git (history is consolidated). The presentation's slide "New in the app — Two modes. One engine." indicates the coach was added after the Arm lab.
- Real MediaPipe angle jitter in the user's setup is unmeasured; reference-building robustness depends on it (02 F-B5).
- The exact Qwen checkpoint is only identified by LM Studio id `qwen3.5-4b` and the note "Q4_K_M (lmstudio-community/Qwen3.5-4B-GGUF, mmproj BF16)" in `benchmarks/results.json`; it was not verifiable in this session (no LM Studio on this machine).
- Tests could not be executed: the local Python (3.13, Anaconda) lacks mediapipe/opencv/fastapi, and installing packages requires approval. Only numpy-based logic probes were run (see 02 §Probes).
- The user's development machine is macOS; the project is documented and benchmarked for Windows only.
- Whether the user's intended product is (a) Teach & Repeat of *dynamic* movements, (b) held-pose matching, or (c) both, is a product decision (D-01).
