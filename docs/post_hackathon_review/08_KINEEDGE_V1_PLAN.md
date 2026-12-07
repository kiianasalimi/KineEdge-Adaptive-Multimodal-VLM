# 08 — KineEdge v1: simplified plan (approved 2026-12-06)

Status: **approved 2026-12-06** (D-21 A + B camera-first, D-22, D-23; extra requirements in HANDOFF). v1-A (backend) is implemented and synthetically tested; validation preparation is in `09_V1_VALIDATION_PROTOCOL.md`. v1-B (UI) has **not** started and waits for the early real-Qwen review. Where this plan and the code differ, §4.2 below and 09 are current.
It replaces Phases 3 and 4 of the D-17 order with one milestone, *KineEdge v1* (D-19). Phases 5–7 move to a
post-v1 backlog. Mandatory requirement D-20 (hybrid VLM + MediaPipe) applies to everything below.

## 1. Goal

One simple, fully working application at `/` in which **both Qwen (VLM) and MediaPipe run real inference and
both change what happens**:

| Model | Genuine job in v1 | What changes because of it |
|---|---|---|
| **Qwen3.5-4B** (existing, via LM Studio) | *Exercise understanding* at teach time: looks at keyframes of the demonstration and selects the exercise, side, camera view and posture from the developer-defined list (or "unsupported"), plus framing problems | Which exercise definition is used: the joints measured, the direction of a repetition, the detector settings, the side, and the setup guidance for practice. The saved reference is built from the recording **for the configuration Qwen proposed and the user confirmed** |
| **MediaPipe Pose Lite** (existing) | Landmarks for every scheduled frame during teach and practice | Measurement, repetition counting, comparison with the reference, abstention when joints are not visible, and the evidence that checks Qwen's proposal |

No new models. Qwen never outputs numbers: its schema has string and enum fields only (D-13, tested).

**Pose-only mode** (`KINEEDGE_VLM=off`, or Qwen unreachable) stays available for development and debugging.
The app labels it clearly ("Exercise understanding is unavailable — development mode"), asks for a manual
exercise choice, and marks references made that way as `configured_by: manual_degraded`. It is **not** the
product and never counts as v1 acceptance (D-20).

## 2. The v1 user workflow

```
Set up ─► Teach ─► Understand (Qwen + pose evidence) ─► Confirm ─► Practise ─► Summary
                                                                      ▲
                       "My movements" (saved references) ─────────────┘
```

1. **Set up** — camera or local video, one consent line, framing guidance ("stand so your whole body fits").
   Status line shows whether pose *and* exercise understanding are ready.
2. **Teach** — the user simply demonstrates the movement once (countdown, optional beep/voice). The user does
   **not** pick an exercise or side first. MediaPipe runs on every scheduled frame; the session keeps
   landmarks and up to 8 small keyframes in memory (D-14, already built). The person first says how many
   repetitions they will show (1–3). Teach ends automatically only after that many repetitions **and** 1.5 s of
   whole-body stillness (see §4.2), or on "Done", or at the 60 s limit.
3. **Understand** — one Qwen call with 3 keyframes (rest, most motion, return) composed into one strip. In
   parallel, the pose evidence for every candidate exercise and side is computed from the landmarks. A
   deterministic resolver combines the two (§4.3).
4. **Confirm** — one plain sentence: *"This looks like a **left arm raise**, filmed **from the front**."*
   Buttons: **Save as my reference** · **Change**. "Change" lists the supported movements in words. If Qwen and the
   pose evidence disagree, the screen offers the two options in words and says why it is unsure. If the movement is
   unsupported or badly framed, it says what to do instead ("Film from the side for this movement").
5. **Practise** — choose a saved movement; large repetition count, one current instruction, honest "I can't see
   your left elbow" state, adaptive pose scheduling on by default. If tracking is unreliable for 2 s, Qwen
   receives one keyframe and returns a framing cause for this exercise; the app shows the fix in words (existing
   behaviour, generalised to the exercise's own joints).
6. **Summary** — repetitions counted, and per repetition in plain language whether it reached your reference
   (higher/lower, faster/slower). A small trajectory line compared with the reference. No scores, no clinical words.

**Technical details** (models, device, scheduler state, pose calls, Qwen request image + raw JSON + latency,
pose evidence table, resolver decision, benchmark evidence) are in a separate drawer opened from the footer or
with `?technical=1`. Never shown by default.

## 3. What is preserved, integrated, simplified, removed

| Today | v1 | Disposition |
|---|---|---|
| Arm Lab teach/practice flow, consent, references list/delete, abstention, summary | Core of the single app | **Integrated** (same engine, new UI) |
| Arm Lab adaptive scheduler, `fixed` option | Adaptive is the default; the switch moves to Technical details | **Preserved**, simplified |
| Arm Lab angle meter (degrees, threshold marks), body-part chips | Plain progress toward *your* reference + "can't see X"; degrees in Technical details | **Simplified** |
| Arm Lab framing check on request or after 2 s unreliable tracking | Kept for practice recovery, prompt generalised per exercise | **Preserved** |
| Arm Lab "Watch the VLM work" panel, global VLM history | Per-session record in Technical details; global `/api/vlm/history` removed | **Moved**, isolation gap closed |
| Arm Lab evidence table (`/api/results`) | Technical details | **Moved** |
| Camera **and** local video for teach and practice | Same | **Preserved** |
| Coach countdown, beeps, spoken cues (Web Speech), full screen, skeleton overlay | Same, voice optional and off by default | **Integrated** |
| Coach "choose video and find the poses" | Teach from a local video (whole demonstration analysed) | **Integrated** in Teach |
| Coach static pose matching, closeness %, multi-pose routines, hold timer | — | **Removed** (D-01, D-12) |
| Coach Qwen sentence every 3.5 s | Qwen used once per teach (configuration) + recovery checks | **Removed** (D-04) |
| `local_data/coach_poses.json` (stored photos) | No images stored with references | **Removed** |
| `/arm` page and `/` coach page | One app at `/` | **Removed after §6 verification passes** |
| `/story` (+ nav link) | Moved to `presentation/story/` as static files, not served by the app | **Removed from product**, preserved separately (D-06) |
| Engine from Phase 2: specs, sessions, policy, golden traces, parity tools | Unchanged foundation | **Preserved** |

Exercises in v1 (D-23, proposed): **single arm raise (front)** and **squat (side)**, plus "unsupported". No other
exercises. The squat stays marked experimental in Technical details until it is checked on real recordings.

## 4. Implementation plan

### v1-A Exercise understanding backend (no UI)
1. `kineedge/understanding.py`:
   - keyframe selection from `TeachRecording` (rest, maximum landmark motion, return), strip image ≤ 768 px wide;
   - Qwen proposal call using the existing `exercise_proposal_schema()` (strict JSON schema, temperature 0,
     `guard_text` on the observation);
   - **pose evidence** per candidate `(exercise, side)`: signal range, visibility of required joints, completed
     repetition found or not, view estimate from shoulder-width-to-torso ratio;
   - **resolver** (deterministic, table-tested): `agreed` / `conflict` (two options to the user) / `unsupported` /
     `unclear_framing` / `vlm_unavailable`.
2. Teach without a preselected exercise (§4.2), done by running the generic detector for each candidate on the same
   landmarks. This is cheap: it is angle arithmetic, not extra pose inference.
3. API:
   - `POST /api/session/{id}/understand` returns the proposal, the evidence summary in words, and the resolver
     decision;
   - `POST /api/session/{id}/confirm {exercise_id, side}` builds the reference from the recording for that
     configuration and saves it. The reference stores `configuration` (`source`: `vlm_confirmed` /
     `user_changed` / `manual_degraded`, plus the model id and resolver decision).
4. Generalise the practice framing prompt to the exercise's joints. Remove the `FRAMING_SPECS` restriction once
   the prompt is per exercise. Make VLM results per session only.
5. Tests: resolver truth table, schema and guard, confirm builds the same reference as the direct path, degraded
   labelling, plus golden and parity checks unchanged.

### 4.2 Teach without choosing first
Candidate detectors (arm raise left, arm raise right, squat left, squat right) run on the shared landmarks. The
person announces 1–3 repetitions before starting. *(Revised during implementation, 2026-12-06, after the review
requirement that auto-end must never truncate the movement; the earlier rule "the first candidate to see
rest → rep → rest ends the teach" could end after the first of several repetitions.)* The teach ends automatically
only when some candidate has counted at least the announced number of repetitions **and** every visible candidate
signal has been steady for 1.5 s (spread ≤ 4°), so a person still moving any limb is never cut off. Otherwise
"Done" or the 60 s limit ends it. Nothing is decided at that point: the configuration is chosen only after
Understand and Confirm; Understand runs either way. The reference is the point-wise median of up to 3 repetitions
(identical to the single-repetition reference when one is shown). Real-clip check: criterion B6 in 09 §8.

### 4.3 Resolver rules (summary)
*Superseded in detail by D-26 and 09 §8.0 (2026-12-06, after the review): `agreed` also needs the camera view confirmed by Qwen or the pose estimate and contradicted by neither, and no framing problem reported by Qwen. A framing warning on a measurable movement gives a conflict, not an automatic agreement. The original summary follows.*
- Qwen's choice has pose support (range ≥ the spec's minimum, required joints visible, view consistent) → **agreed**.
- Qwen's choice lacks support but another candidate has it → **conflict**: both options are shown in words; the user
  decides.
- Qwen says unsupported, or no candidate has support → **unsupported**, with guidance.
- Qwen reports framing problems that the visibility evidence confirms → **unclear_framing**, with the fix.
- Qwen unreachable → **vlm_unavailable**: the product says exercise understanding is unavailable; manual choice only
  in development mode.

### v1-B Single interface at `/`
New `web/index.html`, `web/app.js` and `web/app.css` for the six steps in §2 plus My movements and the Technical
drawer, in the chosen design direction (§5). Old pages stay reachable at their current addresses until v1-D.

### v1-C Verification (§6)

### v1-D Removal, only after v1-C passes
Delete:
- `kineedge/coach.py`, `web/coach.*`, the `/arm` route and the old Arm Lab UI files;
- `tests/test_coach.py`, with a note in the change log that the code it characterised was removed;
- the global VLM history endpoints.

Move `web/story.*` to `presentation/story/` and remove `/story`. Update the README.

**Approval stops:**
1. **Stop 1** after v1-A + v1-B + L0/L1 checks on the MacBook. Old pages are still present.
2. **Stop 2** after L2/L3 on the teammate's PC and v1-D. This is the final v1 report.

## 5. UI/UX design directions (choose one)

All three share the same accessibility rules:
- WCAG 2.2 AA contrast;
- visible focus and full keyboard flow;
- `aria-live` for the repetition count and current instruction;
- 44 px targets;
- never colour alone;
- `prefers-reduced-motion` respected;
- system font stack (no web-font download, CSP unchanged);
- tabular numerals for counts;
- a camera-dominant practice screen;
- no glassmorphism, gradients, heavy borders, neon or decorative icons.

**A — Calm clinical** (recommended)
- **Look:** warm white background (#FAFAF8), near-black text (#1C1F23), one deep teal accent (#0E7C74), and 1 px
  hairline dividers instead of boxes. Single column, one primary action per screen. A rep count at 96 px in a
  semibold weight.
- **Feels like:** a modern health-record app or a physiotherapy companion.
- **Strengths:** most legible and calm; suits the "not a medical device, descriptive only" tone; easiest to keep
  accessible.
- **Risk:** can feel plain. Typography and spacing have to carry it.

**B — Camera-first studio**
- **Look:** light setup screens, but teach and practice switch to a full-bleed camera on a charcoal surface
  (#15171A) with a bottom instruction sheet. Large white numerals and a soft green (#3FB37F) only for "counted".
- **Feels like:** a premium home-fitness app.
- **Strengths:** best when standing 2–3 m away (big count, minimal chrome); full screen by default.
- **Risks:** two visual modes to maintain; dark camera overlay text needs care for contrast.

**C — Guided steps**
- **Look:** a left vertical stepper (Set up · Teach · Understand · Practise · Summary) with one short instruction
  per step, and the camera on the right. Off-white (#F7F8FA), navy accent (#1F3A5F) and muted step states.
- **Feels like:** a healthcare onboarding or booking flow.
- **Strengths:** the workflow is always visible and the "Understand" step (Qwen) is explicit.
- **Risks:** uses horizontal space (laptop-first); less suited to standing far from the screen.

## 6. Verifying the complete workflow with both real models

| Level | Where | What | Pass condition |
|---|---|---|---|
| L0 | MacBook | Unit, contract, golden, parity, resolver truth table, schema/no-number tests, degraded labelling | All green; golden traces and real-clip parity identical to Phase 2 |
| L1 | MacBook | HTTP end-to-end with real MediaPipe and a **scripted** Qwen stand-in, on recorded clips | Teach → understand → confirm → practise → summary completes; counts match labels |
| L2 | **Teammate's PC**: LM Studio + Qwen3.5-4B Q4_K_M, real MediaPipe | `benchmarks/v1_e2e.py` drives the real API over the teach-clip set (below), temperature 0. It records device, model id, quantisation, latency, raw proposals, evidence, resolver decisions, references and practice counts as JSON, saved under `benchmarks/baselines/<date>_pc_v1/` | Every run: schema-valid proposal, no numbers, configuration from the registry only, reference rebuilt, practice counts equal labels; an injected Qwen outage gives `vlm_unavailable`, not silent pose-only. Accuracy (rules-only vs Qwen-only vs hybrid) is **reported, not targeted** (D-05) |
| L3 | **Teammate's PC**, live camera | Scripted manual walkthrough of every step and failure state (no person, half body, wrong view, unsupported movement, Qwen stopped); keyboard-only pass; Chrome Lighthouse accessibility audit (built in, no install) | Checklist complete, with screenshots; no developer data visible by default |

**Teach-clip set (needs D-08 scope).** About 16 short consented recordings by team members:
- arm raise left/right;
- squat side view;
- each correctly framed and with one framing fault;
- 2–3 unsupported movements (the existing Commons jumping-jack clips can serve here).

Labels are written before the runs. With this n the results are a smoke test of the hybrid, not an accuracy claim.

**How the PC runs happen** (open question for the user): the user or teammate runs `uv run python
benchmarks/v1_e2e.py` and the L3 checklist on the PC and returns the JSON and screenshots, or a remote session is
set up. The VLM endpoint stays loopback-only. Running the app on the Mac against Qwen on the PC would need a
security decision (D-22, proposed; not recommended for v1).

## 7. Risks

- **Qwen3.5-4B may be weak at view and side estimation.** The resolver and the user confirmation contain this;
  L2 will measure it. If Qwen adds nothing over the rules on the set, that will be reported honestly and the role
  reconsidered with the user. It will not be hidden.
- **Two exercises make selection easy.** Qwen's distinctive value is "unsupported", view and framing, and naming the
  movement in words. A third exercise is possible later, not in v1 (D-23).
- **Teach without preselection** may end at the wrong moment for slow movements. "Done" and the 60 s limit are the
  fallback.
- **Live-camera behaviour is unverified on the Mac in Phase 2.** L3 covers it on the PC.
