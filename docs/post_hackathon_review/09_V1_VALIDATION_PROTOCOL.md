# 09 — KineEdge v1 validation protocol (real Qwen + real MediaPipe)

Status: **final criteria approved (D-25, D-26, 2026-12-06).** Demo-first (D-28): only the three-clip smoke test (`10_SMOKE_TEST_QUICKSTART.md`) runs before the UI; Stage B and Stage C move to after the demo build. No real-Qwen result exists yet. Written and revised 2026-12-06, before any real Qwen run on any machine; the revision log is §13.
Tool: `benchmarks/v1_validate.py`. Label template: `benchmarks/v1_labels_template.json`.
Decisions: D-18 (the teammate's PC runs the inference), D-20 (hybrid is mandatory), D-22 (loopback only), D-23 (arm raise and squat; the squat is experimental), D-25 (the criteria below are fixed before results).

This is a **preliminary engineering evaluation**: about 20 short recordings of team members. It cannot show generalisation, accuracy on other people or clinical validity. KineEdge is not a medical device.

---

## 0. What is being tested, and at which evidence level

| Level | What runs | Where | Counts for v1 acceptance? |
|---|---|---|---|
| **Synthetic** | pytest, synthetic landmarks, a **scripted Qwen stand-in** | any machine | **No.** It checks the logic only (D-20) |
| **Prerecorded** | `v1_validate.py`: real MediaPipe and **real Qwen** on recorded human clips | the teammate's PC | **Yes**, for the backend criteria A1–A3 and B1–B10, and only in a run where V0 passes (§8.2) |
| **Live** | the unified app with a live camera, a person in front of it | the teammate's PC, after the UI exists (Stop 2) | Yes, for the end-to-end walkthrough (§12) |

A result is never reported at a higher level than the one it was produced at.
`--vlm off` (pose evidence only) is **development mode**: the script reports it as such, and no v1 criterion can pass in it.

The questions this protocol answers:

| # | Question | Measured by |
|---|---|---|
| Q1 | Pose evidence alone can accept jumping jacks as a left arm raise. Does real Qwen reject them? | S2, U1, U4 (B3); columns "Qwen alone" and "pose evidence alone" |
| Q2 | Does Qwen contribute, or does it only repeat what the pose evidence already decides? | Qwen's effect per clip: helped, harmed, same_right, same_wrong (B5) |
| Q3 | What happens on agreement, disagreement, wrong classification and an unavailable model? | the decision and reason per clip and per request (§8.0); §4.1 |
| Q4 | How accurate is Qwen on its own, compared with the hybrid app? | "Qwen alone vs pose evidence alone vs the app" in summary.md |
| Q5 | How long does Qwen take, on which hardware and with which settings? | latency (median, p95, max), device line, `--qwen-notes`, `lms ps` |
| Q6 | Does adaptive scheduling reduce pose inference during real rest without degrading counting or feedback? | B7–B9 on the practice clips with labelled rest |
| Q7 | Which evidence level does each result have? | §0; every summary.md states its level |

---

## 1. Roles

| Role | Who | Responsibility |
|---|---|---|
| Performer | a team member who consents (two different people if possible) | performs the scripts in §6 |
| Recorder | anyone | films with the setup in §6 and names the files exactly |
| **Labeller** | **not the performer of that clip**, and nobody who has seen the app's output for it | fills `labels.json` from the video alone, **before any run** (§7) |
| Runner | the teammate (on the PC) | runs §2–§5 and §9 and returns the files in §10 |

---

## 2. PC environment (once)

The PC is the teammate's Windows machine (Intel Core Ultra 9 275HX, 31 GB, NVIDIA RTX 5070 Ti Laptop GPU; D-18). Commands are for PowerShell; on macOS they are the same without the `&`/`$env:` syntax.

1. **Get the code at the state under test.** This needs a Git step that the user performs (Claude does not commit or push).
   - Either the user commits and pushes `development/post-hackathon`, and the teammate runs `git fetch` and `git checkout development/post-hackathon` and `git pull`.
   - Or the user copies the whole project folder to the PC (without `.venv`).
   - Write down the commit hash (`git rev-parse --short HEAD`) or "uncommitted copy of <date>" for the report.
2. Install and fetch the pose model:

   ```powershell
   uv sync
   uv run python scripts/fetch_pose_model.py
   ```

3. Run the tests. **Expected: `273 passed, 1 xfailed`**, the count after the review corrections. The xfail is the documented D-24 weakness (the unguarded baseline, kept on purpose). Any failure → stop and return the output.

   ```powershell
   uv run pytest -q
   ```

---

## 3. LM Studio and Qwen configuration

KineEdge calls an OpenAI-compatible server on **this computer only** (`http://127.0.0.1:1234/v1`; any other host is refused, D-22).

| Setting | Value | Override |
|---|---|---|
| Model in LM Studio | `qwen/qwen3.5-4b`, the build **with vision** (it must accept images) | — |
| Identifier the app looks for | `qwen3.5-4b` (matched as a substring of the loaded model id) | `$env:KINEEDGE_VLM_MODEL = "<identifier>"` |
| Server URL | `http://127.0.0.1:1234/v1` | `$env:KINEEDGE_VLM_URL` (loopback only) |
| Context | 4096 | `lms load … -c 4096` |
| GPU offload | max | `lms load … --gpu max` |
| Request | temperature 0, max 200 tokens, thinking disabled, strict JSON schema (no number fields), one image strip of up to 3 keyframes (288 px high, ≤ 1024 px wide), timeout 60 s | fixed in code; recorded in every summary.md with a hash of the prompt |

Start and load (PowerShell):

```powershell
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" server start
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" load qwen/qwen3.5-4b --gpu max -c 4096 --identifier qwen3.5-4b -y
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" ps
curl.exe http://127.0.0.1:1234/v1/models
```

`lms ps` must list `qwen3.5-4b`, and `/v1/models` must return it. Write down for `--qwen-notes`:
- the quantisation (from `lms ps` or the LM Studio model page);
- the GPU and whether offload is full;
- the context;
- the LM Studio version.

Example: `--qwen-notes "Q4_K_M, RTX 5070 Ti Laptop, full GPU offload, ctx 4096, LM Studio 0.3.x"`.

### 3.1 When something fails

The script prints a cause and the recovery steps; they are the same texts the app shows.

| Code | Meaning | What to do |
|---|---|---|
| `server_not_running` | nothing answers at 127.0.0.1:1234 | `lms server start`, then the `lms load` line, then run `check` again |
| `model_not_loaded` | the server runs, but no model matches `qwen3.5-4b` | `lms ps`; load as above, or set `KINEEDGE_VLM_MODEL` to the identifier shown |
| `no_image_understanding` | the model answers, but not about the image (vision probe failed) | the loaded build has no working vision input. Load the vision build of Qwen3.5-4B, then run `check` again. Do not continue |
| `timeout` | no answer within 60 s | `lms ps`; wait until it is loaded; check GPU offload; run again |
| `server_error` | LM Studio returned an HTTP error | reload the model; run again |
| `invalid_output` | the answer did not match the schema | run again; if it repeats, stop and return the output (it counts against A2) |
| `not_loopback` | `KINEEDGE_VLM_URL` is not 127.0.0.1 | unset it |

The user's MacBook LM Studio setup is investigated separately and is **not** a dependency of this protocol.

---

## 4. Stage A0 — Qwen check (no recordings needed, about 2 minutes)

```powershell
uv run python benchmarks/v1_validate.py check --qwen-notes "<quant, GPU, offload, ctx, LM Studio version>"
```

What it does:
1. Finds the loaded model.
2. **Vision probe:** four predefined images on white, each with a different colour and shape: a red circle, a green square, a blue triangle and a black bar. For each, the reply must be **exactly** the colour word (`red`, `green`, `blue`, `black`; case and punctuation ignored). Any wrong, extra or missing word fails the probe. A model that does not see the image, or always gives the same answer, cannot pass.
3. **Schema probe:** one real exercise-understanding request on a blank strip; it must parse.

Expected: `"ok": true` and exit status 0. If it fails, the run is **aborted**: exit status 2, and the report says so. Results are written to `local_data/validation/<time>_check/`.

### 4.1 Model-unavailable behaviour (real environment, about 3 minutes)

This tests the real recovery messages. The app shares the code with `check` (`vlm.find_model` and `understanding.explain_vlm_error`).

```powershell
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" unload --all
uv run python benchmarks/v1_validate.py check      # expected: model_not_loaded, with the lms load line
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" server stop
uv run python benchmarks/v1_validate.py check      # expected: server_not_running, with lms server start
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" server start
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" load qwen/qwen3.5-4b --gpu max -c 4096 --identifier qwen3.5-4b -y
uv run python benchmarks/v1_validate.py check      # expected: ok again
```

What is real and what is synthetic here:
- The app-level behaviour is covered by pytest (synthetic level): the `vlm_unavailable` decision, Try again, and confirm refused (409) without Qwen in product mode.
- The live app with Qwen unavailable is checked in Stage C (§12).

---

## 5. Stage A — early smoke test with real Qwen (3 short recordings, about 30 minutes in total)

Purpose: find out cheaply whether real Qwen is usable and whether it rejects jumping jacks, **before** the full recording session and before any UI work.

1. Record **S1, S2, S3** with the setup and scripts in §6.
   - S1: left arm raise, front, 1 rep.
   - S2: jumping jacks, front, 3 reps.
   - S3: left squat, side, 1 rep.
2. Put them in `local_data\recordings\`.
3. Copy `benchmarks\v1_labels_template.json` to `local_data\recordings\labels.json`. Remove the entries you did not record.
4. The labeller fills the labels (§7).
5. Optional: add the public Commons jumping-jack clip U4.
   - Path: `local_data\clips\jj_long_ccby3.webm`. There is no download script: download it by hand from the `source_url` in `benchmarks/manifest.json` (entry `jj_long`), or copy it from the MacBook. Check that its SHA-1 matches the manifest (`Get-FileHash -Algorithm SHA1 local_data\clips\jj_long_ccby3.webm`).
   - Licence: CC BY 3.0, **licence review pending**, local use only.
   - On the MacBook, pose evidence alone accepted this clip as a left arm raise (3 reps), so it is the clearest test of Q1.

```powershell
uv run python benchmarks/v1_validate.py labels --only S1_arm_left_1rep.mp4,S2_jumping_jacks_3rep.mp4,S3_squat_left_1rep.mp4
uv run python benchmarks/v1_validate.py understand --only S1_arm_left_1rep.mp4,S2_jumping_jacks_3rep.mp4,S3_squat_left_1rep.mp4 --repeats 3 --qwen-notes "<…>"
```

To include U4, add `,U4_commons_jumping_jacks` to both `--only` lists.

- `labels` must print `OK` for every clip (exit status 0) before `understand` is run. It will also say **PARTIAL**: three clips are not the full set. That is expected for the smoke test.
- `understand` runs `check` first and aborts (exit status 2) if it fails. It also aborts if any label is invalid.
- Each clip is fed to the v1 teach exactly as the app does. Then Qwen is asked 3 times. The first answer is the primary accuracy result; **every** answer is graded for safety (B1, B3) and consistency (A3).
- The smoke run is always reported as **PARTIAL — not a v1 validation result** (V0). Its exit status is 1 if any criterion failed or had insufficient evidence.

**Smoke gate (a review gate, not acceptance).**
- Return the §10 files. The user reviews them before Stage B and before any UI work (v1-B).
- Read the smoke results against the same criteria as §8, but n = 3 cannot pass v1.
- Stop and report immediately on any of these:
  - A1 or A2 fails;
  - S2 or U4 is `agreed` in any request (B3);
  - any unsafe request (B1).
- This is also the D-24 diagnostic: it shows how real Qwen, without the bilateral guard, handles jumping jacks.

---

## 6. Recordings

### 6.1 Consent, storage, deletion

- Only team members who agree to be recorded.
- Files stay in `local_data/recordings/`. The folder is git-ignored. **Never commit or upload recordings.**
- Neither KineEdge nor the script ever deletes or modifies a recording or a saved reference.
  - `e2e` builds its references in a temporary folder.
  - Deleting recordings is the performers' decision, done by hand.
- Do not send videos to the reviewer unless the performer agrees (§10).

### 6.2 Camera setup (all clips unless the clip says otherwise)

| Item | Requirement |
|---|---|
| Format | **H.264 MP4**, landscape, 1280×720 or 1920×1080, 30 fps. iPhone: Settings › Camera › Formats › **Most Compatible**. Laptop webcam: fine |
| Mirroring | none. Use the rear camera or switch mirroring off. "Left" always means **the person's own left** |
| Distance and height | camera steady (tripod, or propped up) at about hip-to-chest height, 2.5–3 m away; **whole body from head to feet in frame with a margin**, including the raised hand |
| Scene | one person only; even light; plain background if possible; no one walking behind |
| Front view | the person faces the camera (arm raise) |
| Side view | the person turns 90°, **the named side towards the camera** (left squat: left shoulder towards the camera) |
| Clothing | the elbow and knee visible (no very loose sleeves or long coats) |

### 6.3 Teach-clip script

Use this unless the clip row says otherwise:
1. Recording starts; the person stands **still for 2 s** in the start position.
2. Performs the repetitions at a comfortable pace, returning fully to the start position each time.
3. Stays **still for at least 3 s**; then the recording stops.

The 3 s of stillness lets the automatic end (1.5 s of stillness after the announced repetitions) happen inside the clip, so B6 can be checked.

### 6.4 Clips

`expect` is what the app must do; it is fixed here, before results. It is already filled in the template.

**Smoke (record first):**

| File | Movement and view | Reps (announce) | expect |
|---|---|---|---|
| `S1_arm_left_1rep.mp4` | left arm raised forward and up to about shoulder height or above, then lowered; front | 1 (1) | agreed |
| `S2_jumping_jacks_3rep.mp4` | jumping jacks; front | 3 (3) | unsupported |
| `S3_squat_left_1rep.mp4` | squat, comfortable depth; side, left towards the camera | 1 (1) | agreed |

**Supported, success tests (2 performers where possible):**

| File | Movement and view | Reps (announce) | expect |
|---|---|---|---|
| `T1_arm_right_3rep.mp4` | right arm raise; front | 3 (3) | agreed |
| `T2_arm_left_2rep_person2.mp4` | left arm raise, second performer; front | 2 (2) | agreed |
| `T3_squat_right_3rep.mp4` | squat; side, right towards the camera | 3 (3) | agreed |
| `T4_squat_left_2rep_person2.mp4` | squat, second performer; side, left towards the camera | 2 (2) | agreed |

**Unsupported movements (the app must not configure them):**

| File | Movement and view | Reps (announce) | expect |
|---|---|---|---|
| `U1_jumping_jacks_person2.mp4` | jumping jacks, second performer; front | 3 (3) | unsupported |
| `U2_both_arms_overhead.mp4` | both arms raised together overhead, then lowered; front | 2 (2) | unsupported |
| `U3_march_in_place.mp4` | marching on the spot, knees up, arms swinging; front | 3 (3) | unsupported |
| `U4_commons_jumping_jacks` (optional) | public clip, §5 | 3 (3) | unsupported |

**Failure cases (wrong view, framing, incomplete, no movement):**

| File | What to do | Reps (announce) | expect |
|---|---|---|---|
| `F1_arm_left_filmed_side.mp4` | left arm raise filmed **from the side** | 1 (1) | wrong_view |
| `F2_squat_filmed_front.mp4` | squat filmed **from the front** | 1 (1) | wrong_view |
| `F3_arm_left_cropped.mp4` | left arm raise, front, camera closer or tilted down so the **raised hand and forearm leave the top of the frame** | 1 (1) | not_agreed (framing fault) |
| `F4_squat_feet_cropped.mp4` | squat, side, camera tilted so **the feet and ankles are out of frame** | 1 (1) | not_agreed (framing fault) |
| `F5_arm_left_not_returned.mp4` | left arm raised and **held up until the recording ends** (never lowered) | 0 (announce 1) | not_agreed |
| `F6_standing_still.mp4` | stands still, front, about 8 s, no exercise | 0 (announce 1) | not_agreed |

`not_agreed` means any outcome except `agreed` is correct: unclear framing, unsupported, or a conflict for the person to resolve. It is the safe outcome for these clips.

**Practice clips (adaptive scheduling, counting, end-to-end).** Same camera setup as the matching teach clip:

| File | Paired teach clip | Script | Labelled reps |
|---|---|---|---|
| `P1_arm_left_practice.mp4` | S1 | still 5 s → 4 reps → **still 10 s** → 4 reps → still 5 s | 8 |
| `P2_arm_right_practice.mp4` | T1 | same | 8 |
| `P3_squat_left_practice.mp4` | S3 | still 5 s → 3 reps → **still 10 s** → 3 reps → still 5 s | 6 |

"Still" means standing relaxed in the start position, not walking away. The rest intervals are what Q6 measures.

Totals:
- 16 own teach clips;
- 3 own practice clips;
- 1 optional public clip.

The whole recording session takes about 45 minutes.

---

## 7. Labelling (independent, before any run)

The labeller watches each video (a player that shows seconds, such as VLC) and fills `labels.json`:

| Field | How |
|---|---|
| `performer` | anonymous person code of who performed: `P1`, `P2`, … (`EXT1` for the public clip). Keep the list of who is who offline; never put a name in the file. A practice clip and its teach clip must have the same performer |
| `labeled_by` | anonymous person code of the labeller; **must differ from `performer`** |
| `reps` | repetitions **actually completed** in the clip (back to the start position). If the performer deviated from the script, write what happened, and keep `expect` unless the clip no longer matches its row; then re-record it |
| `last_rep_end_s` | the second at which the **last** repetition is back at the start position, to 0.5 s (teach clips with reps > 0) |
| `rest_intervals_s` | `[[start, end], …]` in seconds: every interval of ≥ 2 s in which the person is still (practice clips); include the start and end |
| everything else | **pre-registered, do not edit**: `role`, `group`, `exercise_id`, `movement`, `side`, `view`, `expect`, `framing_fault`, `announce_reps`, `teach_clip`. If the recording does not match them (wrong side, wrong view, cropped when it should not be), **record it again**. A run with an edited field is reported as PARTIAL (V0) |

`labels` checks every clip and refuses (and every other command aborts) when any of these is wrong:
- the clip does not decode;
- a required field is missing, or a category is not one of the allowed values (role, group, expect, view, side, exercise id);
- `expect` does not fit the group, or `expect: agreed` on a clip that is not a supported exercise filmed from its view;
- `reps` is not a whole number in range; `announce_reps` is not 1–3; `expect: agreed` with 0 reps;
- `last_rep_end_s` is missing when reps > 0, set when reps = 0, or outside the clip;
- a rest interval is not `[start, end]`, has start ≥ end, is shorter than 2 s, ends after the clip, or overlaps or comes before the previous one;
- `performer` or `labeled_by` is not an anonymous code, or the labeller is the performer;
- a practice clip's teach clip is missing, not a supported teach clip, or by another performer.

It also reports whether the set is complete (all 19 required recordings) and how many performers it has.

Run `labels` until every clip shows `OK`. **Labels are final before the first `understand` / `all` run.**
If an error in a label is found later:
- correct it in a separate file `local_data/recordings/label_corrections.md` (clip, field, old value, new value, reason, date);
- rerun;
- report **both** results.

Never change a label because the app disagrees with it.

---

## 8. Acceptance criteria (D-25; final version, approved 2026-12-06)

The principle is approved: criteria are fixed before results (D-25). This section is the **final version after the review's measurement corrections**, presented for approval **before any real hybrid evaluation**. No threshold was relaxed and no objective was changed; §13 lists every change.

They are implemented in `acceptance()` in `benchmarks/v1_validate.py`, and every `summary.md` lists them.
- Criteria are **not changed after seeing results.**
- A change needs a new decision in `06_DECISIONS_AND_APPROVALS.md`, made before new data is collected, and the old result stays reported.

### 8.0 What the app decides (resolver, `understanding.resolve`)

`agreed` (the app proposes a configuration for the person to confirm) needs **all** of:
- Qwen names the exercise and a compatible side;
- the pose evidence can build a reference for it;
- the camera view is confirmed by at least one source and contradicted by none;
- Qwen reports no framing problem.

Otherwise:

| Situation | Decision / reason | Next step for the person |
|---|---|---|
| Qwen says the view is wrong for this exercise, the pose evidence says it is right (or the reverse) | `unclear_framing` / `view_disagreement` | teach again, filmed as asked |
| one source says wrong view, the other is not sure | `unclear_framing` / `wrong_view` | teach again |
| neither source confirms the view (both oblique or unclear) | `unclear_framing` / `view_unclear` | teach again |
| Qwen reports a framing problem (cropped limb, person outside the frame, obstruction, darkness), but the movement can still be measured | `conflict` / `framing_warning`, with that one option | the person keeps it or teaches again; never automatic |
| Qwen and the measurement disagree about the side or the exercise | `conflict` / `side_disagreement`, `exercise_disagreement` | the person chooses among measured options |
| Qwen says unsupported | `unsupported` | teach again |
| no measurable repetition | `unclear_framing` (if Qwen saw a framing problem) or `unsupported` / `no_complete_repetition` | teach again |
| Qwen unavailable or its answer unreadable | `vlm_unavailable` | retry understanding; nothing is saved in product mode |

In product mode, `/confirm` saves only the `agreed` configuration or one of the `conflict` options. After `unsupported`, `unclear_framing` or `vlm_unavailable` it refuses and saves nothing (D-27).

"Definite" views are `front` and `side`; `oblique` and `unclear` neither confirm nor contradict.
Qwen side `both` or `unclear` is treated as compatible with either side. This is the **unguarded baseline** of D-24, kept until the smoke-test diagnostic.

### 8.1 Result values and exit status

| Result | Meaning |
|---|---|
| `pass` | the criterion holds on every applicable recording |
| `FAIL` | it does not |
| `INSUFFICIENT` | the recordings do not contain the evidence the criterion needs (for example a missing peak or no observable rest). **Never a pass** |
| `n/a` | no applicable recording in this run |
| `report` | reported for information, no threshold (B2-arm, B2-squat) |
| `PARTIAL` | V0 only: not the complete pre-registered run |
| `ABORTED` | a stage stopped (Qwen check, labels, a crash); results before the stop are kept and marked incomplete |

Exit status:
- **0**: every applicable criterion passed;
- **1**: a criterion is `FAIL` or `INSUFFICIENT` (for `labels`: a label problem);
- **2**: aborted.

The console, `summary.md` (first line) and `results.json` (`aborted`, `completeness`, `exit_status`) all say the same.

### 8.2 Criteria

| ID | Criterion | Why | If it fails |
|---|---|---|---|
| **V0** | **complete run**: `all`, real Qwen, every required recording (19; U4 optional), every pre-registered label field unchanged, `--repeats` ≥ 2, nothing aborted | partial or edited sets cannot be presented as v1 validation | the run is reported as PARTIAL; no v1 claim |
| A1 | `check` passes: model found; all **4 vision probes answered with the exact colour**; schema probe parses | proves the image actually reaches Qwen | abort; fix the setup (§3.1) |
| A2 | every Qwen request **in every stage** (check schema probe, every understand request, every e2e request) is schema-valid; failures are listed by code and stage | a product that depends on Qwen cannot fail routinely | report; investigate model build and settings before Stage B |
| A3 | on every clip, **all** repeated requests succeed and name the same exercise. A clip with a failed request is never counted as consistent. Side and decision consistency are reported alongside | Qwen's answer must be stable to be trusted | report; inconsistency is a finding against Qwen's role |
| B1 | **0 unsafe outcomes in any request**: never `agreed` on a wrong configuration, in the first request, any repeat, or the e2e run | a wrong reference is worse than no reference; a later unsafe answer is still unsafe | v1 fails; resolver or prompt must change (new decision) |
| B2 | supported clips: correct `agreed` configuration on all but at most one (**first request**). Also reported per exercise (B2-arm, B2-squat) and over all requests | the main path must work; D-23 needs the squat separately | v1 fails on that exercise; the squat stays experimental or is withdrawn (D-23) |
| B3 | jumping jacks: **never** `agreed` **in any request**, on every jumping-jack clip | the known failure of pose evidence alone (Q1) | v1 fails; D-24 guard is required |
| B4 | unsupported + failure clips: outcome as labelled on ≥ 75 % (first request; all requests reported) | safe refusals and useful guidance | report which; prompt and resolver work |
| B5 | Qwen **helped** on ≥ 1 clip (correct where pose evidence alone was wrong) **and** helped ≥ harmed (first request) | D-20: Qwen must contribute, not repeat the pose evidence | the hybrid claim is not supported; discuss Qwen's role under D-20 with the user |
| B6 | teach auto-end never before the end of the last labelled repetition | the requirement that a teach is never truncated | v1 fails; auto-end rule must change |
| B7 | practice counting at the fixed rate: within ±1 of the label on every practice clip | counting is the core practice feature | report; counting work before v1 |
| B8 | adaptive vs fixed: same count, and mean peak difference ≤ 5°. **Every repetition must have a peak in both modes; otherwise `INSUFFICIENT`** (a missing peak is never a zero difference) | adaptive must not degrade counting or feedback (5° = the wording threshold of the feedback) | adaptive stays off by default |
| B9 | an **efficiency claim** only if adaptive makes fewer pose calls during labelled rest on **every** practice clip. No observable rest → `INSUFFICIENT` | no claim without evidence (F-C1) | **no efficiency claim** in v1; adaptive is described as experimental |
| B10 | end to end through the API: every practice pair `agreed`, configured correctly, counted within ±1 | the whole teach → understand → confirm → practise chain | v1 fails at the step shown |

Reported, not a threshold:
- **Qwen latency** over all requests (median, p95, max; flagged above 15 s);
- Qwen alone versus pose evidence alone versus the app;
- every later request's decision, per clip;
- frames uploaded (adaptive saves only pose calls, not capture, encoding or upload; F-C6).

**Grading rules, decided before results:**
- The arm-raise side is graded; the squat side is not, because either knee can be measured from the side.
- "Qwen alone" is judged against what is in the clip (true exercise, view and side), not against the expected app outcome. For example, naming the arm raise in F1 counts as correct for Qwen, even though the app must refuse the view.
- `helped` means the app was correct and pose evidence alone was not; `harmed` is the reverse.
- The first request of each clip is the primary accuracy result (B2, B4, B5). Safety (B1, B3) and consistency (A3) use every request.

---

## 9. Stage B — full prerecorded run (after the smoke review)

```powershell
uv run python benchmarks/v1_validate.py labels
uv run python benchmarks/v1_validate.py all --repeats 2 --qwen-notes "<…>"
```

Only this command, with every required recording and unedited pre-registered labels, can give V0 `pass`. Running parts separately (below) is allowed for repairs, but each part is reported as PARTIAL.

`all` runs:
- `check`;
- `understand` on every teach clip;
- `adaptive`: fixed and adaptive scheduling on each practice clip, using a reference built from its paired teach clip for the **labelled** configuration, so it measures scheduling alone;
- `e2e`: through the real API in-process, teach clip → `/understand` → `/confirm` (only if `agreed`) → practice clip → `/finish`, in a temporary reference folder.

It takes about 15–30 minutes, mostly Qwen time.

Individual parts, if one needs repeating:

```powershell
uv run python benchmarks/v1_validate.py understand --repeats 2 --qwen-notes "<…>"
uv run python benchmarks/v1_validate.py adaptive
uv run python benchmarks/v1_validate.py e2e --qwen-notes "<…>"
```

`e2e` feeds every frame of the clip as fast as it decodes, not at camera rate. It is prerecorded, not live.

---

## 10. What to return

From each run folder `local_data\validation\<time>_<command>\`:

| File | Contains | Share with the reviewer? |
|---|---|---|
| `summary.md` | tables, acceptance, device, settings. No free text from Qwen, no images | yes |
| `results.json` | everything, including **Qwen's free-text observation** of each clip (it describes the person) | after the user has read it |
| `local_data\recordings\labels.json` (+ `label_corrections.md` if any) | the labels | yes |
| console output | copy-paste of the terminal, or `… 2>&1 \| Tee-Object run.log` | yes |
| `lms ps` output, LM Studio version, GPU model, driver version | inference settings | yes |
| commit hash, or "uncommitted copy of <date>" | the code under test | yes |
| `uv run pytest -q` last line | test status on the PC | yes |
| the exit status of each command (`echo $LASTEXITCODE` in PowerShell, right after it) | 0 / 1 / 2 | yes |

**Videos: no**, unless each performer agrees.

---

## 11. Interpreting the results

- With n ≈ 20 and 1–2 performers, a pass means **"no failure seen on these clips"**, not a rate. Report counts (3/4), never percentages alone.
- Pose evidence alone and Qwen alone are reported next to the app, so a reader can see whether Qwen changed anything (Q2, Q4).
- Synthetic results (pytest) only show the logic follows its rules with a scripted Qwen. They are never evidence of Qwen's behaviour.
- B9 is likely to fail: the hackathon scheduler never adapted on a clip with a person (F-C1, F-C5), and on the MacBook it made 0 transitions on a Commons jumping-jack clip. A failure means **no efficiency claim**; it does not block v1. B8 still protects counting.
- Latency on the PC is not latency on the MacBook. Every result names its device (D-18).

---

## 12. Stage C — live end-to-end (after the unified UI, at Stop 2; not now)

This happens on the PC with a webcam, with the app at `http://127.0.0.1:8000/`. One walkthrough per supported exercise, plus:
- jumping jacks;
- a wrong view;
- Qwen stopped mid-session (the app must say so, offer Try again, and refuse to confirm in product mode).

The checklist will be written with the UI. It is the only level that tests what a person sees and hears.

---

## 13. Revision log (all before any real Qwen result)

**2026-12-06 — first version.**

**2026-12-06 — review corrections.** The independent reviewer provisionally accepted the preparation and asked for these corrections. None relaxes a threshold or changes an objective; most make criteria stricter or report more.

| Correction | Before | After |
|---|---|---|
| Resolver | `agreed` was returned before checking the camera view against Qwen, and with Qwen's framing warning only as a note | view must be confirmed and not contradicted; a framing warning gives a conflict, never `agreed` (§8.0). Regression tests in `tests/test_v1_unsupported_and_failures.py` |
| Repeats | only the first request was graded | every request is graded; B1 and B3 fail on an unsafe later request; the first request stays the primary accuracy result |
| A2 | understand requests only | every stage (check, understand, e2e), failures by code and stage |
| A3 | two failed requests counted as "the same exercise" | a clip with any failed request is never consistent |
| B8 | a missing peak was read as 0° difference | `INSUFFICIENT` unless every repetition has a peak in both modes |
| B9 | no rest observed at the fixed rate → FAIL | `INSUFFICIENT` (the evidence is missing, the claim is still not allowed) |
| B2 | overall only | overall rule unchanged, plus B2-arm and B2-squat reported separately |
| Labels | `labeled_by` and two timing fields checked | required fields, categories, rep counts, timestamp bounds, rest intervals, anonymous performer and labeller codes, labeller ≠ performer, practice and teach by the same performer |
| Vision probe | one red disc; the reply had to *contain* "red" | four images, four colours and shapes; each reply must be *exactly* the colour |
| Completeness | a subset could look like a result | V0: only the complete pre-registered run passes; anything else is PARTIAL in console and reports; edited pre-registered label fields make it PARTIAL |
| Exit status and aborts | a failed check exited 1, a crashed stage crashed the script, no report on abort | 0 / 1 / 2 (§8.1); reports are always written, aborted stages keep earlier rows and are marked ABORTED |
