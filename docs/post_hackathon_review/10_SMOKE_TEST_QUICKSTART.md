# 10 — Real-Qwen smoke test: quickstart for the teammate's PC

Three short clips, real Qwen and MediaPipe, about 30 minutes. Full details: `09_V1_VALIDATION_PROTOCOL.md` §2–§7.
The result is a review gate, not v1 acceptance: the report always says **PARTIAL**, which is expected.

## 1. Setup (PowerShell, in the project folder)

```powershell
uv sync
uv run python scripts/fetch_pose_model.py
uv run pytest -q                      # expected: 275 passed, 1 xfailed
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" server start
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" load qwen/qwen3.5-4b --gpu max -c 4096 --identifier qwen3.5-4b -y
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" ps
uv run python benchmarks/v1_validate.py check --qwen-notes "<quant>, RTX 5070 Ti Laptop, full GPU, ctx 4096, LM Studio <version>"
echo $LASTEXITCODE                    # 0 = Qwen sees images. 2 = stop and send the output
```

## 2. Record three clips

Landscape H.264 MP4 at 30 fps (iPhone: Formats › Most Compatible), with no mirroring. Keep the camera steady at hip-to-chest height, 2.5–3 m away, with the whole body in frame. One person only.
Each clip goes: still 2 s → the movement → still at least 3 s.

| File name (exact) | What | View |
|---|---|---|
| `S1_arm_left_1rep.mp4` | raise the **left** arm forward and up, then lower it, once | facing the camera |
| `S2_jumping_jacks_3rep.mp4` | 3 jumping jacks | facing the camera |
| `S3_squat_left_1rep.mp4` | 1 squat | side-on, **left** shoulder towards the camera |

Put them in `local_data\recordings\`. Never commit or upload them.

## 3. Label (someone who did not perform)

Copy `benchmarks\v1_labels_template.json` to `local_data\recordings\labels.json` and delete every entry except S1, S2 and S3.
Fill in only these fields:
- `performer` and `labeled_by`: anonymous codes `P1`, `P2`, …, different from each other;
- `last_rep_end_s`: the second at which the last repetition is back at the start;
- `reps`: only if the performer did a different number.

Do not change anything else.

```powershell
uv run python benchmarks/v1_validate.py labels --only S1_arm_left_1rep.mp4,S2_jumping_jacks_3rep.mp4,S3_squat_left_1rep.mp4
echo $LASTEXITCODE                    # must be 0 (every clip OK; "PARTIAL" is expected)
```

## 4. Run

```powershell
uv run python benchmarks/v1_validate.py understand --only S1_arm_left_1rep.mp4,S2_jumping_jacks_3rep.mp4,S3_squat_left_1rep.mp4 --repeats 3 --qwen-notes "<same as above>" 2>&1 | Tee-Object smoke.log
echo $LASTEXITCODE                    # 0 = all applicable criteria passed, 1 = something failed, 2 = aborted
```

## 5. Send back

- `local_data\validation\<time>_understand\summary.md`
- `local_data\validation\<time>_understand\results.json`. The user reads it first: it contains Qwen's short description of the person.
- `local_data\recordings\labels.json`
- `smoke.log`, the exit codes, the `lms ps` output, the LM Studio version, and the commit hash (or "copy of <date>")

**No videos.**

What we look at: whether S1 and S3 are `agreed` with the right configuration, and whether S2 (jumping jacks) is never `agreed`, in any of the 3 requests. We also look at Qwen's answers next to the pose evidence, and the latency.
