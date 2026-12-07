# Benchmark baselines

Each folder is one complete, unedited run of the benchmark tools, kept so that results from different code
versions and machines are never mixed or overwritten. `benchmarks/results.json` and `RESULTS.md` (served at
`/api/results` and shown on `/story`) are left as published at the hackathon until decision D-06.

| Folder | Code | Machine | What it is |
|---|---|---|---|
| `2026-12-05_hackathon_intel/` | `main` @ `a636ed8` (hackathon) | Intel Core Ultra 9 275HX, 31.4 GB, Windows; NVIDIA GPU for the VLM | **Historical**: byte-identical copy of the published `benchmarks/results.json` and `RESULTS.md` |
| `2026-12-06_m3_phase1/` | Phase 1 (`cb4e98e`), run from a `git archive` export | Apple M3, 8 GB, macOS 14.4 | Real-video baseline re-run before any Phase 2 engine change |
| `2026-12-06_m3_phase2/` | Phase 2 working tree (uncommitted at run time) | Apple M3, 8 GB, macOS 14.4 | Same protocol after the Phase 2 refactor; `memory.json` from `benchmarks/memory.py` |

How the runs were made:

```
python benchmarks/run.py --out-dir benchmarks/baselines/<folder>      # pose calls, reps, CPU, latency, RSS
python benchmarks/parity.py --src <tree> --out local_data/parity/<name>.json
python benchmarks/parity.py --compare A.json B.json                    # behaviour diff (exit 1 if different)
python benchmarks/memory.py --out benchmarks/baselines/<folder>/memory.json
```

Reading them:

- **Behaviour** (pose calls, repetitions, interruptions, per-frame tracking decisions) is deterministic on one
  machine and was identical for `main`, Phase 1 and Phase 2 on the M3 (`parity.py --compare`: "identical
  behaviour"). Pose calls and repetition counts also equal the hackathon run on the Intel PC.
- **Timings and memory** are machine-specific. Do not compare M3 timings with the Intel PC timings as if they
  were the same experiment; compare runs within one machine.
- The **VLM contention** part needs LM Studio. It was not running on the M3, so those runs record
  `"status": "failed"`. Demanding experiments (VLM, larger pose models) belong on the teammate's PC (D-18).
- Clips: public Wikimedia Commons files, provenance in `benchmarks/manifest.json`. They are jumping jacks, not
  rehabilitation footage; repetition counts are machine-assisted, not independent ground truth (04).
