# Timing and speeding up the pipeline

Every run records how long each part took. This page says where those numbers are, where the time goes today, and the procedure a speed-up must pass before it changes a preset. Quality comes first: a speed-up that costs held-out PSNR beyond run-to-run noise is not adopted.

## What a run records

| Where | What |
| --- | --- |
| `complete.json` of every stage | `seconds`: wall time of the stage's last invocation (a training resumed from its checkpoint counts only the resumed part; `train/train_stats.json` `train_seconds` has the whole training loop) |
| `pose/report.json`, `pose.provider: vggt` | `seconds`: `depth_windows` (VGGT-Omega on the frames), `features_and_matching`, `chain_and_loops`, `refine` (the feature BA with its triangulation), `undistort`; `matching_seconds`: `extraction`, `sequential_matching`, `loop_matching`; `threads` |
| `rounds` in the same report | per BA round: `triangulation_seconds`, `adjustment_seconds`, and `solver`, the solver's one-line report (iterations, initial and final cost, why it stopped). When the focal-length check repeats the BA, `focal_guard.round_seconds` has both attempts |

`recon times OUTPUT_OR_RUN_FOLDER...` prints these for one or more runs as JSON, with the focal-length check's round times and the training loop's time across resumptions (`train/train_stats.json`) when present. Runs made before 2026-12-02 lack this breakdown (only the training time, `train_seconds`); the rest can be read from the log timestamps.

## Where the time goes

The pose stage dominates the phone preset. Measured from the log of one run (2026-12-01): the 4K lounge video, 1200 frames at 1920×1080, 4096 SIFT features per frame, `sfm.threads: 8`, on a server with a 22-core CPU quota and nothing else running.

| Step | Runs on | Minutes | Share |
| --- | --- | --- | --- |
| VGGT-Omega on the windows | GPU | 2.8 | 3% |
| SIFT extraction | CPU | 3.6 | 4% |
| Sequential matching and geometric verification | CPU | 5.1 | 6% |
| Loop matching (at most 600 pairs) | CPU | 0.1 | 0% |
| Chaining and loop closure (Python) | CPU | 7.7 | 9% |
| Triangulation, three rounds | CPU | 4.2 | 5% |
| BA solver, three rounds | CPU, 8 threads | 59.5 | 70% |
| Undistortion and report | CPU | 2.1 | 2% |
| Pose stage | | 85 | |

The first two BA rounds ran into the solver's limit of 100 iterations; the third converged one iteration short of it. The cost is the solver's own, in pixels as COLMAP reports it, over the observations of that round:

| Round | Iterations | Stopped because | Solver cost, start → end (px) | Solver minutes |
| --- | --- | --- | --- | --- |
| 1 (16 px) | 101 | limit reached | 2.35 → 0.69 | 16.7 |
| 2 (8 px) | 101 | limit reached | 0.652 → 0.644 | 21.4 |
| 3 (4 px) | 99 | converged | 0.547 → 0.545 | 21.4 |

Rounds 2 and 3 took 43 minutes and lowered their solver cost by about 1.2% and 0.4%. Each problem had about 6.6 million residuals and 1 million parameters. `sfm.ba_iterations` sets the limit per round.

## Adopting a speed-up

1. **Measure first**, with `recon times`, on a machine doing nothing else heavy. Run one pose stage at a time: the stages compete for the CPU quota, so timings of runs that overlapped are not comparable.
2. **Write the prediction and the bar before running**: the expected time, and the quality change that would stop the adoption.
3. **Change one thing per run.** Same video, same preset otherwise, same code version. Include a second run of the unchanged baseline: with several threads the BA is not bit-identical from run to run, and the difference between the two baseline runs is the noise every other comparison is read against.
4. **Quality bar**: the held-out PSNR (fixed cameras) of the candidate is not lower than the baseline's by more than the baseline-to-baseline difference plus 0.05 dB. Also report how far the candidate's cameras are from the baseline's after a similarity alignment (centres in metres, rotations in degrees).
5. **Confirm on other kinds of video** before a preset changes: at least a weakly textured indoor video and an outdoor video, besides the one it was tuned on.
6. **Record**: the change, the measured times and the quality numbers go into the table below, and the value into [PIPELINE.md](PIPELINE.md) and [INPUTS.md](INPUTS.md) where the setting is described.

## Speed-ups tried

| Date | Change | Time | Quality | Adopted |
| --- | --- | --- | --- | --- |
| 2026-11-25 | Training reads images and scales depth priors in a background thread, 64 steps ahead; same content and order | Per training step on the server: phone reference (1050 frames, 1600×900) 32.5 / 31.6 ms → 18.1 / 18.8 ms; drone scan (492 frames, 1280×720) 20.2 / 20.7 ms → 13.0 / 13.5 ms (old and new code alternated, 6000 steps each) | Unchanged by construction | Yes (`train.loader_workers: 4`) |
| 2026-12-01 | `sfm.max_features` 4096 / 2048 / 1024 | Pose stage, 4K lounge: 85 / 41 / 32 min; a 95 s outdoor video: 91 / 65 / 38 min; peak memory 6.3–6.5 GiB in all cases | 4096 against 2048 on eleven of twelve test videos: held-out PSNR −0.24 to +0.95 dB, mean +0.15 dB, better on feature-rich outdoor videos; the twelfth, filmed standing in place, varied more between runs than between settings; 1024 scored like 2048 on both timed videos | 4096 kept for quality; 2048 or 1024 on a slower machine |
