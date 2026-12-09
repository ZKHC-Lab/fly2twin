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

0. **GPU first** (project rule since 2026-12-03): every computation that has a GPU version runs on the GPU, and the GPU is not left idle; heavy iterative work does not stay on the CPU. A CPU-only setting is kept only as the fallback of machines without a GPU (the onboard computer). Compare devices with the same method on both, as below. As of 2026-12-03 these steps have no GPU version in use: PNG decoding (torchvision and nvImageCodec decode PNG on the CPU), COLMAP triangulation, the Jacobian evaluation and Schur elimination inside Ceres (only the factorisation runs on the GPU), and the local BA of COLMAP's mapper below 50 images (the threshold cannot be changed from pycolmap).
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
| 2026-12-02 | Last two BA rounds limited to 25 iterations (`sfm.ba_iterations: [100, 25, 25]`) | Pose stage, 4K lounge, one stage at a time on the server: 82 → 57 min; BA solver 56 → 33 min | Held-out PSNR 33.92 → 33.93 dB (two baseline runs: 33.921 and 33.917) | Superseded by the exact solver below |
| 2026-12-02 | 20 threads instead of 8 (`sfm.threads`) | Pose stage 82 → 73 min | 33.92 dB | No: within the load noise |
| 2026-12-02 | Keyframe BA, every 2nd / 4th frame (branch keyframe-ba-1202; every 3rd frame leaves the keyframes without verified pairs, since sequential matching pairs frames 1, 2, 4, 8 apart) | Pose stage 42 / 24 min | 30.98 / 30.37 dB (−2.9 / −3.6 dB) | No |
| 2026-12-02 | Almost no feature BA (every 3rd frame, see above: 641 points) | Pose stage 39 min | 24.02 dB (−9.9 dB) | No: the BA cannot be dropped |
| 2026-12-03 | Exact sparse Schur instead of the iterative solver above 1000 frames (pycolmap's `max_num_images_direct_sparse_cpu_solver` 1000 → 5000) | BA solver, 4K lounge: 56 → 8.7 min (iterations 101/101/91 → 83/32/32); 2311-frame office video (2048 features): rounds of 896 / 254 / 278 s (11-28, iterative, other code version) → 140 / 137 / 129 s, peak memory of the pose stage 6.3 GiB | Lounge 33.88 dB (−0.04, inside the bar); joined office video 28.69 against 28.92 dB, but a second baseline run also gave 28.69 dB; outdoor 25.91 against 26.05 dB | Through the GPU default: on the GPU, COLMAP selects exact sparse Schur up to 4000 frames |
| 2026-12-03 | GPU SIFT extraction and matching (`sfm.gpu`) | Extraction 3.6 → 0.4 min, matching 5.1 → 3.3 min (lounge) | 33.98 dB | Yes (default) |
| 2026-12-03 | BA linear solver on the GPU: cuDSS instead of SuiteSparse, same exact sparse Schur (pycolmap built with CUDA and cuDSS, [INSTALL.md](INSTALL.md#gpu-feature-matching-and-bundle-adjustment)) | Joined office video, idle desktop (RTX 5060 Laptop, 24 threads), runs alternated: BA solver 73.6 / 68.6 s against 170.4 / 148.8 s; dense Schur on cuSOLVER 206.6 s | Cameras of the two devices within 1.5e-5 of the path length, rotations 0.0007° | Yes (default) |
| 2026-12-03 | Loop closure solved on the GPU (Levenberg-Marquardt, exact Jacobian; scipy's trust region with finite differences before) | Chaining and loop closure, lounge: 502 → 21 s | Same cost function, slightly lower final cost (641.545 against 641.549); cameras within 5e-5 of the path length | Yes (default) |
| 2026-12-03 | Fusion's multiview check on the GPU, each frame image decoded once (`fusion.gpu`) | Profiled on the lounge: the check was 52% and the image decoding 39% of the 11.5 min fuse stage | Same clouds bit for bit (synthetic test) | Yes (default) |
| 2026-12-03 | Training frames and depth priors kept on the GPU (`train.gpu_cache_gb`) | (measured in the end-to-end runs) | Same values by construction (test) | Yes (default) |
| 2026-12-03 | All GPU defaults together (`extract.gpu`, `sfm.gpu`, `fusion.gpu`, `train.gpu_cache_gb`), end to end on the server | Pose stage: 4K lounge 81 → 24.7 min, joined office video 21.7 → 8.2 min, outdoor video (0459) 96 → 21.5 min; frame extraction (NVDEC) 32 → 48 s on the lounge, slower than the CPU decoder | Held-out PSNR against the CPU baseline: lounge 34.00 against 33.92 / 33.92 dB (two baseline runs), joined office video 28.89 against 28.92 / 28.69 dB, outdoor video 26.02 against 26.05 dB: within the run-to-run spread. Frames (NVDEC) are the same bytes as the CPU decoder's; fusion gives the same clouds as the NumPy check on the synthetic test; undistortion differs from cv2.remap by rounding (at most 2 grey levels) | Yes (defaults) |
