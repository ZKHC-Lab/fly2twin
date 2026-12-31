# Registering phone RGB-D routes

Use `python -m recon.multiview` when each video has already been reconstructed separately. The first route defines the world frame and the unit of length. Every other route must independently match the first. No chain through an intermediate route is attempted. A scale inferred from walking speed remains an assumption after alignment.

## Inputs and invocation

Each package has a CSV (`frames.csv`) and a NumPy archive (`cameras.npz`). CSV rows are in archive order, starting with index 0. Required columns:

- `index`, strictly increasing integer `frame_id`, `split` (`train` or `test`), `weak` and `jump` (`0` or `1`);
- `rgb`, `mask`, `depth`: paths relative to the package. Use undistorted RGB, an 8-bit single-channel confidence mask (nonzero keeps a pixel) and a floating-point NPY of camera-axis Z distances, all on the same grid. Depth and camera centres must have the same units within a route.

The archive supplies `frame_id`, `train`, `weak`, `jump` (one value per row), `K_depth` (N×3×3 pinhole intrinsics with no skew, first pixel centre at 0,0) and `c2w` (N×4×4 rigid camera-to-world transforms, right/down/forward). Intrinsics may differ across cameras. Pixel thresholds target a 512×288 grid. Joint fusion requires a common grid size across packages.

Install XFeat separately, with its checkout on `PYTHONPATH` so `modules.xfeat` is importable. Use a local checkpoint and a CUDA device. For example, from the repository root:

```bash
PYTHONPATH="$XFEAT:$PWD" python -m recon.multiview "$REF" "$SOURCE" \
  --weights "$XFEAT/weights/xfeat.pt" --out "$NEW_OUTPUT"
```

Use a new output directory for each invocation. By default this writes only `registration.json`. The report gives the sample indices and per-source decisions in argument order. A rejection exits with status 2; no joint model is written, even when some routes passed. A successful pair reports the source-to-reference similarity `p_ref = scale * R @ p_src + t`. To obtain reference cameras, rotate orientations by `R`, transform centres as points and multiply Z by `scale`.

For local overlap, specify `--segment START END` **once per package**, in argument order. This requires increasing presentation times in the `pts_s` column of each CSV. For example, `--segment 20 40 --segment 0 18` restricts the reference to seconds 20–40 and the source to 0–18, endpoints included. Only these intervals enter sampling, extent checks, joint fusion and training. The report records the chosen intervals. A local result says nothing about alignment outside them.

## Evidence required

1. Exclude weak, jump and original test views. Sample `--views` (default 108, at least 12) evenly from each remaining sequence. Reserve sample indices 1, 4, 7, … on **both** sides before matching. Only fit-to-fit and check-to-check comparisons are made. These checks test the cross-route transform, not upstream pose or depth quality.
2. Keep up to 512 XFeat keypoints with valid masked depths among the top 2048 detections. Use mutual nearest descriptors, cosine above 0.65 and a forward Euclidean distance ratio below 0.8. In each split, take the largest matches first, allowing each camera once, at least 12 matches per pair. Keep at most 64 by cosine. No geometric residual enters this choice.
3. Fit only on the fit split. Draw 512 triples (seed 42), reject collinear triples, reflections and scales outside 0.25–4. Score truncated squared 3D error with equal mass per pair, then refit five times on inliers. The distance limit is 6% of reference Z, clipped to 0.08–0.50 reference units.
4. With the transform frozen, require both the distance limit and at most 6 pixels of reprojection error in **each** direction. A pair needs at least eight inliers and at least half of its matches. In **each** split, at least half the pairs and half the matches must pass. Passing pairs must cover at least three sites: greedily retain pairs whose two camera centres are each at least one reference unit from their respective previously retained centres. Medians include outliers. Points behind a camera count as failures and are reported separately from the pixel median.

5. Reject a cluster of checks confined to a small part of either route. On each side the longest baseline between passing check cameras must be at least a quarter of the route span (twice the 90th percentile distance of usable training centres from their mean). `check_extent` reports these ratios. This is a veto after fitting; it never changes the transform. A local `check.passed` alone is not an overall acceptance.

A failed check is not evidence of no overlap. Short overlap, viewpoint change, depth errors or scale drift can all cause rejection. Repeated structures can also yield a false match. One similarity cannot repair local drift. Visually inspect the supported sites and unobserved parts before relying on the result.

## Joint geometry versus training

- Add `--fuse` to recompute the joint neighbour graph and depth agreement on CUDA for all usable training frames, not only sampled views. Use the supplied masks, stride 2, no depth cutoff and [automatic footprint initialization](INPUTS.md#automatic-gaussian-initialization). This uses the observed surface at the available resolution, not a fixed seed count. Unlike the full phone preset, it does not reconstruct a looser mask from raw confidence. Each route must contribute observations. The report counts cross-route neighbour pairs, not confirmed correspondences. The output includes aligned poses and per-view intrinsics, a manifest mapping new IDs to their sources, scaled training depths and masks, and `fuse/gaussian_init.npz` (RGB points for initialization). Test slots have zero priors. RGB paths refer to the original packages. Reserve about five bytes per pixel per usable frame on disk for the cache alone.
- Instead of `--fuse`, `--train-steps N` runs the same fusion then calls the [phone trainer](../pipeline.py) once for all routes. The model is `train/final.pt` only after training succeeds. The training input uses the depth-grid images and this joint seed cloud, not the full-resolution phone preset. This entry point does not run evaluation or export, or create stage completion markers. Training quality and convergence have not been validated here.
