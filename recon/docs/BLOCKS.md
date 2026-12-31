# Spatial blocks for Gaussian initialisation

Use blocks when coarsening an entire scene at once takes too much host memory. They change **only the starting points** for 3D Gaussian Splatting. Multi-view checks still use all eligible training neighbours. The delivered point cloud, camera poses and depth maps do not change. Training loads one merged seed cloud and still runs globally. This is not block-wise training or an out-of-core reconstruction pipeline.

## Enable it

Add these fields to the offline configuration, keeping the other settings for your input. Lengths are in the world coordinates used by fusion, normally metres. Choose the edge length for the scene, not for the camera frame rate.

```yaml
fusion:
  init_max_points: auto
  init_block_size: 10.0
  init_block_overlap: 0.5
train:
  init_cloud: footprint
```

Omit `init_block_size` and `init_block_overlap` to keep the global algorithm. With blocks enabled, the overlap on each face defaults to 5% of the edge length. It may be zero and must be less than half the edge length. A single large block saves no working memory; tiny blocks raise bookkeeping costs, and may exhaust the budget before every occupied block gets a point.

## What gets merged

1. A point belongs to the cube at `floor(xyz / init_block_size)` on the world grid. Every face belongs to its positive side, including at negative coordinates. Bucket observations as frames arrive, preserving their order within each frame and each block.
2. Estimate the local pixel footprint from the median of sizes in the block **and** its surrounding band, including edges and corners. This is the base for rounding each core footprint to the nearest power of two times the base. The band affects resolution, not ownership. Never average a neighbour's position or colour into this core or count it as another view. This prevents duplicate emission of overlap observations, not all near-coincident points on opposite sides of a face.
3. Count occupied cells per core using the same fine-to-coarse suppression as global `auto`. Apply the [global auto budget](PIPELINE.md) once to the sum of these counts, including `train.max_gaussians` if set. Changing the local grids can change the occupied count and therefore the total budget.
4. Give each occupied core one point if possible. Apportion the rest in proportion to its unused native cells, rounding down and assigning leftover points in descending order of fractional remainder. If the cap is smaller than the number of occupied cores, only the cores with the most native cells get one point. Break ties in lexicographic block order.
5. Coarsen each core independently, reserving up to about 15% of its quota for splitting cells. Use the same spatial separation, balance, colour contrast and source-frame votes as global `auto`. If a grid change leaves too few cells to reach the quota even after splitting, take evenly spaced rows in native cell order instead. No points are padded, and unused quota is not transferred across a boundary.

The pipeline keeps one copy of the partitioned observations in memory, plus per-frame grouping data, the current block's working arrays and the merged output. It does not form the full scene's native cloud or scan every observation for every block. Input arrays supplied by a caller remain live as well. Dense cores can still dominate peak memory.

## Inspect or replay

`fuse/gaussian_init.npz` has the existing `points` and `colors` arrays (float32, RGB in [0, 1]). In `fuse/report.json`, `gaussian_init.mode` is `blocks`. Each entry in `gaussian_init.blocks` records its grid `index`, core `candidates`, extra `halo` samples, `footprint_base`, `native_points`, `footprint_factor`, `split_cells` and any `grid_fallback`. Its output occupies rows `[start, start + budget)`. Sum the core counts to recover `candidates`; sum the quotas to recover both `budget` and `points`. Do not add `halo` to either total.

For frame-ordered observations, call `recon.fusion.blocks.block_footprint_cloud(xyz, rgb, sizes, frame_offsets=offsets, block_size=10.0, overlap=0.5, max_gaussians=None)`. Supply `N × 3` world positions, `N × 3` uint8 RGB, positive projected footprint sizes of length `N`, and integer offsets starting at zero and ending at `N`. Empty frames may repeat an offset. The return value is `(points, colors, report)`; unlike the pipeline wrapper, this function returns **byte-scale floating-point RGB**. Divide by 255 before writing a training seed.

Run `python -m pytest -q tests/test_fusion_blocks.py` to check ownership, overlap, quotas and frame handling. To evaluate a new scene, compare the same input and point cap with and without blocks, separating coverage near block faces from the interior. Point projection checks do not measure trained image quality.
