# SPDX-License-Identifier: Apache-2.0
"""Chunked landing BA: the prior BA of `ba.build` run on consecutive blocks of frames, so that the solver only holds
one block's observations at a time (whole-sequence BA on 3470 frames reached 24-31 GB).

Blocks follow frame order and share `overlap` frames with their neighbour. Each block gets a database holding only its
own images and the verified pairs inside it, and goes through exactly the BA of `ba.build` (three rounds, same
thresholds, same position prior). Every block is anchored by the same odometry positions, so no transform between
blocks is solved. Frames in an overlap take a blend of the two blocks' poses (weight of the later block rises linearly
across the overlap; positions linearly, rotations by spherical interpolation), so a frame near the end of a block, which
has fewer matches on one side, counts for less than the same frame near the middle of the next block. Matches between
frames that no block contains together (a revisit across blocks) are dropped; how many is recorded."""

import json
import sqlite3
from contextlib import closing
import numpy as np
from recon.io.common import dump
from .database import MAX_IMAGE_ID


def plan_chunks(n, size, overlap):
    """Frame ranges [(start, stop), ...] of consecutive blocks of at most `size` frames sharing `overlap` frames.

    k = ceil(n / (size - overlap)) blocks of equal core length; each block extends overlap // 2 frames before and
    overlap - overlap // 2 after its core, so every overlap is exactly `overlap` frames and no block exceeds `size`
    (the first and last ones are shorter). n <= size gives one block."""
    size, overlap = int(size), int(overlap)
    if overlap < 1 or size < 2 * overlap + 2:
        raise ValueError(f'chunk size {size} and overlap {overlap}: need overlap >= 1 and size >= 2 * overlap + 2')
    if n <= size:
        return [(0, n)]
    k = -(-n // (size - overlap))
    bounds = [round(i * n / k) for i in range(k + 1)]
    before = overlap // 2
    return [(max(0, bounds[i] - before), min(n, bounds[i + 1] + overlap - before)) for i in range(k)]


def membership(members, n):
    """Boolean n x k matrix: frame i is in block j. `members[j]` is a (start, stop) range or an array of frame indices."""
    m = np.zeros((n, len(members)), bool)
    for j, block in enumerate(members):
        if isinstance(block, tuple):
            m[block[0] : block[1], j] = True
        else:
            m[np.asarray(block), j] = True
    return m


def dropped_matches(database, names, members):
    """Verified pairs and verified matches that no block contains (both frames in one block) against all of them.

    `names[i]` is frame i's image name; `members` as in `membership`. Reads pair ids and match counts only."""
    with closing(sqlite3.connect(f'file:{database}?mode=ro', uri=True)) as con:
        ids = dict(con.execute('SELECT name,image_id FROM images'))
        rows = np.array(con.execute('SELECT pair_id,rows FROM two_view_geometries WHERE rows>0').fetchall(), np.int64)
    index = {ids[name]: i for i, name in enumerate(names)}
    first = np.array([index[i] for i in rows[:, 0] // MAX_IMAGE_ID]) if len(rows) else np.empty(0, int)
    second = np.array([index[i] for i in rows[:, 0] % MAX_IMAGE_ID]) if len(rows) else np.empty(0, int)
    inside = membership(members, len(names))
    kept = (inside[first] & inside[second]).any(axis=1) if len(rows) else np.empty(0, bool)
    lost = ~kept
    span = np.abs(first - second)
    return dict(
        verified_pairs=int(len(rows)),
        verified_pairs_dropped=int(lost.sum()),
        verified_pairs_dropped_fraction=float(lost.mean()) if len(rows) else 0.0,
        verified_matches=int(rows[:, 1].sum()) if len(rows) else 0,
        verified_matches_dropped=int(rows[lost, 1].sum()) if len(rows) else 0,
        verified_matches_dropped_fraction=float(rows[lost, 1].sum() / rows[:, 1].sum()) if len(rows) else 0.0,
        dropped_pair_frame_gap_p50_p90_max=np.percentile(span[lost], [50, 90, 100]).tolist() if lost.any() else None,
    )


def subset_database(source, destination, names):
    """A database with the images called `names` and the pairs among them (keypoints, matches, verified matches)."""
    import pycolmap as pc

    with pc.Database.open(destination):
        pass
    with closing(sqlite3.connect(destination)) as db:
        db.execute('ATTACH DATABASE ? AS src', (str(source),))
        db.execute('CREATE TEMP TABLE keep(name TEXT PRIMARY KEY)')
        db.executemany('INSERT INTO keep VALUES (?)', ((n,) for n in names))
        db.execute('CREATE TEMP TABLE ids(image_id INTEGER PRIMARY KEY)')
        db.execute('INSERT INTO ids SELECT image_id FROM src.images WHERE name IN (SELECT name FROM keep)')
        db.execute('INSERT INTO cameras SELECT * FROM src.cameras')
        db.execute('INSERT INTO images SELECT * FROM src.images WHERE image_id IN (SELECT image_id FROM ids)')
        db.execute('INSERT INTO keypoints SELECT * FROM src.keypoints WHERE image_id IN (SELECT image_id FROM ids)')
        for table in ('matches', 'two_view_geometries'):
            db.execute(
                f'INSERT INTO {table} SELECT * FROM src.{table} WHERE pair_id / {MAX_IMAGE_ID} IN (SELECT image_id FROM ids)'
                f' AND pair_id % {MAX_IMAGE_ID} IN (SELECT image_id FROM ids)'
            )
        db.commit()
        db.execute('DETACH DATABASE src')
    return destination


def blend(a, b, w):
    """Pose between c2w `a` (w=0) and `b` (w=1): position linear, rotation spherical."""
    from scipy.spatial.transform import Rotation

    Ra, Rb = Rotation.from_matrix(a[:3, :3]), Rotation.from_matrix(b[:3, :3])
    out = np.eye(4)
    out[:3, :3] = (Ra * Rotation.from_rotvec(w * (Ra.inv() * Rb).as_rotvec())).as_matrix()
    out[:3, 3] = (1 - w) * a[:3, 3] + w * b[:3, 3]
    return out


def rotation_between(a, b):
    from scipy.spatial.transform import Rotation

    return float(np.degrees(np.linalg.norm((Rotation.from_matrix(a[:3, :3]).inv() * Rotation.from_matrix(b[:3, :3])).as_rotvec())))


def merge_poses(ranges, chunk_poses):
    """Per-frame c2w from the blocks' results (`chunk_poses[j]` holds block j's frames) and the seam differences.

    Returns (poses, weight, seams): `weight[i]` is the later block's share in frame i (0 outside overlaps) and `seams[j]`
    the position (m) and rotation (deg) difference of the frames blocks j and j+1 share."""
    n = ranges[-1][1]
    poses = np.zeros((n, 4, 4))
    weight = np.zeros(n)
    seams = []
    for j, (a, b) in enumerate(ranges):
        poses[a:b] = chunk_poses[j]
    for j in range(len(ranges) - 1):
        lo, hi = ranges[j + 1][0], ranges[j][1]
        length = hi - lo
        centre, rot = [], []
        for t, i in enumerate(range(lo, hi)):
            mine = chunk_poses[j][i - ranges[j][0]]
            theirs = chunk_poses[j + 1][i - ranges[j + 1][0]]
            w = (t + 1) / (length + 1)
            poses[i] = blend(mine, theirs, w)
            weight[i] = w
            centre.append(float(np.linalg.norm(mine[:3, 3] - theirs[:3, 3])))
            rot.append(rotation_between(mine, theirs))
        seams.append(
            dict(
                seam=j,
                frames=[lo, hi],
                position_m_median_p90_max=[*np.percentile(centre, [50, 90]), max(centre)] if centre else None,
                rotation_deg_median_p90_max=[*np.percentile(rot, [50, 90]), max(rot)] if rot else None,
            )
        )
    return poses, weight, seams


def verified_graph(database, names):
    """(first, second, matches): frame indices and verified match counts of every verified pair."""
    with closing(sqlite3.connect(f'file:{database}?mode=ro', uri=True)) as con:
        ids = dict(con.execute('SELECT name,image_id FROM images'))
        rows = np.array(con.execute('SELECT pair_id,rows FROM two_view_geometries WHERE rows>0').fetchall(), np.int64)
    index = np.zeros(max(ids.values()) + 1, np.int64)
    for i, name in enumerate(names):
        index[ids[name]] = i
    return index[rows[:, 0] // MAX_IMAGE_ID], index[rows[:, 0] % MAX_IMAGE_ID], rows[:, 1].astype(float)


def _bisect(weights, idx, fraction):
    """Split frames `idx` into (fraction, 1 - fraction) of them: Fiedler vector of the match graph, then Kernighan-Lin
    swaps (which keep the sizes) to cut fewer matches."""
    import networkx as nx
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh

    sub = weights[idx][:, idx].tocsr()
    degree = np.asarray(sub.sum(axis=1)).ravel()
    scale = 1 / np.sqrt(np.maximum(degree, 1e-9))
    laplacian = sp.eye(len(idx)) - sp.diags(scale) @ sub @ sp.diags(scale)
    values, vectors = eigsh(laplacian, k=2, which='SA', v0=np.ones(len(idx)))
    order = np.argsort((vectors[:, np.argsort(values)[1]]) * scale, kind='stable')
    cut = int(round(len(idx) * fraction))
    graph = nx.Graph()
    graph.add_nodes_from(idx.tolist())
    upper = sp.triu(sub).tocoo()
    graph.add_weighted_edges_from((int(idx[i]), int(idx[j]), float(v)) for i, j, v in zip(upper.row, upper.col, upper.data))
    a, b = nx.algorithms.community.kernighan_lin_bisection(
        graph, partition=(set(idx[order[:cut]].tolist()), set(idx[order[cut:]].tolist())), max_iter=20, seed=0
    )
    return np.array(sorted(a)), np.array(sorted(b))


def plan_graph_blocks(database, names, size, overlap):
    """Blocks of frames that keep the verified matches together: (members, owner).

    k = ceil(n / (size - overlap)) parts of equal size, found by recursive bisection of the match graph (edge weight:
    verified matches), so revisits of a place fall in one block whatever the time between them. Every frame has one
    owner block; each block also takes the `overlap` frames outside it with the most verified matches to it (its halo,
    the counterpart of the time blocks' shared frames). `members[j]` is the sorted index array of block j (owned frames
    and halo); `owner[i]` the block that owns frame i."""
    import scipy.sparse as sp

    n = len(names)
    size, overlap = int(size), int(overlap)
    if overlap < 1 or size < 2 * overlap + 2:
        raise ValueError(f'chunk size {size} and overlap {overlap}: need overlap >= 1 and size >= 2 * overlap + 2')
    first, second, w = verified_graph(database, names)
    weights = sp.coo_matrix((np.r_[w, w], (np.r_[first, second], np.r_[second, first])), shape=(n, n)).tocsr()
    k = 1 if n <= size else -(-n // (size - overlap))
    parts = [np.arange(n)]
    while len(parts) < k:  # split the largest part, in proportion to the blocks it still has to yield
        want = [max(1, round(len(p) * k / n)) for p in parts]
        j = int(np.argmax(want))
        small = want[j] // 2
        a, b = _bisect(weights, parts.pop(j), small / want[j])
        parts += [a, b]
    owner = np.zeros(n, np.int64)
    for j, part in enumerate(sorted(parts, key=lambda p: p[0])):
        owner[part] = j
    members = []
    for j in range(len(parts)):
        mine = owner == j
        tie = np.asarray(weights[:, np.flatnonzero(mine)].sum(axis=1)).ravel()
        tie[mine] = 0
        halo = np.argsort(-tie, kind='stable')[: min(overlap, int((tie > 0).sum()))] if k > 1 else []
        members.append(np.union1d(np.flatnonzero(mine), halo))
    return members, owner


def merge_owned(members, owner, block_poses):
    """Per-frame c2w: each frame takes its owner block's pose; halo frames also give the seam difference between the
    block that hosts them and their owner. Returns (poses, seams) like `merge_poses`."""
    n = len(owner)
    poses = np.zeros((n, 4, 4))
    where = []
    for j, idx in enumerate(members):
        where.append({int(i): t for t, i in enumerate(idx)})
        mine = owner[idx] == j
        poses[idx[mine]] = block_poses[j][mine]
    centre, rot = [], []
    for j, idx in enumerate(members):
        for t, i in enumerate(idx):
            if owner[i] != j:
                theirs = block_poses[owner[i]][where[owner[i]][int(i)]]
                centre.append(float(np.linalg.norm(block_poses[j][t][:3, 3] - theirs[:3, 3])))
                rot.append(rotation_between(block_poses[j][t], theirs))
    seams = [
        dict(
            seam=0,
            frames=len(centre),
            position_m_median_p90_max=[*np.percentile(centre, [50, 90]), max(centre)] if centre else None,
            rotation_deg_median_p90_max=[*np.percentile(rot, [50, 90]), max(rot)] if rot else None,
        )
    ]
    return poses, seams


def build_chunked(
    data, database, images, out, size, overlap, sigma=0.05, rotation_sigma_deg=None, gpu=True, log=print, by='time'
):
    """`ba.build` on blocks of at most `size` frames sharing `overlap` frames, then the merged result.

    `by='time'`: consecutive blocks, shared frames blended. `by='graph'`: blocks that keep the verified matches together
    (`plan_graph_blocks`), every frame taken from the block that owns it.

    Writes `out/cameras.npz` (same keys as `ba.build`; points and colours of all blocks, so those in an overlap appear
    twice) and `out/reconstruction_prior.json`; each block's own outputs stay in `out/chunks/chunk_NN/` without its
    database and round folders. Needs `database` (mixed.db) as `ba.build` does; a block never opens another block's data."""
    import gc
    import resource
    import shutil
    import time
    from .ba import build

    start = time.perf_counter()
    cameras = out / 'cameras.npz'
    if cameras.exists() or (out / 'chunks').exists():
        raise FileExistsError('Existing chunked prior outputs; refusing to overwrite')
    n = len(data['image_names'])
    if by == 'time':
        members = plan_chunks(n, size, overlap)
    elif by == 'graph':
        members, owner = plan_graph_blocks(database, data['image_names'], size, overlap)
    else:
        raise ValueError("by must be 'time' or 'graph'")
    stats = dropped_matches(database, data['image_names'], members)
    (out / 'chunks').mkdir(parents=True)
    # What each block holds, so that the cut can be reproduced and inspected: `member_<j>` frame indices of block j and,
    # for graph blocks, `owner` of every frame (the halo of block j is its members it does not own).
    np.savez(
        out / 'chunks' / 'partition.npz',
        **{f'member_{j}': (np.arange(*b) if isinstance(b, tuple) else np.asarray(b)) for j, b in enumerate(members)},
        **({'owner': owner} if by == 'graph' else {}),
    )
    chunk_poses, chunk_obs, chunk_points, chunk_colors, chunk_info = [], [], [], [], []
    for j, block in enumerate(members):
        tick = time.perf_counter()
        directory = out / 'chunks' / f'chunk_{j:02d}'
        directory.mkdir()
        idx = np.arange(*block) if isinstance(block, tuple) else np.asarray(block)
        names = [data['image_names'][i] for i in idx]
        sub = subset_database(database, directory / 'mixed.db', names)
        part = {k: v[idx] for k, v in data.items() if k not in ('image_names',) and hasattr(v, '__len__') and len(v) == n}
        part['image_names'] = names
        build(part, sub, images, directory, sigma=sigma, rotation_sigma_deg=rotation_sigma_deg, gpu=gpu)
        sub.unlink()
        for old in directory.glob('prior_round[0-9]'):
            shutil.rmtree(old)
        with np.load(directory / 'cameras.npz', allow_pickle=False) as z:
            chunk_poses.append(z['c2w'])
            chunk_obs.append(z['observations'])
            chunk_points.append(z['points'])
            chunk_colors.append(z['colors'])
        report = json.loads((directory / 'reconstruction_prior.json').read_text())
        chunk_info.append(
            dict(chunk=j, frames=[int(idx[0]), int(idx[-1]) + 1], frame_count=len(idx), halo_frames=(int((owner[idx] != j).sum()) if by == 'graph' else None), points3D=report['points3D'], observations=report['observations'],
                 seconds=round(time.perf_counter() - tick, 1), rounds=report['rounds'][-1])
        )
        log(
            json.dumps(
                dict(
                    stage=f'ba_chunk_{j}',
                    frames=[int(idx[0]), int(idx[-1]) + 1],
                    frame_count=len(idx),
                    seconds=time.perf_counter() - tick,
                    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    end_epoch_s=time.time(),
                )
            )
        )
        gc.collect()
        try:  # hand the freed heap back, so the next block's peak does not stack on this one's
            import ctypes

            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except (OSError, AttributeError):
            pass
    if by == 'time':
        poses, weight, seams = merge_poses(members, chunk_poses)
    else:
        poses, seams = merge_owned(members, owner, chunk_poses)
    obs = np.zeros(n, np.int64)
    for block, o in zip(members, chunk_obs):
        idx = np.arange(*block) if isinstance(block, tuple) else np.asarray(block)
        obs[idx] = np.maximum(obs[idx], o)
    points = np.concatenate(chunk_points)
    colors = np.concatenate(chunk_colors)
    np.savez(
        cameras,
        frame_ids=data['frame_ids'],
        timestamp_ns=data['timestamp_ns'],
        blur=data['blur'],
        c2w=poses,
        K=data['K_L'],
        observations=obs,
        registered_indices=np.arange(n),
        points=points,
        colors=colors,
    )
    deviation = np.linalg.norm(poses[:, :3, 3] - data['c2w_L'][:, :3, 3], axis=1)
    far = deviation > 3 * sigma
    dump(
        out / 'reconstruction_prior.json',
        dict(
            group='prior',
            chunked=True,
            chunk_by=by,
            chunk_frames=int(size),
            chunk_overlap=int(overlap),
            chunks=chunk_info,
            seams=seams,
            seam_position_m_max=max((s['position_m_median_p90_max'][2] for s in seams if s['position_m_median_p90_max']), default=None),
            seam_rotation_deg_max=max((s['rotation_deg_median_p90_max'][2] for s in seams if s['rotation_deg_median_p90_max']), default=None),
            cross_chunk_matches=stats,
            seconds=time.perf_counter() - start,
            points3D=int(len(points)),
            registered_frames=n,
            input_frames=n,
            observations=int(obs.sum()),
            zero_observation_frame_ids=data['frame_ids'][obs == 0].tolist(),
            prior_disagreement_threshold_m=3 * sigma,
            prior_disagreement_frame_ids=data['frame_ids'][far].tolist(),
            prior_disagreement_m=np.round(deviation[far], 4).tolist(),
            prior_disagreement_observations=obs[far].tolist(),
            final_sim3=False,
            mode='Cartesian position prior BA in blocks'
            + ('' if rotation_sigma_deg is None else ' with fixed rotations; per-image rotation prior step'),
            rotation_sigma_deg=rotation_sigma_deg,
            sigma_m=sigma,
            zero_observation_pose='actual final model pose; not visually constrained',
        ),
    )
    return poses
