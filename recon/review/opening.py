"""Turn existing review evidence into a Studio config. Never edit the scene."""

import json
import os
from pathlib import Path

import numpy as np

from recon.io.presentation import image_detail
from .archive import records


def opening_frame(folder, scene):
    """Prefer a supported, textured forward render, then open the closest *training* view.

    Do not score the reference photo. Frame numbers alone cannot distinguish runs, so
    verify the archived world camera too. This is for presentation, never evaluation.
    """
    corridor = scene['capture_corridor']
    ids = np.asarray(corridor['frame_ids'])
    centers = np.asarray(corridor['centers'])
    rotations = np.asarray(corridor['rotations_c2w'])
    train = np.isin(ids, corridor['training_frame_ids'])
    index = {int(frame): i for i, frame in enumerate(ids)}
    best, result = -1., None
    for row in records(folder / 'graded.csv'):
        if row['mode'] != 'forward':
            continue
        stem = folder / f"{int(row['n']):03d}_forward"
        evidence = stem.with_name(stem.name + '_e.npz')
        if not evidence.is_file():
            continue
        i = index.get(int(row['frame']))
        with np.load(evidence, allow_pickle=False) as data:
            pose = data['pose']
        if (i is None or pose.shape != (4, 4) or not np.allclose(pose[:3, 3], centers[i], atol=1e-5, rtol=0)
                or not np.allclose(pose[:3, :3], rotations[i], atol=1e-5, rtol=0)):
            raise ValueError('复核机位与导出场景不一致，不能用来选择开场')
        visible, reliable = float(row['graded']), float(row['strict'])
        if visible < .8:
            continue
        distances = np.linalg.norm(centers - centers[i], axis=1)
        cosines = (np.einsum('nij,ij->n', rotations, rotations[i]) - 1) / 2
        nearby = train & (distances <= corridor['recommended_max_distance']) & (
            cosines >= np.cos(np.deg2rad(corridor['recommended_max_angle_deg'])))
        if not nearby.any():
            continue
        score = reliable * visible * image_detail(stem.with_suffix('.jpg'))
        if score > best:
            best = score
            result = int(ids[np.argmin(np.where(nearby, distances, np.inf))])
    return result


def write_studio_config(folders, exports, out):
    if len(folders) != len(exports):
        raise ValueError('每个复核目录都要提供对应的导出目录')
    methods = []
    for i, (folder, export) in enumerate(zip(folders, exports), 1):
        scene = json.loads((Path(export) / 'scene.json').read_text(encoding='utf-8'))
        item = dict(id=f'route-{i}', scene=os.path.relpath(Path(export).resolve(), out))
        frame = opening_frame(folder, scene)
        if frame is not None:
            item['opening_frame'] = frame
        methods.append(item)
    path = out / 'studio.json'
    path.write_text(json.dumps({'methods': methods}, indent=2, ensure_ascii=False), encoding='utf-8')
    return path
