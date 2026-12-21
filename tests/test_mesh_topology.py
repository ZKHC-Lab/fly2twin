# SPDX-License-Identifier: Apache-2.0
"""Fan connectivity is independent of winding; vertex contacts are not shared edges."""
from collections import defaultdict
import json

import pytest

from recon.evaluation.mesh_topology import triangle_topology

pytestmark = pytest.mark.gpu


def _gpu(rows):
    import torch

    return torch.tensor(rows, device='cuda', dtype=torch.int32)


def test_closed_shells_touching_at_one_vertex_are_not_manifold():
    tetra = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
    a = triangle_topology(_gpu(tetra), 4)
    assert a['components'] == 1 and a['nonmanifold_vertices'] == a['boundary_edges'] == 0
    b = triangle_topology(_gpu(tetra + [[v + 3 if v else 0 for v in row] for row in tetra]), 8)
    assert b['vertices'] == 8 and b['unused_vertices'] == 1
    assert b['components'] == 2 and b['largest_component_faces'] == 4
    assert b['edges'] == 12 and b['faces'] == 8
    assert b['nonmanifold_edges'] == b['boundary_edges'] == b['inconsistent_winding_edges'] == 0
    assert b['nonmanifold_vertices'] == b['disconnected_fan_vertices'] == 1
    assert b['vertices_on_nonmanifold_edges'] == 0
    assert json.loads(json.dumps(b)) == b


def test_winding_duplicate_and_branch_are_distinct():
    rows = [[0, 1, 2], [0, 1, 3]]
    square = triangle_topology(_gpu(rows), 4)
    assert square['inconsistent_winding_edges'] == 1
    assert square['nonmanifold_vertices'] == square['nonmanifold_edges'] == 0
    assert square['boundary_vertices'] == square['boundary_edges'] == 4
    branch = triangle_topology(_gpu(rows + [[1, 0, 4], [0, 5, 6]]), 7)
    assert branch['nonmanifold_edges'] == 1 and branch['nonmanifold_vertices'] == 2
    assert branch['disconnected_fan_vertices'] == 0  # vertex 0 is already on a branch
    assert branch['components'] == 2 and branch['isolated_faces'] == 1
    duplicate = triangle_topology(_gpu([[0, 1, 2], [2, 1, 0], [0, 2, 1]]), 3)
    assert duplicate['duplicate_faces'] == 2 and duplicate['nonmanifold_edges'] == 3


def test_single_face_noncontiguous_indices_and_sparse_vertex_table():
    import torch

    faces = torch.tensor([[2, 0, 90000002, 0, 43000000, 0]], dtype=torch.long, device='cuda')[:, ::2]
    assert not faces.is_contiguous()
    old = faces.clone()
    info = triangle_topology(faces, 90000003)
    assert info['unused_vertices'] == 90000000 and info['boundary_edges'] == 3
    assert info['components'] == info['isolated_faces'] == 1
    assert info['nonmanifold_vertices'] == 0 and torch.equal(old, faces)
    assert triangle_topology(_gpu([[2, 1, 0]]), 2**31)['unused_vertices'] == 2**31 - 3


def test_flipping_faces_does_not_break_a_fan():
    # All eight faces meet around 0. Reversing alternating faces creates
    # orientation conflicts, not a disconnected vertex or a new component.
    rows = [[0, i + 1, (i + 1) % 8 + 1] for i in range(8)]
    a = triangle_topology(_gpu(rows), 9)
    b = triangle_topology(_gpu([f[::-1] if i % 2 else f for i, f in enumerate(rows)]), 9)
    assert a.pop('inconsistent_winding_edges') == 0
    assert b.pop('inconsistent_winding_edges') == 8
    assert a == b and a['nonmanifold_vertices'] == 0 and a['components'] == 1
    assert a['boundary_vertices'] == a['boundary_edges'] == 8


def test_random_soups_against_independent_graph_search():
    import random

    def groups(nodes, pairs):
        adjacent = {i: set() for i in nodes}
        for a, b in pairs:
            adjacent[a].add(b)
            adjacent[b].add(a)
        remaining, sizes = set(nodes), []
        while remaining:
            stack, size = [remaining.pop()], 0
            while stack:
                current = stack.pop()
                size += 1
                fresh = adjacent[current] & remaining
                remaining -= fresh
                stack.extend(fresh)
            sizes.append(size)
        return sizes

    rng = random.Random(3217)
    for n in (5, 18, 71):
        rows = [rng.sample(range(n), 3) for _ in range(79)]
        edges, vertices = defaultdict(list), defaultdict(set)
        for i, face in enumerate(rows):
            for a, b in zip(face, face[1:] + face[:1]):
                edges[tuple(sorted((a, b)))].append(i)
                vertices[a].add(i)
        pairs = [(a, b) for ids in edges.values() for a in ids for b in ids if a < b]
        sizes = groups(range(len(rows)), pairs)
        branches = {u for e, ids in edges.items() if len(ids) > 2 for u in e}
        separate = set()
        for u, ids in vertices.items():
            links = [(a, b) for a, b in pairs if a in ids and b in ids and u in set(rows[a]) & set(rows[b])]
            if len(groups(ids, links)) > 1:
                separate.add(u)
        data = triangle_topology(_gpu(rows), n)
        assert data['nonmanifold_vertices'] == len(branches | separate)
        assert data['disconnected_fan_vertices'] == len(separate - branches)
        assert data['components'] == len(sizes) and data['largest_component_faces'] == max(sizes)
        assert data['duplicate_faces'] == len(rows) - len({tuple(sorted(f)) for f in rows})


def test_invalid_triangle_indices():
    import torch

    with pytest.raises(TypeError):
        triangle_topology(_gpu([[0, 1, 2]]).float(), 3)
    for faces in ([], [[1, 2]], [[0, -1, 2]], [[0, 1, 3]], [[0, 0, 1]], [[1, 0, 1]]):
        with pytest.raises(ValueError):
            triangle_topology(_gpu(faces), 3)
    with pytest.raises(ValueError):
        triangle_topology(torch.empty((0, 3), dtype=torch.long, device='cuda'), 3)
    for count in (2, False, 4., 2**32):
        with pytest.raises(ValueError):
            triangle_topology(_gpu([[0, 1, 2]]), count)
