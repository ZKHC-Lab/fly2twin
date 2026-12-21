# SPDX-License-Identifier: Apache-2.0
"""Combinatorial checks on triangle indices. Does not infer surface quality or watertightness."""
from numbers import Integral

__all__ = ['triangle_topology']


def _roots(count, left, right):
    """Union the endpoints of each undirected link; always point to a smaller root."""
    import torch

    roots = torch.arange(count, device=left.device)
    while left.numel():
        a, b = roots[left], roots[right]
        roots.scatter_reduce_(0, a.maximum(b), a.minimum(b), reduce='amin')
        while not torch.equal(roots, roots[roots]):
            roots = roots[roots]
        remaining = roots[left] != roots[right]
        left, right = left[remaining], right[remaining]
    return roots


def _duplicate_faces(faces, vertex_count):
    """Canonicalize three ids without packing the cube of the vertex count into int64."""
    import torch

    a, b, c = faces.long().sort(dim=1).values.unbind(dim=1)
    _, prefix = torch.unique(a * vertex_count + b, return_inverse=True)
    key = prefix * vertex_count + c
    return len(faces) - torch.unique(key).numel()


def triangle_topology(faces, vertex_count):
    """Return JSON-ready counts for a nonempty F×3 torch int32/int64 index tensor.

    Components use shared undirected edges, not vertex contact. At each used
    vertex, the incident faces must form one fan and each edge must have one
    or two incident faces. Open fans are valid. A disconnected fan is counted
    even if all edges have incidence two. Winding and duplicate triangles are
    separate diagnostics, not reasons to join or split a fan. Repeated indices
    in one face are invalid. Unreferenced vertices are reported separately.

    All array work stays on the input device. No faces are removed and no
    coordinates are welded. The caller must check areas and intersections
    separately; these counts alone do not certify a valid solid.
    """
    import torch

    if not isinstance(faces, torch.Tensor) or faces.dtype not in (torch.int32, torch.int64):
        raise TypeError('faces must be a torch int32 or int64 tensor')
    if faces.layout != torch.strided or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError('faces must be a nonempty dense F x 3 tensor')
    if isinstance(vertex_count, bool) or not isinstance(vertex_count, Integral) or vertex_count < 3:
        raise ValueError('vertex_count must be an integer of at least three')
    n = int(vertex_count)
    if max(n, len(faces)) * n > 2**63:
        raise ValueError('index range too large for int64 keys')
    # Comparing an int32 tensor to a larger Python scalar can wrap the scalar.
    indices = faces.long()
    if (indices < 0).any() or (indices >= n).any():
        raise ValueError('face index outside the vertex array')
    if (indices == indices.roll(-1, 1)).any():
        raise ValueError('repeated vertex index within a triangle')

    # Compress only referenced ids. A large, sparsely referenced vertex table
    # should not require a separate allocation proportional to vertex_count.
    used, compact = torch.unique(indices, return_inverse=True)
    del indices
    m = len(used)
    duplicates = _duplicate_faces(compact, m)
    start = compact.reshape(-1)
    end = compact.roll(-1, 1).reshape(-1)
    keys, order = (start.minimum(end) * m + start.maximum(end)).sort()
    edges, multiplicity = torch.unique_consecutive(keys, return_counts=True)
    boundary = edges[multiplicity == 1]
    multi = edges[multiplicity > 2]
    boundary_vertices = torch.unique(torch.cat((boundary // m, boundary % m))).numel()
    branches = torch.zeros(m, dtype=torch.bool, device=faces.device)
    branches[multi // m] = True
    branches[multi % m] = True

    # Equal-key neighbours form a chain through *all* faces incident to an
    # edge, including non-manifold edges. Test winding only on two-sided edges.
    forward = start < end
    last = multiplicity.cumsum(0)[multiplicity == 2] - 1
    winding = (forward[order[last]] == forward[order[last - 1]]).sum()
    equal = keys[1:] == keys[:-1]
    a, b = order[:-1][equal], order[1:][equal]
    del keys, order, equal, last, end
    labels = _roots(len(faces), a // 3, b // 3)
    sizes = torch.unique(labels, return_counts=True)[1]

    # One node per triangle corner. Link both low-id endpoints and both
    # high-id endpoints across each shared edge, irrespective of winding.
    def corners(indices):
        nxt = indices + 1 - 3 * (indices % 3 == 2).long()
        return torch.cat((torch.where(forward[indices], indices, nxt),
                          torch.where(forward[indices], nxt, indices)))

    fans = _roots(3 * len(faces), corners(a), corners(b))
    roots = fans == torch.arange(len(fans), device=faces.device)
    split = torch.bincount(start[roots], minlength=m) > 1
    return {
        'vertices': n, 'unused_vertices': n - m, 'faces': len(faces),
        'duplicate_faces': duplicates, 'edges': len(edges),
        'boundary_edges': len(boundary), 'boundary_vertices': boundary_vertices,
        'nonmanifold_edges': len(multi), 'inconsistent_winding_edges': int(winding),
        'nonmanifold_vertices': int((branches | split).sum()),
        'vertices_on_nonmanifold_edges': int(branches.sum()),
        'disconnected_fan_vertices': int((split & ~branches).sum()),
        'components': len(sizes), 'largest_component_faces': int(sizes.max()),
        'isolated_faces': int((sizes == 1).sum()),
    }
