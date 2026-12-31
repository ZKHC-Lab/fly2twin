import pytest


def test_foreground_requires_multiple_conflicts_and_no_support():
    torch = pytest.importorskip('torch')
    from recon.gaussian.surface import surface_votes, suspect_centers

    # Same ray: foreground, behind the measured surface, on the surface, uncertain extent,
    # a match in a single weak view. One more point projects outside the image.
    centers = torch.tensor([[0., 0., z] for z in [1., 3., 2., 1., .5]] + [[8., 0., 1.]])
    scales = torch.full_like(centers, .001)
    scales[3, 0] = .5
    splats = dict(means=centers, scales=scales.log())
    poses = torch.eye(4).repeat(4, 1, 1)
    K = torch.eye(3).repeat(4, 1, 1)
    depth = torch.tensor([4., 4., 4., 1.]).reshape(-1, 1, 1)
    good = torch.tensor([True, True, True, False]).reshape(-1, 1, 1)
    support, conflict = surface_votes(splats, poses, K, depth, good, 2.)
    assert conflict.tolist() == [3, 0, 0, 0, 3, 0]
    assert suspect_centers(support, conflict).tolist() == [True, False, False, False, False, False]
    good[0] = False
    assert not suspect_centers(*surface_votes(splats, poses, K, depth, good, 2.)).any()
    with pytest.raises(ValueError, match='one camera'):
        surface_votes(splats, poses[1:], K, depth, good, 2.)
