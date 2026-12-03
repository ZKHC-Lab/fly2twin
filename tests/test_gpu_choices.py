"""Which device a step will use, decided without a GPU: the NVDEC rule and the BA device report."""
from types import SimpleNamespace

from recon.poses.options import ba_device
from recon.video.extract_frames import decoder


def test_only_streams_nvdec_decodes_go_to_nvdec():
    assert decoder(dict(codec='h264', pix_fmt='yuv420p'), True) == (['-hwaccel', 'cuda'], 'format=yuv420p,', 'nvdec')
    assert decoder(dict(codec='hevc', pix_fmt='yuv420p10le'), True)[2] == 'nvdec'
    for codec, fmt in (('prores', 'yuv422p10le'), ('h264', 'yuv422p'), ('hevc', None), (None, 'yuv420p')):
        options, first, what = decoder(dict(codec=codec, pix_fmt=fmt), True)
        assert options == [] and first == '' and what.startswith('cpu (')
    assert decoder(dict(codec='h264', pix_fmt='yuv420p'), False) == ([], '', 'cpu (extract.gpu: false)')


def summary(solver, sparse='CUDA_SPARSE', dense='CUDA', preconditioner='SCHUR_JACOBI'):
    s = SimpleNamespace(
        linear_solver_type_used=f'LinearSolverType.{solver}',
        sparse_linear_algebra_library_type=f'SparseLinearAlgebraLibraryType.{sparse}',
        dense_linear_algebra_library_type=f'DenseLinearAlgebraLibraryType.{dense}',
        preconditioner_type_used=f'PreconditionerType.{preconditioner}',
        **{f'{k}_time_in_seconds': 1.0 for k in ('linear_solver', 'jacobian_evaluation', 'residual_evaluation', 'preprocessor', 'total')},
    )
    return SimpleNamespace(ceres_summary=s)


def test_ba_device_reports_the_solver_that_ran():
    assert ba_device(summary('SPARSE_SCHUR'))['device'] == 'cuda'
    assert ba_device(summary('SPARSE_SCHUR', sparse='SUITE_SPARSE'))['device'] == 'cpu'
    assert ba_device(summary('DENSE_SCHUR'))['device'] == 'cuda'
    assert ba_device(summary('DENSE_SCHUR', dense='EIGEN'))['device'] == 'cpu'
    iterative = ba_device(summary('ITERATIVE_SCHUR'))
    assert iterative['device'] == 'cpu' and iterative['library'] == 'none'
    assert ba_device(summary('ITERATIVE_SCHUR', preconditioner='CLUSTER_JACOBI'))['library'] == 'CUDA_SPARSE'
