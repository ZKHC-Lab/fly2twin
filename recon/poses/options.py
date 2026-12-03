# SPDX-License-Identifier: Apache-2.0
import numpy as np


def pipeline_options():
    import pycolmap as pc

    options = pc.IncrementalPipelineOptions()
    options.num_threads = options.mapper.num_threads = 4
    options.ba_refine_focal_length = False
    options.ba_refine_principal_point = False
    options.ba_refine_extra_params = False
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_refine_extra_params = False
    options.mapper.filter_min_tri_angle = 1.5
    return options


def ba_options(gpu=True):
    """BA options; `gpu` asks Ceres for its GPU solvers (dense on cuSOLVER, sparse on cuDSS) for every problem size
    (COLMAP's default keeps problems under 50 images on the CPU). A pycolmap whose Ceres was built without CUDA logs
    that and solves on the CPU; `ba_device` of the summary says which ran."""
    import pycolmap as pc

    options = pc.BundleAdjustmentOptions()
    options.ceres.use_gpu = bool(gpu)
    if gpu:
        options.ceres.min_num_images_gpu_solver = 1
    options.refine_focal_length = False
    options.refine_principal_point = False
    options.refine_extra_params = False
    options.ceres.solver_options.num_threads = 4
    options.ceres.solver_options.max_num_iterations = 100
    return options


def known_model(data, path):
    import pycolmap as pc

    if not path.is_file():
        raise FileNotFoundError(path)
    rec = pc.Reconstruction()
    lookup = {name: i for i, name in enumerate(data['image_names'])}
    with pc.Database.open(path) as db:
        for cam in db.read_all_cameras():
            rec.add_camera_with_trivial_rig(cam)
        for image in db.read_all_images():
            i = lookup[image.name]
            new = pc.Image(
                name=image.name,
                image_id=image.image_id,
                camera_id=image.camera_id,
                keypoints=db.read_keypoints(image.image_id)[:, :2],
            )
            rec.add_image_with_trivial_frame(new, pc.Rigid3d(np.linalg.inv(data['c2w_L'][i])[:3]))
    return rec


DENSE = ('DENSE_SCHUR', 'DENSE_QR', 'DENSE_NORMAL_CHOLESKY')


def ba_device(summary):
    """Linear solver, linear algebra library and device of a finished BA, from what Ceres reports it used.

    Ceres solves on the GPU with a dense solver on CUDA, or SPARSE_SCHUR / SPARSE_NORMAL_CHOLESKY / CGNR on CUDA_SPARSE;
    ITERATIVE_SCHUR runs its iterations on the CPU (with CLUSTER_* preconditioners only their factorisation goes to
    cuDSS). Only the linear solver moves: residuals and Jacobians are evaluated on the CPU in any case, so `seconds`
    splits the solve into linear solver, Jacobian and residual evaluation. Another backend (COLMAP's Caspar) has no
    Ceres summary and runs on the GPU.
    """
    s = getattr(summary, 'ceres_summary', None)
    if s is None:
        return dict(backend=type(summary).__name__, device='cuda')
    name = lambda v: str(v).split('.')[-1]
    solver = name(s.linear_solver_type_used)
    if solver in DENSE:
        library = name(s.dense_linear_algebra_library_type)
        gpu = library == 'CUDA'
    elif solver == 'ITERATIVE_SCHUR':
        # Conjugate gradients on the CPU; a sparse library is only used by the CLUSTER_* preconditioners.
        preconditioner = name(s.preconditioner_type_used)
        library = name(s.sparse_linear_algebra_library_type) if preconditioner.startswith('CLUSTER') else 'none'
        gpu = False
    else:
        library = name(s.sparse_linear_algebra_library_type)
        gpu = library == 'CUDA_SPARSE'
    seconds = {
        k: round(getattr(s, f'{k}_time_in_seconds'), 1)
        for k in ('linear_solver', 'jacobian_evaluation', 'residual_evaluation', 'preprocessor', 'total')
    }
    return dict(linear_solver=solver, library=library, device='cuda' if gpu else 'cpu', seconds=seconds)
