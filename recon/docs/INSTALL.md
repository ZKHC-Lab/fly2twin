# Installation and resource separation

2026-10-26

The package pins public gsplat 1.5.3. Its own strategy callback preserves the reference schedule: no opacity reset at step zero, then resets at positive multiples of `reset_every` before `refine_stop_iter`. Public 1.5.2 resets at zero; public 1.5.3 contains `== 0 & step > 0`, a chained comparison that never resets. The explicit callback avoids both differences and is regression-tested at steps 0, 3000, 6000 and 15000. A historical checkout's version string alone is insufficient to identify this behavior.

## CUDA toolkit

Install PyTorch/torchvision for the intended CUDA version, a matching CUDA compiler toolkit, a C++17 compiler, ninja, and fused-ssim. fused-ssim is not on PyPI: install it from its source repository before the `train` extra, `pip install --no-build-isolation git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac` (tested 2026-12-03: builds with CUDA 12.8 for compute capability 12.0 and gives the same SSIM as the copy the results were made with). A CUDA-capable PyTorch wheel alone does not provide `nvcc` and headers required for gsplat JIT compilation.

The tested machine used Python 3.10.20, PyTorch 2.7.1+cu128, CUDA toolkit 12.8 and architecture 12.0. These are tested settings, not universal hardware defaults. See [observed dependencies](../../requirements-lock/tested-environment.txt); this is not a complete offline binary lockfile.

For a conda toolkit whose headers live under `targets/x86_64-linux`, the environment must point `CUDA_HOME` to the **environment root**, not the target directory. Calling the target-directory nvcc symlink can break its relative lookup of the `cicc` compiler. Example, after activating the intended environment:

```bash
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CONDA_PREFIX/bin:$PATH"
export CPLUS_INCLUDE_PATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export C_INCLUDE_PATH="$CONDA_PREFIX/targets/x86_64-linux/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
export LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
nvcc --version
```

For a conventional system CUDA installation, use that toolkit's root instead. Do not mutate package modules to configure the host toolchain.

## Compile outside the GPU lock

Explicitly choose the GPU architecture; the example below is for SM 12.0 only. Disabling device visibility ensures the prebuild does not consume a GPU. Compilation is CPU/RAM work and must not block other users' GPU experiments.

```bash
export TORCH_EXTENSIONS_DIR="$PWD/.local/torch_extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
CUDA_VISIBLE_DEVICES='' TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 \
  python -c 'from gsplat.cuda._backend import _C; assert _C is not None'
```

On memory-constrained shared machines, wrap compilation with a memory limit (the local acceptance used a 16 GB systemd user scope). If JIT was interrupted after generating the ninja build, resume `ninja -C <extension-build-directory> -j 2` outside the GPU lock.

## GPU feature matching and bundle adjustment

`sfm.gpu` is on by default: the pose stage extracts and matches SIFT features on the GPU, asks Ceres for its GPU solvers in every bundle adjustment (BA) and resamples the undistorted frames on the GPU.

pycolmap is not among the package's dependencies (`pip install -e '.[core,train]'` does not install it), so that pip never pulls the CPU wheel over the CUDA build:

- **The tested setup** is pycolmap built from source as below (CUDA SIFT, BA on cuDSS). Install its wheel first, then the package.
- **SIFT on the GPU only**: `pip install pycolmap-cuda12==4.2.1` (PyPI). Its Ceres has no CUDA: the BA solves on the CPU, which the log and the pose report's `devices` and each round's `device` say.
- **CPU only** (no NVIDIA GPU; preparation, poses and fusion, no training): `pip install -e '.[core,colmap-cpu]'` and `sfm.gpu: false`, `extract.gpu: false`, `fusion.gpu: false` in the config.

`python tools/env/check_env.py` (in the research repository) reports which of these the environment can run.

### GPU bundle adjustment

Build Ceres and COLMAP from source into one prefix, then pycolmap against it. Tested 2026-12-03 with Ceres 70d6efc (master of 2026-10-15), COLMAP 4.2.1, CUDA 12.8 (conda-forge), cuDSS 1.0, SuiteSparse 7.10, GCC 14, for compute capability 12.0 (set yours):

```bash
conda create -p $PREFIX -c conda-forge python=3.10 pip numpy cmake ninja make pkg-config cxx-compiler c-compiler \
  eigen glog gflags suitesparse metis sqlite libboost-devel openimageio glew libgl-devel libglx-devel libopengl-devel \
  libegl-devel cuda-version=12.8 cuda-nvcc cuda-cudart-dev libcublas-dev libcusolver-dev libcusparse-dev libcurand-dev \
  'libcudss-dev>=1.0' scikit-build-core pybind11
conda activate $PREFIX && pip install pybind11-stubgen ruff   # pycolmap generates and formats its type stubs
git clone https://github.com/ceres-solver/ceres-solver && git -C ceres-solver checkout 70d6efc
git clone --branch 4.2.1 https://github.com/colmap/colmap
cmake -S ceres-solver -B build/ceres -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PREFIX \
  -DWITH_CUDA=ON -DWITH_CUDSS=ON -DWITH_SUITESPARSE=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF
grep -E 'SuiteSparse solvers|CUDA solvers|cudss' build/ceres/CMakeCache.txt build/ceres/*.log 2>/dev/null; cmake --build build/ceres && cmake --install build/ceres
grep -c 'define CERES_NO_CUDSS\|define CERES_NO_SUITESPARSE' $PREFIX/include/ceres/internal/config.h   # 0: both enabled
cmake -S colmap -B build/colmap -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PREFIX -DCMAKE_PREFIX_PATH=$PREFIX \
  -DCUDA_ENABLED=ON -DCASPAR_ENABLED=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGUI_ENABLED=OFF -DCGAL_ENABLED=OFF \
  -DONNX_ENABLED=OFF -DDOWNLOAD_ENABLED=OFF
cmake --build build/colmap && cmake --install build/colmap
cd colmap && CMAKE_ARGS="-DCMAKE_PREFIX_PATH=$PREFIX -DCMAKE_CUDA_ARCHITECTURES=120" pip wheel . --no-deps --no-build-isolation -w ../wheels
```

Ceres master leaves SuiteSparse off by default; without `-DWITH_SUITESPARSE=ON` its CPU sparse solver is Eigen's, slower than the CHOLMOD of the PyPI wheels. COLMAP's CMake needs OpenGL and GLEW even with the GUI off. The wheel links against the libraries in `$PREFIX/lib`: install it into an environment that has them on its library path, or copy them next to it under their own sonames (what auditwheel does; libssl and libcrypto must not resolve to an older copy already loaded by Python). Check with `recon run`'s pose report: every BA round's `device` is `cuda`.

## XFeat (bundle adjustment only)

`pose.refine: ba` matches features with [XFeat](https://github.com/verlab/accelerated_features) in addition to SIFT. XFeat is not a pip dependency: clone it, set `pose.xfeat_source` to the checkout (or put it on `PYTHONPATH` so that `modules.xfeat` imports), and point `pose.xfeat_weights` at its `weights/xfeat.pt`. Nothing is downloaded at run time; a missing module or checkpoint is an error.

```bash
git clone https://github.com/verlab/accelerated_features.git
export PYTHONPATH="$PWD/accelerated_features${PYTHONPATH:+:$PYTHONPATH}"
```

## Separate CPU and GPU phases

External poses (`pose.provider: external`, `pose.refine: none`) with cached depth support CPU-only preparation and fusion, including the phone protocol, when the GPU paths are turned off in the config (they are on by default and use the card):

```yaml
extract: {gpu: false}   # video input only
fusion: {gpu: false}
```

```bash
recon run --config my_scene.yaml --through fuse
```

Then use a nonblocking shared lock **only for actual GPU phases**, after higher-priority jobs have finished:

```bash
flock -n "$GPU_LOCK" recon run --config my_scene.yaml --only train
flock -n "$GPU_LOCK" recon run --config my_scene.yaml --only eval
recon run --config my_scene.yaml --only export
```

A busy nonblocking lock is not a training failure: do other CPU work and retry later, not a tight polling loop. New-image prior pose estimation includes XFeat GPU matching; fresh Omega inference also needs GPU access. The first release's combined `pose` stage does not expose separate SIFT/BA/XFeat CLI substages; schedule that fresh-input stage deliberately rather than assuming it is entirely CPU-only.

Before evaluation, explicitly install/download the licensed LPIPS/AlexNet weights into the standard torch cache. The evaluator fails rather than silently downloading them. Test-RGB camera fitting is evaluation-only and its results must be reported separately from fixed-camera scores.
