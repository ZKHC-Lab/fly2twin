# SPDX-License-Identifier: Apache-2.0
"""Gaussian training loop: float32 cameras, shuffled epochs, optional camera fitting."""

from dataclasses import asdict
from functools import lru_cache
import json
import os
import time
import random
import resource
import numpy as np
import torch
import torch.nn.functional as F
import gsplat
from .strategy import BaselineStrategy
from fused_ssim import fused_ssim
from .render import initialize, parameters, render
from .losses import DEPTH_LOSSES, anisotropy
from .schedule import schedule
from recon.io.common import ahead, dump


def memory_stats():
    return dict(
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        peak_cpu_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )


CHECKPOINT = 'checkpoint.pt'


def save_checkpoint(path, state):
    """Write in one step: a checkpoint on disk is always whole."""
    temporary = path.with_name(path.name + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def same_config(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def train(data, out, folder, image, settings):
    budget = settings.get('max_gaussians')
    if budget is not None and len(data['points']) > budget:
        raise ValueError(f"train.max_gaussians={budget} is below the initial cloud size {len(data['points'])}; "
                         'raise the budget or explicitly lower the fusion initialisation cap')
    seed = int(settings.get("seed", 42))
    plan = schedule(
        len(data["train_indices"]),
        settings.get("steps"),
        **{
            k: settings[k]
            for k in ('exact_steps', 'scale_densification', 'schedule_rounding', 'sh_interval')
            if k in settings
        },
    )
    steps = plan["steps"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import cv2

    train_ids, w, h = data['train_indices'], data['width'], data['height']
    workers = int(settings.get('loader_workers', 4))
    # Frames and depth priors stay on the GPU after their first use, up to `gpu_cache_gb` (default 40% of the card less
    # 4 GB for the training itself: 34 GB on a 96 GB card, nothing on an 8 GB one): later epochs then read no file and
    # decode nothing on the CPU. The values are the loader's own (decoded and resized there), only their place moves.
    # A runtime choice, recorded in train_stats.json and left out of the configuration a checkpoint must match.
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30
    cache_gb = float(settings['gpu_cache_gb']) if settings.get('gpu_cache_gb') is not None else max(0.0, 0.4 * total - 4)
    depth_lambda = float(settings.get('depth_lambda', 0.1))
    depth_form = settings.get('depth_loss', 'log')
    depth_term = DEPTH_LOSSES[depth_form]
    if depth_lambda:
        with np.load(folder / 'frames.npz', allow_pickle=False) as z:
            if not np.array_equal(z['frame_ids'], data['frame_ids']):
                raise ValueError(f'Prior frame order mismatch: {folder}')
        depths = np.load(folder / 'depth_m.npy', mmap_mode='r', allow_pickle=False)
        good = np.load(folder / 'good.npy', mmap_mode='r', allow_pickle=False)
        native = tuple(settings.get('depth_shape', [288, 512]))
        if depths.shape != (len(data['frame_ids']), *native) or good.shape != depths.shape or good.dtype != np.bool_:
            raise ValueError(f'Expected native {native} depth_m and boolean good cache: {folder}')

    @lru_cache(maxsize=32)
    def prior(index):
        d = cv2.resize(depths[index], (w, h), interpolation=cv2.INTER_LINEAR)
        m = cv2.resize(good[index].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        # No depth range: a range in metres drops whole frames when the scale of the poses is only assumed.
        m &= np.isfinite(d) & (d > 0)
        return d, m

    splats, optimizers = initialize(data['points'], data['colors'], data['scene_scale'])
    camera = None
    if settings.get('pose_opt', False):
        from .camera import CameraResidual

        camera = CameraResidual(len(train_ids)).cuda()
        camera_optimizer = torch.optim.Adam(camera.parameters(), lr=float(settings.get('pose_lr', 1e-5)))
    strategy = BaselineStrategy(**plan["strategy"], reset_at_zero=settings.get('reset_at_zero', False), max_gaussians=budget)
    strategy.check_sanity(splats, optimizers)
    state = strategy.initialize_state(scene_scale=data['scene_scale'])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers['means'], gamma=0.01 ** (1 / steps))
    config = dict(
        group=data['group'],
        camera_group=data['camera_group'],
        steps=steps,
        seed=seed,
        resolution=[w, h],
        sh_degree=3,
        sh_degree_interval=plan["sh_interval"],
        packed=False,
        pose_opt=camera is not None,
        appearance='none',
        background='black',
        depth_source='Omega' if depth_lambda else 'none',
        rgb_loss='0.8 L1 + 0.2 (1-fused_ssim padding=valid)',
        depth_lambda=depth_lambda,
        aniso_lambda=settings.get("aniso_lambda", 0.1),
        depth_loss=dict(
            pearson='1-Pearson(1/expected_optical_z_m,1/prior_depth_m), per frame',
            log='mean |log(expected_optical_z_m) - log(prior_depth_m)|, per frame',
            surface='log depth + near-side hinge at 0.9 + 0.5 log slope L1 within 1.03 depth ratio',
        )[depth_form],
        prior_resize='native scaled depth bilinear; good nearest; finite positive depth',
        scene_scale=data['scene_scale'],
        normalization_center=data['center'],
        meters_per_unit=data['meters_per_unit'],
        strategy=asdict(strategy),
        gsplat_version=gsplat.__version__,
        torch_version=torch.__version__,
        cpu_image_cache_frames=int(data.get('image_cache_frames', 32)),
        cpu_prior_cache_frames=32,
        loader_workers=workers,
    )
    config['training_settings'] = {k: v for k, v in settings.items() if k != 'gpu_cache_gb'}
    if budget is None:
        config['strategy'].pop('max_gaussians')  # preserve the previous checkpoint configuration
    if not depth_lambda:
        config.update(depth_loss=None, prior_resize=None, cpu_prior_cache_frames=0)
    if data.get('arbitrary_scale', False):
        config['coordinate_units'] = 'arbitrary SfM units'
        config['sfm_units_per_normalized_unit'] = data['meters_per_unit']
    dump(out / 'config.json', config)
    order_rng = np.random.default_rng(seed)
    if settings.get('discard_initial_permutation', False):
        order_rng.permutation(len(train_ids))
    # Every `checkpoint_every` steps the whole training state goes to checkpoint.pt (one file, replaced each time,
    # deleted when training ends). A train stage that stopped with one in its folder continues from it.
    every = int(settings.get('checkpoint_every', 10000))
    debug_every = int(settings.get('debug_save_every', 0))
    visits, counts, first, before = np.zeros(len(train_ids), np.int64), {}, 0, 0.0
    if (out / CHECKPOINT).is_file():
        saved = torch.load(out / CHECKPOINT, map_location='cpu', weights_only=False)
        if not same_config(saved['config'], config):
            raise ValueError(f'{out / CHECKPOINT} was written by another training configuration')
        splats, optimizers = parameters(saved['splats'], data['scene_scale'])
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers['means'], gamma=0.01 ** (1 / steps))
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(saved['optimizers'][name])
        scheduler.load_state_dict(saved['scheduler'])
        strategy.check_sanity(splats, optimizers)
        state = {k: v.cuda() if torch.is_tensor(v) else v for k, v in saved['strategy_state'].items()}
        if camera is not None:
            camera.load_state_dict(saved['camera'])
            camera_optimizer.load_state_dict(saved['camera_optimizer'])
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        order_rng.bit_generator.state = saved['order_rng']
        visits, counts, first, before = saved['visits'], saved['counts'], saved['step'], saved['seconds']
        print(json.dumps(dict(resumed_from_step=first, checkpoint=str(out / CHECKPOINT))), flush=True)
    epoch_rng = {}  # the state of order_rng before each epoch's permutation was drawn

    def sequence():
        order = None
        for step in range(first, steps):
            epoch, place = divmod(step, len(train_ids))
            if order is None or place == 0:
                epoch_rng[epoch] = order_rng.bit_generator.state
                order = order_rng.permutation(len(train_ids))
            local = int(order[place])
            yield local, int(train_ids[local])

    cached, cached_bytes = {}, 0  # frame -> (rgb uint8, prior depth, prior mask, pixels) on the GPU

    def inputs(item):
        # Everything a step reads from disk; runs in the loader threads, in the order of sequence().
        local, index = item
        frame = int(data['frame_ids'][index])
        if frame in cached:  # filled by the training loop only; a frame is never removed
            return local, index, frame, None, None, None, None
        rgb = image(frame, w, h)
        d, mask = prior(index) if depth_lambda else (None, None)
        return local, index, frame, rgb, d, mask, int(mask.sum()) if depth_lambda else 0

    def save_model(path, completed, cpu_splats):
        stats = dict(
            gpu_cache_gb=round(cache_gb, 1),
            gpu_cached_frames=len(cached),
            gpu_cached_gib=round(cached_bytes / 2**30, 2),
            completed_steps=completed,
            train_seconds=time.perf_counter() - start,
            final_gaussians=len(splats['means']),
            train_frames=len(train_ids),
            test_frames=len(data['test_indices']),
            min_frame_visits=int(visits.min()),
            max_frame_visits=int(visits.max()),
            **memory_stats(),
        )
        if first:
            stats['resumed_from_step'] = first
        pose_state = None if camera is None else dict(values=camera.values.detach().cpu(), frame_ids=data['frame_ids'][train_ids])
        save_checkpoint(path, dict(splats=cpu_splats, pose=pose_state, affine=None, config=config, stats=stats))
        return stats

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter() - before
    for step, (local, index, frame, rgb, d, mask, pixels) in enumerate(ahead(sequence(), inputs, workers), first):
        if frame in cached:
            target, prior_d, mask, pixels = cached[frame]
        else:
            target = torch.from_numpy(rgb).cuda()
            used = depth_lambda and pixels >= 2  # the depth term reads the prior: only then is it uploaded
            prior_d, mask = (torch.from_numpy(d).cuda(), torch.from_numpy(mask).cuda()) if used else (None, None)
            size = sum(t.numel() * t.element_size() for t in (target, prior_d, mask) if t is not None)
            if cached_bytes + size <= cache_gb * 2**30:
                cached[frame], cached_bytes = (target, prior_d, mask, pixels), cached_bytes + size
        target = target.float()[None] / 255
        if depth_lambda:
            counts[frame] = pixels
        pose = data['c2w'][index : index + 1]
        if camera is not None:
            pose = camera(pose, [local])
        prediction, _, info = render(
            splats,
            pose,
            data['K'][index : index + 1],
            w,
            h,
            degree=min(step // plan["sh_interval"], 3),
            depth=bool(depth_lambda),
        )
        strategy.step_pre_backward(splats, optimizers, state, step, info)
        rgb = prediction[..., :3]
        rgb_loss = torch.lerp(
            F.l1_loss(rgb, target),
            1 - fused_ssim(rgb.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2), padding='valid'),
            0.2,
        )
        depth_loss = rgb_loss.new_zeros(())
        if depth_lambda and pixels >= 2:
            rendered = prediction[0, ..., 3] * data['meters_per_unit']
            depth_loss = depth_term(rendered, prior_d, mask)
        aniso_loss = anisotropy(splats["scales"])
        loss = rgb_loss + depth_lambda * depth_loss + settings.get("aniso_lambda", 0.1) * aniso_loss
        if camera is not None:
            loss = loss + float(settings.get('pose_reg', 1e-6)) * camera.values[local].square().sum()
        loss.backward()
        if camera is not None:
            camera_optimizer.step()
            camera_optimizer.zero_grad(set_to_none=True)
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        strategy.step_post_backward(splats, optimizers, state, step, info, packed=False)
        visits[local] += 1
        if (step + 1) % 250 == 0:
            torch.cuda.synchronize()
            row = dict(
                step=step + 1,
                loss=float(loss.detach()),
                rgb_loss=float(rgb_loss.detach()),
                depth_loss=float(depth_loss.detach()),
                gaussians=len(splats['means']),
                seconds=time.perf_counter() - start,
                **memory_stats(),
            )
            dump(out / 'progress.json', row)
            print(json.dumps(row), flush=True)
        completed = step + 1
        resume_due = every and completed % every == 0 and completed < steps
        debug_due = debug_every and completed % debug_every == 0 and completed < steps
        if resume_due or debug_due:
            cpu_splats = {k: v.detach().cpu() for k, v in splats.items()}
        if debug_due:
            (out / 'debug').mkdir(exist_ok=True)
            save_model(out / 'debug' / f'step_{completed:06d}.pt', completed, cpu_splats)
        if resume_due:
            # The loader draws the order ahead of training: keep the generator state of the next step's epoch.
            following = (step + 1) // len(train_ids)
            save_checkpoint(out / CHECKPOINT, dict(
                step=step + 1,
                seconds=time.perf_counter() - start,
                config=config,
                splats=cpu_splats,
                optimizers={k: o.state_dict() for k, o in optimizers.items()},
                scheduler=scheduler.state_dict(),
                strategy_state={k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in state.items()},
                camera=None if camera is None else camera.state_dict(),
                camera_optimizer=None if camera is None else camera_optimizer.state_dict(),
                python_rng=random.getstate(),
                numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
                order_rng=epoch_rng.get(following, order_rng.bit_generator.state),
                visits=visits.copy(),
                counts=dict(counts),
            ))
        if resume_due or debug_due:
            del cpu_splats
    torch.cuda.synchronize()
    stats = save_model(out / 'final.pt', steps, {k: v.detach().cpu() for k, v in splats.items()})
    dump(out / 'train_stats.json', stats)
    dump(out / 'prior_pixels.json', counts)
    if camera is not None:
        with torch.no_grad():
            optimized = camera(data['c2w'][train_ids], slice(None)).cpu().numpy()
        optimized[:, :3, 3] = optimized[:, :3, 3] * data['meters_per_unit'] + np.asarray(data['center'])
        np.savez(out / 'optimized_poses.npz', frame_ids=data['frame_ids'][train_ids], c2w=optimized)
    np.savez(out / 'train_visits.npz', frame_ids=data['frame_ids'][train_ids], visits=visits)
    for name in (CHECKPOINT, CHECKPOINT + '.tmp'):
        (out / name).unlink(missing_ok=True)
