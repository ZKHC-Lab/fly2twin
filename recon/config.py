"""Configuration boundary for the staged reconstruction pipeline."""


def _keys(*names, **sections):
    return dict(dict.fromkeys(names), **sections)


# Every key the pipeline reads; INPUTS.md documents each one. A misspelt key would otherwise
# switch its feature off silently and still give the run a new fingerprint directory.
# None marks a value, a mapping marks a section with its own allowed keys.
KEYS = _keys(
    'manifest',
    'video',
    'delivery',
    'output',
    'exclude_frames',
    'protocol',
    'cameras',
    'body_poses',
    'body_from_camera',
    'time_offset_ms',
    'selection',
    'normalization_file',
    'normalization_cast_first',
    'threads',
    'dependency_revision',
    normalization=_keys('normalization_center', 'meters_per_unit', 'scene_scale'),
    extract=_keys(
        'target_frames',
        'min_frames',
        'long_edge',
        'scan_width',
        'quality',
        'hdr',
        'train_subset',
        'sfm_multiple',
        'motion_step',
        'max_frames',
        'gpu',
    ),
    sfm=_keys(
        'camera_model',
        'focal_factor',
        'overlap',
        'loop_keyframes',
        'loop_max_pairs',
        'loop_min_gap',
        'max_features',
        'peak_threshold',
        'min_model_size',
        'min_registration_rate',
        'threads',
        'gpu',
        'ba_iterations',
    ),
    pose=_keys(
        'provider',
        'refine',
        'units',
        'position_sigma_m',
        'rotation_sigma_deg',
        'ba_chunk_frames',
        'ba_chunk_overlap',
        'ba_chunk_by',
        'xfeat_source',
        'xfeat_weights',
        'batch_size',
        'ransac_threads',
        metric=_keys('camera_height_m', 'speed_mps', 'up_from'),
    ),
    keyframes=_keys('enabled', 'translation_m', 'rotation_deg', 'max_gap_s', 'trim_static'),
    split=_keys('mode', 'exclude_blur'),
    depth=_keys('weights', 'cache', 'omega_source', 'resolution', 'first_window', 'new_frames', 'overlap'),
    fusion=_keys('max_points', 'init_max_points', 'revisit', 'gpu', 'scale_mode'),
    train=_keys(
        'seed',
        'resolution',
        'steps',
        'exact_steps',
        'scale_densification',
        'schedule_rounding',
        'sh_interval',
        'reset_at_zero',
        'discard_initial_permutation',
        'depth_lambda',
        'depth_loss',
        'aniso_lambda',
        'pose_opt',
        'pose_lr',
        'pose_reg',
        'max_width',
        'image_cache_frames',
        'loader_workers',
        'gpu_cache_gb',
        'init_cloud',
        'max_gaussians',
        'checkpoint_every',
    ),
    eval=_keys('alignment_steps', 'aligned_width', 'omega_dir', 'route_manifest'),
    export=_keys('reference_drone', 'name', 'subtitle'),
)


# The fusion and its checks are written in metres (0.3-4 m depth range, 1.5 m neighbour radius, 2 cm voxels, revisit
# gates): in an arbitrary unit the delivered cloud depends on that unit.
UNITLESS = (
    'pose.provider {provider} gives poses in an arbitrary unit and the fusion works in metres: '
    'set pose.metric.camera_height_m or pose.metric.speed_mps (an assumed scale)'
)


def unknown_keys(cfg, allowed=KEYS, prefix=''):
    errors = []
    where = prefix[:-1] or 'the top level'
    for key, value in cfg.items():
        if key not in allowed:
            errors.append(f'unknown key {prefix}{key} ({where} allows {", ".join(allowed)})')
        elif allowed[key] is not None:
            if isinstance(value, dict):
                errors += unknown_keys(value, allowed[key], f'{prefix}{key}.')
            else:
                errors.append(f'{prefix}{key} must be a mapping')
    return errors


def window_errors(depth):
    errors = []
    for key in ('first_window', 'new_frames', 'overlap'):
        if key not in depth:
            continue
        value = depth[key]
        minimum = 0 if key == 'overlap' else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            errors.append(f'depth.{key} must be an integer >= {minimum}')
    return errors


def validate(cfg):
    errors = unknown_keys(cfg)
    if errors:
        raise ValueError('Invalid reconstruction configuration: ' + '; '.join(errors))
    errors.extend(window_errors(cfg.get('depth', {})))
    pose = cfg.get('pose', {})
    if sum(bool(cfg.get(k)) for k in ('manifest', 'video', 'delivery')) != 1:
        errors.append('provide exactly one of manifest, video or delivery')
    if not cfg.get('output'):
        errors.append('output is required')
    if cfg.get('protocol', 'drone') not in ('drone', 'phone'):
        errors.append('protocol must be drone or phone')
    steps = cfg.get('eval', {}).get('alignment_steps', 200)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        errors.append('eval.alignment_steps must be a non-negative integer (0 disables fitting)')
    provider = pose.get('provider', 'external' if cfg.get('cameras') or cfg.get('body_poses') else 'colmap')
    route = cfg.get('eval', {}).get('route_manifest')
    if route is not None:
        if not isinstance(route, str) or not route.strip():
            errors.append('eval.route_manifest must be a nonempty path')
        if (not cfg.get('manifest') or cfg.get('protocol', 'drone') != 'drone'
                or pose.get('provider') != 'external' or pose.get('units', 'meters') != 'meters'):
            errors.append('eval.route_manifest requires drone protocol, manifest input and explicit metric external poses')
        if cfg.get('depth', {}).get('cache'):
            errors.append('eval.route_manifest needs fresh depth; a cache may have seen the evaluation images')
    if provider not in ('external', 'colmap', 'vggt'):
        errors.append('pose.provider must be external, colmap or vggt')
    if pose.get('refine', 'none') not in ('none', 'ba'):
        errors.append('pose.refine must be none or ba')
    if 'units' in pose and (
        pose.get('provider', 'external') != 'external' or pose['units'] not in ('meters', 'arbitrary')
    ):
        errors.append('pose.units is meters or arbitrary and only applies to external poses')
    sfm = cfg.get('sfm', {})
    if not isinstance(sfm.get('gpu', False), bool):
        errors.append('sfm.gpu must be true or false')
    rounds = sfm.get('ba_iterations', [100, 100, 100])
    if not (isinstance(rounds, list) and len(rounds) == 3 and all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in rounds)):
        errors.append('sfm.ba_iterations must be three positive whole numbers (one per BA round)')
    rate = cfg.get('sfm', {}).get('min_registration_rate', 0.99)
    if isinstance(rate, bool) or not isinstance(rate, (float, int)) or not 0 < rate <= 1:
        errors.append('sfm.min_registration_rate must be in (0, 1]')
    turn = pose.get('rotation_sigma_deg')
    if turn is not None and (isinstance(turn, bool) or not isinstance(turn, (float, int)) or turn <= 0):
        errors.append('pose.rotation_sigma_deg must be positive (omit it to leave rotations free)')
    size, overlap = pose.get('ba_chunk_frames'), pose.get('ba_chunk_overlap')
    whole = lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0
    if size is not None and not whole(size):
        errors.append('pose.ba_chunk_frames must be a positive whole number (omit it to solve all frames in one BA)')
    if overlap is not None and not (whole(overlap) and whole(size) and size >= 2 * overlap + 2):
        errors.append('pose.ba_chunk_overlap must be a positive whole number with pose.ba_chunk_frames at least 2 * overlap + 2')
    if pose.get('ba_chunk_by', 'graph') not in ('time', 'graph'):
        errors.append('pose.ba_chunk_by must be time or graph')
    if cfg.get('train', {}).get('depth_loss', 'log') not in ('log', 'pearson'):
        errors.append('train.depth_loss must be log or pearson')
    if not isinstance(cfg.get('fusion', {}).get('gpu', True), bool):
        errors.append('fusion.gpu must be true or false')
    if cfg.get('fusion', {}).get('scale_mode', 'window') not in ('window', 'frame'):
        errors.append('fusion.scale_mode must be window or frame')
    cache = cfg.get('train', {}).get('gpu_cache_gb')
    if cache is not None and (isinstance(cache, bool) or not isinstance(cache, (int, float)) or not 0 <= cache < float('inf')):
        errors.append('train.gpu_cache_gb must be a finite number of GB, at least 0 (unset: 40% of the card less 4 GB)')
    every = cfg.get('train', {}).get('checkpoint_every', 10000)
    if isinstance(every, bool) or not isinstance(every, int) or every < 0:
        errors.append('train.checkpoint_every must be a whole number of steps (0: no checkpoints)')
    if cfg.get('train', {}).get('init_cloud', 'footprint') not in ('footprint', 'delivered'):
        errors.append('train.init_cloud must be footprint or delivered')
    budget = cfg.get('train', {}).get('max_gaussians')
    if budget is not None and (not whole(budget) or budget < 4):
        errors.append('train.max_gaussians must be an integer >= 4 or omitted for unrestricted growth')
    speed = pose.get('metric', {}).get('speed_mps')
    if speed is not None and (isinstance(speed, bool) or not isinstance(speed, (float, int)) or speed <= 0):
        errors.append('pose.metric.speed_mps must be positive')
    if speed is not None and pose.get('metric', {}).get('camera_height_m') is not None:
        errors.append('pose.metric takes camera_height_m or speed_mps, not both')
    height = pose.get('metric', {}).get('camera_height_m')
    if height is not None and (not isinstance(height, (float, int)) or height <= 0):
        errors.append('pose.metric.camera_height_m must be positive')
    if 'up_from' in pose.get('metric', {}):
        up_from = pose['metric']['up_from']
        if up_from not in ('walk', 'images'):
            errors.append('pose.metric.up_from must be walk or images')
        elif speed is None:
            errors.append('pose.metric.up_from goes with speed_mps (camera_height_m takes up from the floor plane)')
        elif (provider == 'external' or cfg.get('delivery')) and pose.get('units', 'meters') != 'arbitrary':
            # Poses in metres keep their own up; a provider only known after preparation is checked in the pose stage.
            errors.append('pose.metric.up_from sets the up direction of poses without a unit; these are in metres')
    # Without a provider the pose stage takes poses from the input when it has them (manifest c2w, a delivery);
    # only a video certainly has none. pipeline.pose repeats the check once it knows.
    unitless = pose.get('provider') in ('colmap', 'vggt') or (provider == 'external' and pose.get('units') == 'arbitrary')
    if (unitless or (not pose.get('provider') and cfg.get('video'))) and height is None and speed is None:
        errors.append(UNITLESS.format(provider=provider))
    if errors:
        raise ValueError('Invalid reconstruction configuration: ' + '; '.join(errors))
