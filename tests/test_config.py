from pathlib import Path
import pytest
import yaml
from recon.config import init_point_limit, validate

BASE = dict(manifest='frames.json', output='out')


@pytest.mark.parametrize(
    'extra,message',
    [
        (dict(colour=1), r'unknown key colour \(the top level allows manifest, video'),
        (dict(train=dict(stepz=10)), r'unknown key train\.stepz \(train allows seed, resolution'),
        (dict(fusion=dict(revist=True)), r'unknown key fusion\.revist \(fusion allows max_points, init_max_points, revisit, gpu, scale_mode, init_block_size, init_block_overlap\)'),
        (
            dict(pose=dict(metric=dict(height_m=1.4))),
            r'unknown key pose\.metric\.height_m \(pose\.metric allows camera_height_m, speed_mps, time_based, position_track, up_from, luma_imu\)',
        ),
        (dict(fusion=True), r'fusion must be a mapping'),
    ],
)
def test_unknown_keys_are_rejected(extra, message):
    with pytest.raises(ValueError, match=message):
        validate(dict(BASE, **extra))


@pytest.mark.parametrize('limit', [True, None, 3, 5000001, 4.5, 'automatic'])
def test_invalid_init_limit(limit):
    with pytest.raises(ValueError, match='fusion.init_max_points'):
        validate(dict(BASE, fusion=dict(init_max_points=limit)))


def test_init_limit_defaults_and_overrides():
    assert init_point_limit({}) == 300000
    assert init_point_limit(dict(max_points=4500)) == 4500
    assert init_point_limit(dict(max_points=4500, init_max_points='auto')) == 'auto'
    assert init_point_limit(dict(init_max_points='1000000')) == 1000000
    assert init_point_limit(dict(init_max_points=5000000)) == 5000000


def test_spatial_initialization_requires_an_explicit_auto_budget_and_valid_halo():
    cfg = dict(BASE, pose=dict(provider='external'))
    opts = dict(init_max_points='auto', init_block_size=2)
    validate(dict(cfg, fusion=opts))
    for bad in [dict(init_block_size=2), dict(init_max_points='auto', init_block_overlap=0.01),
                *(dict(opts, init_block_size=v) for v in (False, 0, -1, float('inf'), '2')),
                *(dict(opts, init_block_overlap=v) for v in (True, None, -1, 1, float('nan')))]:
        with pytest.raises(ValueError, match='fusion.init_block'):
            validate(dict(cfg, fusion=bad))
    with pytest.raises(ValueError, match='train.init_cloud'):
        validate(dict(cfg, fusion=opts, train=dict(init_cloud='delivered')))


def test_known_keys_pass():
    validate(
        dict(
            BASE,
            dependency_revision='gsplat-1.5.3',
            fusion=dict(revisit=True),
            pose=dict(provider='colmap', metric=dict(camera_height_m=1.4)),
        )
    )


@pytest.mark.parametrize('key', ['first_window', 'new_frames', 'overlap'])
@pytest.mark.parametrize('value', [-1, True, False, 1.0, '2', None])
def test_depth_window_counts_are_integers(key, value):
    with pytest.raises(ValueError, match=f'depth.{key}'):
        validate(dict(BASE, depth={key: value}))


@pytest.mark.parametrize('key', ['first_window', 'new_frames'])
def test_depth_windows_must_advance(key):
    with pytest.raises(ValueError, match=f'depth.{key}'):
        validate(dict(BASE, depth={key: 0}))


def test_depth_overlap_is_not_a_stride():
    for overlap in [0, 10]:
        validate(dict(BASE, depth=dict(first_window=1, new_frames=1, overlap=overlap)))
    # Only the actual window layout can tell whether a vggt chain is broken.
    validate(dict(BASE, pose=dict(provider='vggt', metric=dict(speed_mps=1)), depth=dict(overlap=0)))


@pytest.mark.parametrize('path', sorted((Path(__file__).parents[1] / 'configs').glob('*.yaml')), ids=lambda p: p.name)
def test_presets_pass(path):
    cfg = yaml.safe_load(path.read_text())
    # drone_with_poses.yaml is merged with a scene's paths; it names no input or output itself.
    validate(dict(BASE, **cfg) if not cfg.get('video') else cfg)


@pytest.mark.parametrize(
    'sfm, message',
    [
        (dict(gpu='yes'), 'sfm.gpu must be true or false'),
        (dict(ba_iterations=[100, 25]), 'sfm.ba_iterations must be three'),
        (dict(ba_iterations=[100, 0, 25]), 'sfm.ba_iterations must be three'),
        (dict(ba_iterations=[100, True, 25]), 'sfm.ba_iterations must be three'),
    ],
)
def test_sfm_speed_settings_boundary(sfm, message):
    with pytest.raises(ValueError, match=message):
        validate(dict(manifest='m.json', output='out', sfm=sfm, pose=dict(provider='vggt', metric=dict(speed_mps=1.0))))
    validate(dict(manifest='m.json', output='out', sfm=dict(gpu=False, ba_iterations=[100, 25, 25]), pose=dict(provider='vggt', metric=dict(speed_mps=1.0))))


@pytest.mark.parametrize('value', [-1, True, 'auto'])
def test_gpu_cache_gb_is_a_size(value):
    with pytest.raises(ValueError, match='train.gpu_cache_gb'):
        validate(dict(manifest='m.json', output='out', train=dict(gpu_cache_gb=value)))
    validate(dict(manifest='m.json', output='out', train=dict(gpu_cache_gb=0)))


@pytest.mark.parametrize('key', ['checkpoint_every', 'debug_save_every'])
def test_model_save_intervals(key):
    for value in (-1, True, 0.5, '2000', None):
        with pytest.raises(ValueError, match='train.' + key):
            validate(dict(manifest='m.json', output='out', train={key: value}))
    for value in (0, 2000):
        validate(dict(manifest='m.json', output='out', train={key: value}))
