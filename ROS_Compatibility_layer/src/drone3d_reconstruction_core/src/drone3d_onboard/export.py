"""Export a retained frame_pose session without ROS or a running master."""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
from .common import dump, digest
from recon_core.ply import write_ply
from .session import frame_depth_scale, fuse_session


def missing_windows(delivered, journal=None):
    """Windows of the session that are not in the package: ([{window_index, reason}], what was checked).

    Window numbers count every window the session captured, failed ones included, so a number below the last
    delivered window without a formal record failed or was discarded. Windows after the last delivered one are
    only known from the session journal (``journal_root/<sid>.jsonl``), which also gives the reasons
    and, for unfinished captures discarded at STOP, the number of new frames confirmed by feedback.
    """
    delivered = {int(i) for i in delivered}
    seen = set(range(max(delivered) + 1)) if delivered else set()
    details = {}
    checked = 'gaps between delivered windows only (run without the session journal)'
    if journal is not None:
        checked = 'session journal'
        # A journal cut short by a power loss can end inside a character.
        for line in Path(journal).read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and isinstance(event.get('window_index'), int):
                seen.add(event['window_index'])
                if event.get('reason'):
                    detail = dict(reason=str(event['reason']))
                    count = event.get('capture_feedback_frames')
                    if event.get('event') == 'window_capture_cancelled' and type(count) is int and count > 0:
                        detail['capture_feedback_frames'] = count
                    details[event['window_index']] = detail
    fallback = dict(reason='no formal record: failed, discarded at STOP, or its record is invalid')
    return [dict(window_index=i, **details.get(i, fallback))
            for i in sorted(seen - delivered)], checked


def export_session(records_root, session_id, destination, capture_profile, max_points=0, revisit=True,
                   journal_root=None):
    import cv2
    import yaml
    from drone3d_reconstruction_core.continuous_web import _formal_records_for
    from drone3d_reconstruction_core.g4.backend_process import output_root
    from drone3d_reconstruction_core.storage_retention import write_export_marker
    from drone3d_reconstruction_core._common import sha256_file
    # 0 (default): the delivered cloud keeps every 2 cm voxel; N >= 4 enlarges the voxel until at most N points.
    if max_points != 0 and max_points < 4:
        raise ValueError('Delivery fusion max_points must be 0 (every 2 cm voxel) or at least 4')
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Refusing to overwrite delivery: ' + str(destination))
    root = output_root(records_root, session_id)
    profile = json.loads((root/'backend_profile.json').read_text())
    offset_ms = profile.get('frame_pose', {}).get('pose_time_offset_ms')
    if offset_ms is None or profile.get('frame_pose', {}).get('pose_time_offset_stage') != 'capture':
        raise ValueError('Delivery requires the pose time offset to be applied at capture')
    capture = yaml.safe_load(Path(capture_profile).read_text())
    records = _formal_records_for(session_id, Path(records_root))
    journal = None if journal_root is None else Path(journal_root)/(session_id + '.jsonl')
    if journal is not None and not journal.is_file():
        raise FileNotFoundError('Session journal not found: ' + str(journal))
    # A package that verifies is not a flight without gaps: list what is missing.
    missing, missing_checked = missing_windows([r['window_index'] for r in records], journal)
    # The formal windows this package is built from; automatic retention compares them with
    # the session's records before deleting anything (a later window was never delivered).
    exported_windows = {int(r['window_index']): sha256_file(Path(records_root)/session_id/('window-%04d' % int(r['window_index']))/'provenance.json')
                        for r in records}
    _refuse_destination_inside_source(destination, records_root, session_id, root, records)
    # Every directory this export creates, deepest first; their entries in their parents must
    # reach the disk too, or a power cut can lose the whole package after the source is deleted.
    created = [destination] + [p for p in destination.absolute().parents if not p.exists()]
    created = [p for p in created if not p.exists()]
    destination.mkdir(parents=True)
    # manifest is the completion marker; failures never publish a valid package.
    xyz, rgb, fusion, rows, windows = fuse_session(records, destination/'cache', max_points, revisit=revisit)
    (destination/'keyframes').mkdir()
    (destination/'windows').mkdir()
    # One fixed camera: a frame whose CameraInfo was not associated at capture uses the shared one.
    known = [r['camera_info'] for r in rows if r['camera_info'] is not None]
    if not known:
        raise ValueError('Session has no CameraInfo')
    shared = known[0]
    if any(any(c.get(k) != shared.get(k) for k in ('K', 'D', 'width', 'height')) for c in known):
        raise ValueError('CameraInfo changes within the session; a delivery assumes one fixed camera')
    frames, poses, Ks, stamps, blur = [], [], [], [], []
    camera_infos, filled = [], []
    for i, row in enumerate(rows):
        image = cv2.imread(row['image_path'])
        if image is None:
            raise ValueError('Cannot decode full-resolution snapshot RGB')
        if image.shape[:2] != (shared['height'], shared['width']):
            raise ValueError('Snapshot RGB is not at CameraInfo resolution (model thumbnail?)')
        name = 'keyframes/%06d.jpg' % i
        if not cv2.imwrite(str(destination/name), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(name)
        ci = row['camera_info']
        if ci is None:
            ci = shared
            filled.append(row['frame_id'])
        camera_infos.append(ci)
        K = np.array(ci['K'], dtype=float).reshape(3, 3)
        poses.append(row['c2w']); Ks.append(K); stamps.append(row['timestamp_ns'])
        gray = cv2.cvtColor(cv2.resize(image, (640, 360)), cv2.COLOR_BGR2GRAY)
        blur.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        frames.append(dict(frame_id=i, source_frame_id=row['frame_id'], timestamp_ns=row['timestamp_ns'], path=name))
    ext = windows[0]['source']['body_from_camera']
    for win in windows:
        e = win['source']['body_from_camera']
        if e is None or not np.allclose(e['translation'], ext['translation'], atol=2e-6, rtol=0) or not np.allclose(e['rotation'], ext['rotation'], atol=2e-6, rtol=0):
            raise ValueError('Body-from-camera extrinsic changes within the session')
    np.savez(destination/'poses.npz', frame_ids=np.arange(len(rows)), timestamp_ns=np.array(stamps, np.int64),
        c2w=np.array(poses), K=np.array(Ks), blur=np.array(blur),
        **({'revisit_log_scale': np.array([r['revisit_log_scale'] for r in rows])} if revisit else {}))
    window_list = []
    for win in windows:
        name = 'windows/%06d.npz' % win['window_id']
        frame_scale = [frame_depth_scale(win['alignment'], k) for k in range(len(win['source']['frame_ids']))]
        if revisit:   # owned frames carry the correction, like cache/depth_m.npy; shared frames keep the solved scale
            for row, k in win['selected']:
                frame_scale[k] *= float(np.exp(rows[row]['revisit_log_scale']))
        with np.load(win['source']['prediction_uri'], allow_pickle=False) as f:
            np.savez_compressed(destination/name, depth=f['depth'], confidence=f['depth_conf'],
                depth_scale=win['alignment']['depth_scale'], frame_depth_scale=np.array(frame_scale, float),
                K=win['alignment']['intrinsics'],
                frame_ids=np.array(win['source']['frame_ids']), timestamp_ns=win['source']['timestamps_ns'],
                owned_indices=win['alignment']['merge_frame_indices'])
        window_list.append(dict(window_id=win['window_id'], path=name, depth_scale=win['alignment']['depth_scale']))
    write_ply(destination/'cloud.ply', xyz, rgb)
    files = sorted(p for p in destination.rglob('*') if p.is_file())
    manifest = dict(schema_version=1, session_id=session_id, units='meters', world_up='+Z',
        pose_convention='camera_to_world', pose_source='LIO frame_pose revision', pose_time_offset_ms=offset_ms,
        body_from_camera=ext, resolution=[shared['width'], shared['height']], jpeg_quality=95, camera_info=camera_infos,
        camera_info_shared_for_frames=filled,
        capture_profile=capture, backend_profile=profile, frames=frames, windows=window_list, fusion=fusion,
        windows_missing=missing, windows_missing_checked_against=missing_checked,
        pose_time_offset_stage='capture', backend_additional_offset_ms=0,
        pose_offset_policy='Deduplicated dense LIO interpolation at RGB + pose_time_offset_ms; frames without a bracketing pose are not exported',
        hashes={str(p.relative_to(destination)):digest(p) for p in files})
    # Published last and in one step: a package with manifest.json is whole, one without it is not.
    # Deleting the source session after export relies on this (ONBOARD_V1.md, section 3).
    # Everything listed in the manifest is on disk before the manifest exists, so a published
    # manifest still means a complete package after a power cut.
    _fsync_tree(destination)
    temporary = destination/'manifest.json.tmp'
    dump(temporary, manifest)
    _fsync_path(temporary)
    os.replace(temporary, destination/'manifest.json')
    _fsync_path(destination)
    for directory in created:
        _fsync_path(Path(directory).absolute().parent)
    # Lets automatic retention delete this session's source data once the package exists.
    write_export_marker(Path(records_root).parent, session_id, destination, exported_windows)
    return manifest


def _refuse_destination_inside_source(destination, records_root, session_id, backend_root, records):
    """A delivery written into the session's own data would be deleted with it by retention."""
    from drone3d_reconstruction_core.g4.input_adapter import local_path
    source = [Path(records_root)/session_id, Path(backend_root),
              Path(records_root).parent.parent/'frame_pool'/session_id]
    for record in records:
        for key, parent in (('snapshot_manifest_uri', False), ('result_manifest_uri', True)):
            if record.get(key):
                path = local_path(record[key])
                source.append(path.parent if parent else path)
    target = destination.resolve()
    for directory in source:
        directory = directory.resolve()
        if target == directory or directory in target.parents:
            raise ValueError(f'Refusing to write the delivery into the session\'s own data: {directory}')
    # Nor into storage that retention empties session by session: it could go with another session.
    for directory in (Path(records_root), Path(backend_root).parent, Path(records_root).parent.parent/'frame_pool'):
        directory = directory.resolve()
        if target == directory or directory in target.parents:
            raise ValueError(f'Refusing to write the delivery into reclaimable session storage: {directory}')


def _fsync_path(path):
    fd = os.open(str(path), os.O_RDONLY | (os.O_DIRECTORY if Path(path).is_dir() else 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_tree(root):
    """fsync every file, then every directory bottom-up, so the whole tree is durable."""
    for directory, _dirs, files in os.walk(root, topdown=False):
        for name in files:
            _fsync_path(Path(directory)/name)
        _fsync_path(directory)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records-root', required=True, type=Path)
    p.add_argument('--session', required=True)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--capture-profile', required=True, type=Path)
    p.add_argument('--max-points', type=int, default=0,
                   help='Point cap of the delivered cloud; 0 (default) keeps every 2 cm voxel')
    p.add_argument('--no-revisit', action='store_true', help='Keep the frame scales of the last revision (skip recon_core.revisit)')
    journal = p.add_mutually_exclusive_group(required=True)
    journal.add_argument('--journal-root', type=Path,
                         help='journal_root of the continuous profile: the manifest lists every window of the flight missing from the package, with its reason')
    journal.add_argument('--no-journal', action='store_true',
                         help='without the journal only gaps between delivered windows are found, not windows lost at the end of the flight')
    p.add_argument('--wait-stop-service', help='Optional ROS service: export automatically after this session reaches STOPPED')
    p.add_argument('--wait-timeout-sec', type=float, default=86400.)
    args = p.parse_args()
    if args.wait_stop_service:
        import time
        import rospy
        from drone3d_reconstruction_msgs.srv import ContinuousSessionCommand
        rospy.init_node('onboard_delivery_export', anonymous=True)
        rospy.wait_for_service(args.wait_stop_service, timeout=30)
        service = rospy.ServiceProxy(args.wait_stop_service, ContinuousSessionCommand)
        deadline = time.monotonic() + args.wait_timeout_sec
        while True:
            response = service(command=5)
            if response.error_code or response.session_id != args.session:
                raise RuntimeError('Stopped-session watcher lost its requested session')
            if response.state == 'STOPPED':
                break
            if rospy.is_shutdown() or time.monotonic() >= deadline:
                raise TimeoutError('Session did not reach STOPPED before export deadline')
            time.sleep(1)
    manifest = export_session(args.records_root, args.session, args.output, args.capture_profile, args.max_points,
                              not args.no_revisit, args.journal_root)
    for row in manifest['windows_missing']:
        print('window %d is not in the package: %s' % (row['window_index'], row['reason']), file=sys.stderr)


if __name__ == '__main__':
    main()
