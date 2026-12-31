// Independent from PLY uint8 window labels and source filters.
// Points and trajectories share the exact same source-world -> display Y-up rotation.
import {applyMatrix3, displayRotation, normalizeWorldUp} from './points-coords.mjs';
import {normalizePose} from './points-camera.mjs';
export function prepareTrajectory(document, upAxisOrWorldUp = 'z') {
  if (!document || document.coordinate_system !== 'ply' || !Array.isArray(document.tracks)) throw Error('轨迹需要 PLY 坐标与 tracks 数组');
  const inputAxis = typeof upAxisOrWorldUp === 'string' ? upAxisOrWorldUp : 'custom';
  if (typeof upAxisOrWorldUp === 'string' && !['y', 'z'].includes(upAxisOrWorldUp)) throw Error('轨迹 up_axis 无效');
  const worldUp = Array.isArray(upAxisOrWorldUp) ? normalizeWorldUp(upAxisOrWorldUp)
    : upAxisOrWorldUp === 'y' ? [0, 1, 0] : [0, 0, 1];
  const rotation = displayRotation(worldUp);
  const ids = new Set(); let pointCount = 0, segmentCount = 0;
  const tracks = document.tracks.map(track => {
    if (typeof track.id !== 'string' || !track.id || ids.has(track.id)) throw Error('轨迹 id 重复或无效');
    ids.add(track.id);
    if (!Array.isArray(track.points) || !track.points.length) throw Error('轨迹为空');
    const points = track.points.map(p => {
      if (!Array.isArray(p) || p.length !== 3 || !p.every(v => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) <= 3.4e38)) throw Error('轨迹坐标无效');
      return applyMatrix3(rotation, p);
    });
    if (track.frame_ids !== undefined && (!Array.isArray(track.frame_ids) || track.frame_ids.length !== points.length || !track.frame_ids.every(v => typeof v === 'string' || Number.isSafeInteger(v)))) throw Error('轨迹帧编号无效');
    const color = track.color ?? '#00e5ff'; if (!/^#[0-9a-fA-F]{6}$/.test(color)) throw Error('轨迹颜色无效');
    const rgb = [1, 3, 5].map(i => parseInt(color.slice(i, i + 2), 16) / 255);
    pointCount += points.length; segmentCount += points.length - 1;
    return {id: track.id, label: String(track.label ?? track.id), color, rgb, points, positions: new Float32Array(points.flat()), frame_ids: track.frame_ids};
  });
  return {label: String(document.label ?? '重建轨迹'), coordinateSystem: 'ply', displayAxis: inputAxis, outputAxis: 'y', worldUp: [...worldUp], tracks, pointCount, segmentCount};
}

// The studio already converted these cameras to display coordinates. Do not
// rotate them a second time or infer orientations for a plain PLY trajectory.
export function prepareCaptureTrajectory(views) {
  if (!Array.isArray(views)) throw Error('采集机位需要数组');
  if (!views.length) return null;
  const vertices = new Float32Array(views.length * 6);
  const captureViews = views.map((view, i) => {
    const pose = normalizePose(view);
    vertices.set(pose.eye, i * 6);
    for (let j = 0; j < 3; j++) vertices[i * 6 + 3 + j] = pose.target[j] - pose.eye[j];
    return {...pose, frame_id: view.frame_id};
  });
  const track = {id: 'capture', color: '#81ffe2', rgb: [129/255, 1, 226/255],
    points: captureViews.map(view => view.eye), vertices};
  return {label: '采集机位', coordinateSystem: 'display', displayAxis: 'y', outputAxis: 'y',
    worldUp: [0,1,0], tracks: [track], captureViews, pointCount: views.length, segmentCount: views.length - 1};
}

// Use the exact draw matrix and letterboxed CSS rectangle. This tests only
// camera centres, not the potentially multi-million-point PLY.
export function pickCapture(trajectory, m, rect, clientX, clientY, radius = 9) {
  if (!trajectory?.captureViews) return -1;
  const x = clientX - rect.left, y = clientY - rect.top;
  if (!rect.width || !rect.height || x < 0 || y < 0 || x > rect.width || y > rect.height) return -1;
  let best = -1, closest = radius ** 2, depth = Infinity;
  const vertices = trajectory.tracks[0].vertices;
  for (let i = 0; i < vertices.length; i += 6) {
    const a = vertices[i], b = vertices[i+1], c = vertices[i+2];
    const w = m[3]*a + m[7]*b + m[11]*c + m[15];
    if (w <= 0 || Math.abs(m[2]*a + m[6]*b + m[10]*c + m[14]) > w) continue;
    const u = (m[0]*a + m[4]*b + m[8]*c + m[12]) / w;
    const v = (m[1]*a + m[5]*b + m[9]*c + m[13]) / w;
    if (Math.abs(u) > 1 || Math.abs(v) > 1) continue;
    const d = ((u+1)*rect.width/2 - x)**2 + ((1-v)*rect.height/2 - y)**2;
    if (d < closest - 1e-8 || (Math.abs(d - closest) <= 1e-8 && w < depth)) {
      best = i / 6; closest = d; depth = w;
    }
  }
  return best;
}

export function trajectoryState(trajectory, enabled) {
  return {available: !!trajectory, enabled: !!trajectory && enabled, points: trajectory?.pointCount ?? 0,
    segments: trajectory?.segmentCount ?? 0, tracks: trajectory?.tracks.length ?? 0,
    trackCounts: (trajectory?.tracks ?? []).map(t => ({id: t.id, points: t.points.length, segments: t.points.length - 1, color: t.color})),
    coordinateSystem: trajectory?.coordinateSystem ?? 'ply', displayAxis: trajectory?.displayAxis ?? null, outputAxis: 'y',
    worldUp: trajectory?.worldUp ?? null, occlusion: 'overlay'};
}
