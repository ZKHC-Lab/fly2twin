// General eye/target/up camera for the unified point-cloud viewport.
// The pose matches the workspace contract: display Y-up, GL forward (-Z in camera space), full roll.
// Calibrated projection reproduces viewer/src/main.js: half-pixel K bounds and a centred letterbox.
export const DEFAULT_FOV_Y = 58;
export const ROTATE_RADIANS_PER_PIXEL = 0.006;
export const PAN_FRACTION_PER_PIXEL = 0.0015;
export const ZOOM_RATE = 0.001;
export const AUTO_ROTATE_RADIANS_PER_MS = 0.00010;
export const MIN_DISTANCE = 0.05;
export const MAX_DISTANCE = 1000;
export const NEAR = 0.01;

const finite = value => typeof value === 'number' && Number.isFinite(value);
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const length = a => Math.hypot(a[0], a[1], a[2]);
function normalize(v) {
  const n = length(v);
  if (!(n > 1e-12) || !Number.isFinite(n)) throw Error('相机向量无效');
  return scale(v, 1 / n);
}
function vector3(value, name) {
  if (!Array.isArray(value) || value.length !== 3 || !value.every(finite)) throw Error(`${name} 需要三个有限数`);
  return value.map(Number);
}
function clamp(value, min, max) { return Math.min(max, Math.max(min, value)); }

// The unified studio embeds the legacy page at /points.html (or /points). The old
// compare/single pages use / or /index.html and keep their local result switching.
export function isStudioPointsPath(pathname) {
  return pathname === '/points.html' || pathname === '/points';
}

export function normalizeCalibration(value) {
  if (value === undefined || value === null) return null;
  if (typeof value !== 'object' || Array.isArray(value)) throw Error('captureCalibration 需要对象');
  const K = value.K, resolution = value.resolution;
  if (!Array.isArray(K) || K.length !== 3 || !K.every(row => Array.isArray(row) && row.length === 3 && row.every(finite)))
    throw Error('captureCalibration.K 需要 3×3 有限数');
  if (!Array.isArray(resolution) || resolution.length !== 2 || !resolution.every(v => finite(v) && v > 0))
    throw Error('captureCalibration.resolution 需要两个正数');
  if (!(K[0][0] > 0) || !(K[1][1] > 0)) throw Error('captureCalibration 需要 fx > 0、fy > 0');
  if (K[2][0] !== 0 || K[2][1] !== 0 || K[2][2] !== 1) throw Error('captureCalibration.K 最后一行需要 [0, 0, 1]');
  return {K: K.map(row => row.map(Number)), resolution: resolution.map(Number)};
}

export function normalizeProjection(projection) {
  if (!projection || typeof projection !== 'object' || Array.isArray(projection)) throw Error('projection 无效');
  if (projection.kind === 'perspective') {
    const fovY = Number(projection.fovY);
    if (!finite(fovY) || fovY <= 1 || fovY >= 179) throw Error('perspective.fovY 需要在 1 到 179 度之间');
    return {kind: 'perspective', fovY};
  }
  if (projection.kind === 'calibrated') {
    const calibration = normalizeCalibration(projection);
    return {kind: 'calibrated', K: calibration.K, resolution: calibration.resolution};
  }
  throw Error("projection.kind 需要 'perspective' 或 'calibrated'");
}

export function perspectiveProjection(fovY = DEFAULT_FOV_Y) {
  return normalizeProjection({kind: 'perspective', fovY});
}

export function normalizePose(pose, fallbackProjection) {
  if (!pose || typeof pose !== 'object' || Array.isArray(pose)) throw Error('相机姿态需要对象');
  const eye = vector3(pose.eye, 'eye'), target = vector3(pose.target, 'target');
  const rawUp = pose.up === undefined ? [0, 1, 0] : vector3(pose.up, 'up');
  const offset = sub(eye, target), distance = length(offset);
  if (!(distance > 1e-6) || !Number.isFinite(distance)) throw Error('eye 与 target 不能重合');
  const back = scale(offset, 1 / distance);
  let right = cross(rawUp, back), rightLength = length(right);
  if (!(rightLength > 1e-7)) {
    // Degenerate look-at: keep a stable horizontal reference instead of losing the camera.
    const helper = Math.abs(back[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    right = cross(helper, back); rightLength = length(right);
    if (!(rightLength > 1e-7)) throw Error('up 与视线平行，无法确定相机朝向');
  }
  right = scale(right, 1 / rightLength);
  const up = cross(back, right);
  const projection = pose.projection === undefined && fallbackProjection !== undefined
    ? normalizeProjection(fallbackProjection) : normalizeProjection(pose.projection);
  return {eye, target, up, projection};
}

export function defaultCamera(projection = perspectiveProjection()) {
  const target = [0, 1, 0], yaw = -.7, pitch = .34, distance = 16;
  const direction = [Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch), Math.cos(pitch) * Math.cos(yaw)];
  return normalizePose({eye: add(target, scale(direction, distance)), target, up: [0, 1, 0], projection});
}

export function cameraDistance(camera) { return length(sub(camera.eye, camera.target)); }

export function poseOf(camera) {
  return {
    eye: [...camera.eye], target: [...camera.target], up: [...camera.up],
    projection: camera.projection.kind === 'calibrated'
      ? {kind: 'calibrated', K: camera.projection.K.map(row => [...row]), resolution: [...camera.projection.resolution]}
      : {kind: 'perspective', fovY: camera.projection.fovY},
  };
}

// Legacy compare protocol stores an orbit camera (target/yaw/pitch/distance, world Y up).
export function legacyCamera(camera) {
  const offset = sub(camera.eye, camera.target), distance = length(offset);
  const direction = scale(offset, 1 / distance);
  return {
    target: [...camera.target],
    yaw: Math.atan2(direction[0], direction[2]),
    pitch: Math.asin(clamp(direction[1], -1, 1)),
    distance,
    eye: [...camera.eye], up: [...camera.up], projection: poseOf(camera).projection,
  };
}

export function poseFromLegacy(camera, projection = perspectiveProjection()) {
  if (!camera || !Array.isArray(camera.target) || camera.target.length !== 3 ||
      !camera.target.every(finite) || !finite(camera.yaw) || !finite(camera.pitch) ||
      !finite(camera.distance) || camera.distance <= 0) throw Error('旧相机参数无效');
  const target = [...camera.target], distance = camera.distance;
  const direction = [Math.cos(camera.pitch) * Math.sin(camera.yaw), Math.sin(camera.pitch),
    Math.cos(camera.pitch) * Math.cos(camera.yaw)];
  return normalizePose({eye: add(target, scale(direction, distance)), target, up: [0, 1, 0], projection}, projection);
}

function rotationBetween(a, b, angle) {
  // Rodrigues rotation of vector a around unit axis b.
  const c = Math.cos(angle), s = Math.sin(angle), d = dot(b, a), x = cross(b, a);
  return [a[0] * c + x[0] * s + b[0] * d * (1 - c),
    a[1] * c + x[1] * s + b[1] * d * (1 - c),
    a[2] * c + x[2] * s + b[2] * d * (1 - c)];
}

// Orbit around the target in camera-relative axes. A horizontal drag only changes yaw,
// so any roll received from the 3DGS side survives manual takeover.
export function orbitCamera(camera, yawAngle, pitchAngle) {
  if (!finite(yawAngle) || !finite(pitchAngle)) throw Error('相机旋转角无效');
  let offset = sub(camera.eye, camera.target), up = camera.up;
  if (yawAngle) offset = rotationBetween(offset, up, yawAngle);
  if (pitchAngle) {
    const back = normalize(offset), right = normalize(cross(up, back));
    offset = rotationBetween(offset, right, pitchAngle);
    up = normalize(rotationBetween(up, right, pitchAngle));
  }
  return {...camera, eye: add(camera.target, offset), up};
}

export function rotateCamera(camera, dx, dy, rate = ROTATE_RADIANS_PER_PIXEL) {
  if (!finite(dx) || !finite(dy)) throw Error('gesture 位移需要有限数');
  return orbitCamera(camera, -dx * rate, -dy * rate);
}

export function panCamera(camera, dx, dy, rate = PAN_FRACTION_PER_PIXEL) {
  if (!finite(dx) || !finite(dy)) throw Error('gesture 位移需要有限数');
  const distance = cameraDistance(camera), back = normalize(sub(camera.eye, camera.target));
  const right = normalize(cross(camera.up, back));
  const delta = add(scale(right, -dx * rate * distance), scale(camera.up, dy * rate * distance));
  return {...camera, eye: add(camera.eye, delta), target: add(camera.target, delta)};
}

export function zoomCamera(camera, dy, rate = ZOOM_RATE) {
  if (!finite(dy)) throw Error('gesture 位移需要有限数');
  const back = normalize(sub(camera.eye, camera.target));
  const distance = clamp(cameraDistance(camera) * Math.exp(dy * rate), MIN_DISTANCE, MAX_DISTANCE);
  return {...camera, eye: add(camera.target, scale(back, distance))};
}

export function autoRotateCamera(camera, dtMs) {
  if (!finite(dtMs) || dtMs < 0) throw Error('自动旋转时间无效');
  return orbitCamera(camera, dtMs * AUTO_ROTATE_RADIANS_PER_MS, 0);
}

export function fitCamera(camera, lo, hi) {
  if (!Array.isArray(lo) || !Array.isArray(hi) || lo.length !== 3 || hi.length !== 3 ||
      !lo.concat(hi).every(finite)) return camera;
  const target = [0, 1, 2].map(i => (lo[i] + hi[i]) / 2);
  const distance = Math.max(.1, ...hi.map((v, i) => v - lo[i])) * 1.3;
  const yaw = -.7, pitch = .34;
  const direction = [Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch), Math.cos(pitch) * Math.cos(yaw)];
  return {...camera, target, eye: add(target, scale(direction, distance)), up: [0, 1, 0]};
}

export function viewMatrix(camera) {
  const back = normalize(sub(camera.eye, camera.target));
  const right = normalize(cross(camera.up, back));
  const up = cross(back, right);
  return new Float32Array([
    right[0], up[0], back[0], 0,
    right[1], up[1], back[1], 0,
    right[2], up[2], back[2], 0,
    -dot(right, camera.eye), -dot(up, camera.eye), -dot(back, camera.eye), 1,
  ]);
}

// Column-major, identical layout to three.js Matrix4.makePerspective.
export function makePerspective(left, right, top, bottom, near, far) {
  const m = new Float32Array(16);
  m[0] = 2 * near / (right - left);
  m[5] = 2 * near / (top - bottom);
  m[8] = (right + left) / (right - left);
  m[9] = (top + bottom) / (top - bottom);
  m[10] = -(far + near) / (far - near);
  m[11] = -1;
  m[14] = -2 * far * near / (far - near);
  return m;
}

export function calibratedViewport(canvasWidth, canvasHeight, resolution) {
  const [w, h] = resolution;
  const fit = Math.min(canvasWidth / w, canvasHeight / h);
  const viewportWidth = Math.max(1, Math.round(w * fit));
  const viewportHeight = Math.max(1, Math.round(h * fit));
  return {
    x: Math.round((canvasWidth - viewportWidth) / 2),
    y: Math.round((canvasHeight - viewportHeight) / 2),
    w: viewportWidth, h: viewportHeight,
  };
}

export function projectionMatrix(projection, viewportWidth, viewportHeight, near = NEAR, far = 500) {
  if (projection.kind === 'calibrated') {
    const {K, resolution: [w, h]} = projection;
    const n = near, f = far;
    return makePerspective((-0.5 - K[0][2]) / K[0][0] * n, (w - 0.5 - K[0][2]) / K[0][0] * n,
      (K[1][2] + 0.5) / K[1][1] * n, -(h - 0.5 - K[1][2]) / K[1][1] * n, n, f);
  }
  if (!(viewportWidth > 0) || !(viewportHeight > 0)) throw Error('视口尺寸无效');
  const aspect = viewportWidth / viewportHeight, top = near * Math.tan(projection.fovY * Math.PI / 360);
  return makePerspective(-top * aspect, top * aspect, top, -top, near, far);
}

function multiply(a, b) {
  const c = new Float32Array(16);
  for (let col = 0; col < 4; col++) for (let row = 0; row < 4; row++)
    for (let k = 0; k < 4; k++) c[col * 4 + row] += a[k * 4 + row] * b[col * 4 + k];
  return c;
}

export function farFor(camera) { return Math.max(500, cameraDistance(camera) * 20); }

export function viewProjection(camera, viewportWidth, viewportHeight, near = NEAR, far = farFor(camera)) {
  return multiply(projectionMatrix(camera.projection, viewportWidth, viewportHeight, near, far), viewMatrix(camera));
}

export function projectPoint(camera, point, viewportWidth, viewportHeight) {
  const m = viewProjection(camera, viewportWidth, viewportHeight), p = [...point, 1];
  const clip = [0, 1, 2, 3].map(row => m[row] * p[0] + m[4 + row] * p[1] + m[8 + row] * p[2] + m[12 + row] * p[3]);
  return clip[3] ? clip.map(v => v / clip[3]) : clip;
}
