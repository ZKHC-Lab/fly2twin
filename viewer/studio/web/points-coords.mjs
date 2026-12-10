// Source world coordinates -> display Y-up, matching viewer/src/scene-contract.js exactly.
// Canonical +Z sources use (x, z, -y). Every other up vector is rotated onto +Y with the same
// Quaternion.setFromUnitVectors(up, +Y) algorithm as three.js, including its opposite-vector branch.
// quaternionFromUnitVectors is adapted from three.js Quaternion.setFromUnitVectors (three.js authors, MIT).
// Only the display transform changes: raw PLY bytes and point order stay untouched.
export const Z_UP = [0, 0, 1];
export const Y_UP = [0, 1, 0];
const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const Z_ROTATION = [1, 0, 0, 0, 0, 1, 0, -1, 0];
const THREE_EPSILON = 2.220446049250313e-16;
const finite = value => typeof value === 'number' && Number.isFinite(value);
const norm = v => Math.hypot(v[0], v[1], v[2]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export function normalizeWorldUp(value) {
  if (!Array.isArray(value) || value.length !== 3 || !value.every(finite)) throw Error('world_up 需要三个有限数');
  const length = norm(value);
  if (!(length > 0) || !Number.isFinite(length)) throw Error('world_up 不能是零向量');
  return value.map(v => v / length);
}

export function isCanonicalZUp(up) {
  return up[0] === 0 && up[1] === 0 && up[2] > 0;
}

export function quaternionFromUnitVectors(from, to) {
  const r = dot(from, to) + 1;
  let x, y, z, w;
  if (r < THREE_EPSILON) {
    // Same arbitrary-but-stable 180 degree axis three.js picks for opposite vectors.
    if (Math.abs(from[0]) > Math.abs(from[2])) {
      x = -from[1]; y = from[0]; z = 0; w = 0;
    } else {
      x = 0; y = -from[2]; z = from[1]; w = 0;
    }
  } else {
    const c = cross(from, to);
    x = c[0]; y = c[1]; z = c[2]; w = r;
  }
  const length = Math.hypot(x, y, z, w);
  if (!(length > 0)) throw Error('无法由 world_up 构造显示旋转');
  return [x / length, y / length, z / length, w / length];
}

export function rotationFromQuaternion(q) {
  const [x, y, z, w] = q;
  const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;
  return [
    1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
    2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
    2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
  ];
}

export function displayRotation(worldUp) {
  const up = normalizeWorldUp(worldUp);
  if (isCanonicalZUp(up)) return [...Z_ROTATION];
  return rotationFromQuaternion(quaternionFromUnitVectors(up, Y_UP));
}

export function applyMatrix3(m, p) {
  return [
    m[0] * p[0] + m[1] * p[1] + m[2] * p[2],
    m[3] * p[0] + m[4] * p[1] + m[5] * p[2],
    m[6] * p[0] + m[7] * p[1] + m[8] * p[2],
  ];
}

export function transformBounds(m, lo, hi) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < 8; i++) {
    const p = applyMatrix3(m, [0, 1, 2].map(j => (i >> j) & 1 ? hi[j] : lo[j]));
    for (let j = 0; j < 3; j++) { min[j] = Math.min(min[j], p[j]); max[j] = Math.max(max[j], p[j]); }
  }
  return {min, max};
}

// 0 = identity, 1 = canonical Z-up, 2 = arbitrary rotation matrix. Invalid matrices throw.
export function rotationKind(m) {
  if (m === false || m == null) return 0;
  if (m === true) return 1;
  if (!Array.isArray(m) || m.length !== 9 || !m.every(finite)) throw Error('显示旋转矩阵无效');
  if (m.every((v, i) => v === IDENTITY[i])) return 0;
  if (m.every((v, i) => v === Z_ROTATION[i])) return 1;
  return 2;
}

export function toColumnMajor(m) {
  if (!Array.isArray(m) || m.length !== 9 || !m.every(finite)) throw Error('显示旋转矩阵无效');
  return new Float32Array([m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]);
}

export function rotationKey(m) {
  return m.map(v => v.toFixed(6)).join(',');
}

export function resolveWorldUp(method = {}) {
  const raw = method.world_up ?? method.coordinates?.world_up;
  if (raw !== undefined) return normalizeWorldUp(raw);
  return method.up_axis === 'y' ? [...Y_UP] : [...Z_UP];
}

export function resolveDisplay(method = {}) {
  const worldUp = resolveWorldUp(method);
  return {worldUp, rotation: displayRotation(worldUp)};
}
