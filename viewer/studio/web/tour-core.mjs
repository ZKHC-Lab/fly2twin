// 虚拟相机路径内核（viewer-tour/v1）。给人和 AI 共用：只描述显示用的相机怎么动，不做真实飞行规划，
// 也不判断某个点是否被采集到（captureDistance 只是到最近相机中心的距离）。
// 坐标：Y-up 右手 GL；eye/target/up 都是该坐标系下的三维点，投影保留相机原值，K 和分辨率不做插值。
// 时间：keyframes[].t 是从 0 起算的秒数，严格递增；t 在 [0, duration] 内线性寻址。
// 确定性：同一输入生成同一文档；采样不读时钟、不用 Math.random，任意 t 可直接 seek。
// 采样：位置线性插值，朝向用四元数 slerp，画面 up 用关键帧 up 的方向插值（端点与关键帧时刻精确）；
// 验证结果按文档对象缓存，密集采集只在第一次采样做一次 O(N) 校验，之后每次 O(log N)。
// 文档首次采样后视为只读，编辑后重新调用 validateTour 得到新文档再采样。
// up 按调用方给的方向归一化后保存（通常是世界 up）。正俯视/正仰视时 up 与视线平行、朝向的滚转
// 没有唯一解，消费方需要自备参考轴；本模块的 quatFromLook 已按固定参考轴处理。

const SCHEMA = 'viewer-tour/v1';
const SPACE = 'display-y-up';
const WORLD_UP = [0, 1, 0];
const KINDS = ['capture', 'offset', 'orbit', 'explore', 'formula'];
const MAX_KEYFRAMES = 20000;
const MAX_DURATION = 3600;
const MAX_ABS = 3.4e38;
const EPS = 1e-9;

const FORMULA_MAX_SOURCE = 2000;
const FORMULA_MAX_SAMPLES = 4001;
const FORMULA_MAX_PARAMETERS = 32;
const FORMULA_MAX_DEPTH = 64;
const FORMULA_FUNCTIONS = new Map([
  ['sin', { arity: 1, fn: Math.sin }],
  ['cos', { arity: 1, fn: Math.cos }],
  ['tan', { arity: 1, fn: Math.tan }],
  ['asin', { arity: 1, fn: Math.asin }],
  ['acos', { arity: 1, fn: Math.acos }],
  ['atan', { arity: 1, fn: Math.atan }],
  ['atan2', { arity: 2, fn: Math.atan2 }],
  ['sqrt', { arity: 1, fn: Math.sqrt }],
  ['abs', { arity: 1, fn: Math.abs }],
  ['exp', { arity: 1, fn: Math.exp }],
  ['log', { arity: 1, fn: Math.log }],
  ['floor', { arity: 1, fn: Math.floor }],
  ['ceil', { arity: 1, fn: Math.ceil }],
  ['round', { arity: 1, fn: Math.round }],
  ['min', { arity: 2, fn: Math.min }],
  ['max', { arity: 2, fn: Math.max }],
  ['pow', { arity: 2, fn: Math.pow }],
]);

// generateTour 与 sampleTour 之间的缓存：文档对象 -> 预计算帧。键必须是对象。
const preparedCache = new WeakMap();

function fail(message) {
  throw new Error(message);
}

function distance(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function subtract(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function add(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function scale(a, k) {
  return [a[0] * k, a[1] * k, a[2] * k];
}

function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function length(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

function normalize3(value, where) {
  const n = length(value);
  if (!(n > EPS)) fail(`${where} 长度为 0，无法确定方向`);
  return [value[0] / n, value[1] / n, value[2] / n];
}

function lerp(a, b, u) {
  return a + (b - a) * u;
}

function lerp3(a, b, u) {
  return [lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u)];
}

function clamp(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
}

function describe(value) {
  if (typeof value === 'string') return `"${value}"`;
  if (typeof value === 'number' || typeof value === 'boolean' || value === null) return String(value);
  if (value === undefined) return 'undefined';
  try {
    return JSON.stringify(value) ?? String(value);
  } catch {
    return String(value);
  }
}

function readNumber(value, where) {
  if (typeof value !== 'number' || !Number.isFinite(value)) fail(`${where} 必须是有限数，实际是 ${describe(value)}`);
  if (Math.abs(value) > MAX_ABS) fail(`${where} 超出浮点显示范围：${value}`);
  return value;
}

function readPoint(value, where) {
  if (!Array.isArray(value)) fail(`${where} 必须是 [x, y, z] 数组，实际是 ${describe(value)}`);
  if (value.length !== 3) fail(`${where} 需要 3 个分量，实际 ${value.length} 个`);
  const out = [];
  for (let i = 0; i < 3; i++) {
    const v = value[i];
    if (typeof v !== 'number' || !Number.isFinite(v)) fail(`${where}[${i}] 不是有限数：${describe(v)}`);
    if (Math.abs(v) > MAX_ABS) fail(`${where}[${i}] 超出浮点显示范围：${v}`);
    out.push(v);
  }
  return out;
}

function readUp(value, where) {
  const raw = value === undefined ? [...WORLD_UP] : readPoint(value, where);
  return normalize3(raw, where);
}

function readProjection(value, where) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    fail(`${where} 必须是 {kind:'calibrated',K,resolution} 或 {kind:'perspective',fovY}，实际是 ${describe(value)}`);
  }
  if (value.kind === 'perspective') {
    if (typeof value.fovY !== 'number' || !Number.isFinite(value.fovY)) fail(`${where}.fovY 不是有限数`);
    if (!(value.fovY > 0 && value.fovY < 180)) fail(`${where}.fovY 必须在 (0, 180) 度内，实际是 ${value.fovY}`);
    return { kind: 'perspective', fovY: value.fovY };
  }
  if (value.kind === 'calibrated') {
    const K = value.K;
    if (!Array.isArray(K) || K.length !== 3) fail(`${where}.K 必须是 3x3 数组`);
    const rows = [];
    for (let r = 0; r < 3; r++) {
      const row = K[r];
      if (!Array.isArray(row) || row.length !== 3) fail(`${where}.K[${r}] 必须是 3 个数`);
      const out = [];
      for (let c = 0; c < 3; c++) {
        const v = row[c];
        if (typeof v !== 'number' || !Number.isFinite(v)) fail(`${where}.K[${r}][${c}] 不是有限数：${describe(v)}`);
        out.push(v);
      }
      rows.push(out);
    }
    if (!(rows[0][0] > 0) || !(rows[1][1] > 0)) fail(`${where}.K 的 fx 与 fy 必须大于 0`);
    const resolution = value.resolution;
    if (!Array.isArray(resolution) || resolution.length !== 2) fail(`${where}.resolution 必须是 [宽, 高]`);
    const [w, h] = resolution;
    if (typeof w !== 'number' || !Number.isFinite(w) || !(w > 0)) fail(`${where}.resolution[0] 必须是正数`);
    if (typeof h !== 'number' || !Number.isFinite(h) || !(h > 0)) fail(`${where}.resolution[1] 必须是正数`);
    return { kind: 'calibrated', K: rows, resolution: [w, h] };
  }
  fail(`${where}.kind 必须是 'calibrated' 或 'perspective'，实际是 ${describe(value.kind)}`);
}

function readPose(value, where) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail(`${where} 必须是 pose 对象（eye/target/up/projection）`);
  const eye = readPoint(value.eye, `${where}.eye`);
  const target = readPoint(value.target, `${where}.target`);
  if (distance(eye, target) <= EPS) fail(`${where}.eye 与 target 重合，无法确定视线`);
  const up = readUp(value.up, `${where}.up`);
  const projection = readProjection(value.projection, `${where}.projection`);
  return { eye, target, up, projection };
}

function readDuration(value, where = 'duration') {
  if (typeof value !== 'number' || !Number.isFinite(value)) fail(`${where} 必须是有限数，实际是 ${describe(value)}`);
  if (value < 0) fail(`${where} 不能为负`);
  if (value > MAX_DURATION) fail(`${where} 超过上限 ${MAX_DURATION} 秒`);
  return value;
}

function readPositiveDuration(value, where = 'duration') {
  const duration = readDuration(value, where);
  if (!(duration > 0)) fail(`${where} 必须大于 0`);
  return duration;
}

function readBounds(value) {
  if (value === undefined || value === null) return null;
  let minRaw;
  let maxRaw;
  if (Array.isArray(value)) {
    if (value.length !== 2) fail('bounds 数组形式必须是 [min, max]');
    [minRaw, maxRaw] = value;
  } else if (typeof value === 'object') {
    minRaw = value.min;
    maxRaw = value.max;
  } else {
    fail(`bounds 必须是 {min:[...],max:[...]}，实际是 ${describe(value)}`);
  }
  const min = readPoint(minRaw, 'bounds.min');
  const max = readPoint(maxRaw, 'bounds.max');
  for (let i = 0; i < 3; i++) if (min[i] > max[i]) fail(`bounds.min[${i}]=${min[i]} 大于 bounds.max[${i}]=${max[i]}`);
  return { min, max };
}

function freezeProjection(projection) {
  if (projection.kind === 'calibrated') {
    const K = Object.freeze(projection.K.map((row) => Object.freeze([...row])));
    return Object.freeze({ kind: 'calibrated', K, resolution: Object.freeze([...projection.resolution]) });
  }
  return Object.freeze({ kind: 'perspective', fovY: projection.fovY });
}

function cloneValue(value, where) {
  try {
    return typeof structuredClone === 'function'
      ? structuredClone(value)
      : JSON.parse(JSON.stringify(value));
  } catch {
    fail(`${where} 不能包含函数、DOM 节点等无法导出的值`);
  }
}

// ---------------------------------------------------------------------------
// 朝向：由视线与前方向上构造 view 四元数（世界到相机的转置，即相机在世界中的朝向）。

function quatFromLook(eye, target, up) {
  const forward = normalize3(subtract(target, eye), '视线');
  let right = cross(forward, up);
  let rightLength = length(right);
  if (rightLength < 1e-9) {
    // 正俯视/正仰视时视线与世界 up 平行，没有唯一的画面右侧。取固定参考轴，保证结果确定、发散。
    const reference = Math.abs(forward[1]) < 0.9 ? WORLD_UP : [0, 0, 1];
    right = cross(forward, reference);
    rightLength = length(right);
    if (rightLength < 1e-9) {
      right = [1, 0, 0];
      rightLength = 1;
    }
  }
  right = scale(right, 1 / rightLength);
  const cameraUp = cross(right, forward);
  const back = scale(forward, -1);
  const m00 = right[0], m01 = cameraUp[0], m02 = back[0];
  const m10 = right[1], m11 = cameraUp[1], m12 = back[1];
  const m20 = right[2], m21 = cameraUp[2], m22 = back[2];
  const trace = m00 + m11 + m22;
  let x, y, z, w;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  const n = Math.hypot(x, y, z, w) || 1;
  return [x / n, y / n, z / n, w / n];
}

function slerpQuat(a, b, u) {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  let sign = 1;
  if (d < 0) {
    d = -d;
    sign = -1;
  }
  let x, y, z, w;
  if (d > 0.9995) {
    x = a[0] + (sign * b[0] - a[0]) * u;
    y = a[1] + (sign * b[1] - a[1]) * u;
    z = a[2] + (sign * b[2] - a[2]) * u;
    w = a[3] + (sign * b[3] - a[3]) * u;
  } else {
    const theta = Math.acos(clamp(d, -1, 1));
    const sin = Math.sin(theta);
    const wa = Math.sin((1 - u) * theta) / sin;
    const wb = (Math.sin(u * theta) / sin) * sign;
    x = a[0] * wa + b[0] * wb;
    y = a[1] * wa + b[1] * wb;
    z = a[2] * wa + b[2] * wb;
    w = a[3] * wa + b[3] * wb;
  }
  const n = Math.hypot(x, y, z, w) || 1;
  return [x / n, y / n, z / n, w / n];
}

function rotateQuat(q, v) {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [
    v[0] + w * tx + (y * tz - z * ty),
    v[1] + w * ty + (z * tx - x * tz),
    v[2] + w * tz + (x * ty - y * tx),
  ];
}

// 方向 slerp，用于关键帧之间的 up。两帧 up 几乎反向时（画面滚转接近 180°）由四元数给出的上轴兜底。
function slerpDirection(a, b, u, fallback) {
  let d = dot(a, b);
  let end = b;
  if (d < 0) {
    if (d < -0.9999) return fallback;
    end = scale(b, -1);
    d = -d;
  }
  if (d > 0.9995) return normalize3(lerp3(a, end, u), '采样得到的上方向');
  const theta = Math.acos(clamp(d, -1, 1));
  const sin = Math.sin(theta);
  const wa = Math.sin((1 - u) * theta) / sin;
  const wb = Math.sin(u * theta) / sin;
  return normalize3(add(scale(a, wa), scale(end, wb)), '采样得到的上方向');
}

// ---------------------------------------------------------------------------
// 文档校验与预计算

function normalizeTour(document) {
  if (!document || typeof document !== 'object' || Array.isArray(document)) fail('路径文档必须是对象');
  if (document.schema !== undefined && document.schema !== SCHEMA) fail(`schema 必须是 "${SCHEMA}"`);
  if (document.space !== undefined && document.space !== SPACE) fail(`space 必须是 "${SPACE}"（显示坐标 Y-up）`);
  const source = document.keyframes;
  if (!Array.isArray(source)) fail('keyframes 必须是数组');
  if (source.length === 0) fail('路径至少需要一个关键帧');
  if (source.length > MAX_KEYFRAMES) fail(`关键帧 ${source.length} 个，超过上限 ${MAX_KEYFRAMES}`);
  const keyframes = [];
  let previous = -Infinity;
  for (let i = 0; i < source.length; i++) {
    const where = `keyframes[${i}]`;
    const item = source[i];
    if (!item || typeof item !== 'object' || Array.isArray(item)) fail(`${where} 必须是 {t, camera} 对象`);
    const t = item.t;
    if (typeof t !== 'number' || !Number.isFinite(t)) fail(`${where}.t 必须是有限数，实际是 ${describe(t)}`);
    if (t < 0) fail(`${where}.t 不能为负`);
    if (i === 0 && t !== 0) fail(`第一个关键帧的 t 必须是 0，实际是 ${t}`);
    if (t <= previous) fail(`${where}.t=${t} 必须严格大于上一个关键帧的 t=${previous}（时间重复或倒序）`);
    previous = t;
    const camera = readPose(item.camera, `${where}.camera`);
    keyframes.push({ t, camera });
  }
  const lastT = keyframes[keyframes.length - 1].t;
  const duration = document.duration === undefined ? lastT : readDuration(document.duration);
  if (duration < lastT) fail(`duration=${duration} 小于最后一个关键帧的 t=${lastT}`);
  const kind = typeof document.kind === 'string' && document.kind ? document.kind : 'custom';
  const normalized = { schema: SCHEMA, space: SPACE, kind, keyframes, duration };
  for (const key of Object.keys(document)) {
    if (key === 'schema' || key === 'space' || key === 'kind' || key === 'keyframes' || key === 'duration') continue;
    normalized[key] = cloneValue(document[key], `文档字段 ${key}`);
  }
  return normalized;
}

function prepareFrames(keyframes) {
  const n = keyframes.length;
  const times = new Float64Array(n);
  const eyes = new Float64Array(n * 3);
  const targets = new Float64Array(n * 3);
  const ups = new Float64Array(n * 3);
  const distances = new Float64Array(n);
  const quats = new Float64Array(n * 4);
  const projections = new Array(n);
  let previousQuad = null;
  for (let i = 0; i < n; i++) {
    const { t, camera } = keyframes[i];
    const { eye, target, up, projection } = camera;
    times[i] = t;
    eyes.set(eye, i * 3);
    targets.set(target, i * 3);
    ups.set(up, i * 3);
    distances[i] = distance(eye, target);
    projections[i] = freezeProjection(projection);
    let quad = quatFromLook(eye, target, up);
    // 相邻四元数取同一半球，保证 slerp 走最短弧且不会在接缝处翻向。
    if (previousQuad) {
      const d = quad[0] * previousQuad[0] + quad[1] * previousQuad[1] + quad[2] * previousQuad[2] + quad[3] * previousQuad[3];
      if (d < 0) quad = [-quad[0], -quad[1], -quad[2], -quad[3]];
    }
    quats.set(quad, i * 4);
    previousQuad = quad;
  }
  return { n, times, eyes, targets, ups, distances, quats, projections };
}

function preparedEntry(document, prepared) {
  const keyframes = document.keyframes;
  return {
    prepared,
    declaredDuration: document.duration,
    n: Array.isArray(keyframes) ? keyframes.length : 0,
    firstKey: Array.isArray(keyframes) ? keyframes[0] : undefined,
    lastKey: Array.isArray(keyframes) ? keyframes[keyframes.length - 1] : undefined,
  };
}

function isStale(document, entry) {
  const keyframes = document && document.keyframes;
  if (!Array.isArray(keyframes)) return true;
  if (keyframes.length !== entry.n || document.duration !== entry.declaredDuration) return true;
  if (keyframes[0] !== entry.firstKey) return true;
  if (keyframes[entry.n - 1] !== entry.lastKey) return true;
  return false;
}

function ensurePrepared(document) {
  const cached = preparedCache.get(document);
  if (cached && !isStale(document, cached)) return cached.prepared;
  const normalized = normalizeTour(document);
  const prepared = prepareFrames(normalized.keyframes);
  preparedCache.set(normalized, preparedEntry(normalized, prepared));
  if (document !== normalized && document && typeof document === 'object') preparedCache.set(document, preparedEntry(document, prepared));
  return prepared;
}

function poseAt(prepared, index) {
  const i3 = index * 3;
  return {
    eye: [prepared.eyes[i3], prepared.eyes[i3 + 1], prepared.eyes[i3 + 2]],
    target: [prepared.targets[i3], prepared.targets[i3 + 1], prepared.targets[i3 + 2]],
    up: [prepared.ups[i3], prepared.ups[i3 + 1], prepared.ups[i3 + 2]],
    projection: prepared.projections[index],
  };
}

export function validateTour(document) {
  const normalized = normalizeTour(document);
  const prepared = prepareFrames(normalized.keyframes);
  preparedCache.set(normalized, preparedEntry(normalized, prepared));
  return normalized;
}

export function sampleTour(document, t) {
  if (typeof t !== 'number' || !Number.isFinite(t)) fail('采样时间 t 必须是有限数');
  const prepared = ensurePrepared(document);
  const n = prepared.n;
  if (n === 1 || t <= prepared.times[0]) return poseAt(prepared, 0);
  if (t >= prepared.times[n - 1]) return poseAt(prepared, n - 1);
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (prepared.times[mid] <= t) lo = mid;
    else hi = mid;
  }
  if (t === prepared.times[lo]) return poseAt(prepared, lo);
  const span = prepared.times[hi] - prepared.times[lo];
  const u = span > 0 ? (t - prepared.times[lo]) / span : 0;
  const eyes = prepared.eyes;
  const a3 = lo * 3;
  const b3 = hi * 3;
  const eye = lerp3([eyes[a3], eyes[a3 + 1], eyes[a3 + 2]], [eyes[b3], eyes[b3 + 1], eyes[b3 + 2]], u);
  const quats = prepared.quats;
  const quad = slerpQuat(
    quats.subarray(lo * 4, lo * 4 + 4),
    quats.subarray(hi * 4, hi * 4 + 4),
    u,
  );
  const forward = rotateQuat(quad, [0, 0, -1]);
  const cameraUp = normalize3(rotateQuat(quad, [...WORLD_UP]), '采样得到的上方向');
  const ups = prepared.ups;
  const up = slerpDirection(
    [ups[a3], ups[a3 + 1], ups[a3 + 2]],
    [ups[b3], ups[b3 + 1], ups[b3 + 2]],
    u,
    cameraUp,
  );
  const lookDistance = lerp(prepared.distances[lo], prepared.distances[hi], u);
  return {
    eye,
    target: add(eye, scale(forward, lookDistance)),
    up,
    projection: prepared.projections[lo],
  };
}

// 俯视图：显示坐标 +X 向右，-Z 向上。按同一比例容纳整条路线和相机，
// 不取场景原点或点云包围盒，避免远处孤点把可选的机位挤成一团。
export function tourOverview(eyes, frames, camera, width, height, padding) {
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  function include([x, , z]) {
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minZ = Math.min(minZ, z); maxZ = Math.max(maxZ, z);
  }
  eyes.forEach(include);
  frames.forEach(frame => include(frame.camera.eye));
  if (camera) include(camera.eye);
  const ratio = Math.min((width - 2 * padding) / (maxX - minX || 1e-9),
    (height - 2 * padding) / (maxZ - minZ || 1e-9));
  const project = ([x, , z]) => [width / 2 + (x - (maxX + minX) / 2) * ratio,
    height / 2 + (z - (maxZ + minZ) / 2) * ratio];
  const dx = camera && camera.target[0] - camera.eye[0];
  const dz = camera && camera.target[2] - camera.eye[2];
  return {
    captures: eyes.map(project), path: frames.map(frame => project(frame.camera.eye)),
    position: camera ? project(camera.eye) : null,
    heading: dx || dz ? Math.atan2(dz, dx) : null, // 垂直俯仰时没有水平朝向
  };
}

export function pickWaypoint(points, x, y, radius) {
  let index = -1;
  points.forEach(([px, py], i) => {
    const distance = Math.hypot(x - px, y - py);
    if (distance < radius) { index = i; radius = distance; }
  });
  return index;
}

export function captureDistance(eye, captureViews) {
  const center = readPoint(eye, 'captureDistance 的 eye');
  if (captureViews === undefined || captureViews === null) return Infinity;
  if (!Array.isArray(captureViews)) fail('captureViews 必须是数组');
  let best = Infinity;
  for (let i = 0; i < captureViews.length; i++) {
    const view = captureViews[i];
    const where = `captureViews[${i}]`;
    const point = Array.isArray(view)
      ? readPoint(view, where)
      : readPoint(view && typeof view === 'object' ? (view.eye ?? view.position ?? view.center) : undefined, where);
    const d = distance(center, point);
    if (d < best) best = d;
  }
  return best;
}

// ---------------------------------------------------------------------------
// 采集路径输入

function readCaptureView(value, where) {
  if (Array.isArray(value)) return { eye: readPoint(value, where), target: null, forward: null, up: null, projection: null };
  if (!value || typeof value !== 'object') fail(`${where} 必须是 [x,y,z] 或 {eye, target|forward, up?, projection?} 对象`);
  const eyeRaw = value.eye ?? value.position;
  if (eyeRaw === undefined) fail(`${where} 缺少 eye`);
  const eye = readPoint(eyeRaw, `${where}.eye`);
  const target = value.target === undefined ? null : readPoint(value.target, `${where}.target`);
  if (target && distance(eye, target) <= EPS) fail(`${where}.eye 与 target 重合`);
  const forwardRaw = value.forward ?? value.direction;
  const forward = forwardRaw === undefined ? null : normalize3(readPoint(forwardRaw, `${where}.forward`), `${where}.forward`);
  const up = value.up === undefined ? null : readUp(value.up, `${where}.up`);
  const projection = value.projection === undefined ? null : readProjection(value.projection, `${where}.projection`);
  return { eye, target, forward, up, projection };
}

function readCaptureViews(options, label) {
  const raw = options.captureViews;
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) fail(`${label} 的 captureViews 必须是数组`);
  if (raw.length > MAX_KEYFRAMES) fail(`captureViews ${raw.length} 个，超过上限 ${MAX_KEYFRAMES}`);
  return raw.map((view, i) => readCaptureView(view, `${label}.captureViews[${i}]`));
}

function pathTangent(eyes, index) {
  let before = index - 1;
  while (before >= 0 && distance(eyes[before], eyes[index]) <= EPS) before--;
  let after = index + 1;
  while (after < eyes.length && distance(eyes[after], eyes[index]) <= EPS) after++;
  const from = before >= 0 ? eyes[before] : null;
  const to = after < eyes.length ? eyes[after] : null;
  if (from && to) return normalize3(subtract(to, from), `captureViews[${index}] 的路径切线`);
  if (to) return normalize3(subtract(to, eyes[index]), `captureViews[${index}] 的路径切线`);
  if (from) return normalize3(subtract(eyes[index], from), `captureViews[${index}] 的路径切线`);
  return null;
}

function boundsCenter(bounds) {
  return [(bounds.min[0] + bounds.max[0]) / 2, (bounds.min[1] + bounds.max[1]) / 2, (bounds.min[2] + bounds.max[2]) / 2];
}

function resolveDirections(items, camera, bounds, label) {
  const eyes = items.map((item) => item.eye);
  return items.map((item, i) => {
    const where = `${label}.captureViews[${i}]`;
    if (item.forward) return item.forward;
    if (item.target) return normalize3(subtract(item.target, item.eye), `${where} 的视线`);
    const tangent = pathTangent(eyes, i);
    if (tangent) return tangent;
    if (camera) return normalize3(subtract(camera.target, camera.eye), `${where} 的后备视线`);
    if (bounds) {
      const toCentre = subtract(boundsCenter(bounds), item.eye);
      if (length(toCentre) > EPS) return normalize3(toCentre, `${where} 的视线`);
    }
    fail(`${where} 没有朝向（target/forward），前后相机位置也相同，无法推断视线`);
  });
}

function resolveUps(items, camera) {
  return items.map((item) => item.up ?? (camera ? camera.up : normalize3([...WORLD_UP], 'world up')));
}

function resolveProjections(items, camera, label) {
  return items.map((item, i) => {
    if (item.projection) return item.projection;
    if (camera) return camera.projection;
    fail(`${label}.captureViews[${i}] 缺少 projection，options.camera 也没有可继承的投影`);
  });
}

// 按弧长分配时间，速度恒定；位置重合的相邻帧（悬停）给一个小权重，保证 t 严格递增。
function timeByDistance(eyes, duration) {
  const n = eyes.length;
  if (n === 1) return [0];
  const distances = [];
  let total = 0;
  for (let i = 1; i < n; i++) {
    const d = distance(eyes[i - 1], eyes[i]);
    distances.push(d);
    total += d;
  }
  const weights = total > EPS ? distances.map((d) => d + total * 1e-6) : distances.map(() => 1);
  const sum = weights.reduce((s, w) => s + w, 0);
  const times = [0];
  let cum = 0;
  for (const w of weights) {
    cum += w;
    times.push((duration * cum) / sum);
  }
  times[n - 1] = duration;
  return times;
}

function defaultRailDuration(eyes) {
  let total = 0;
  for (let i = 1; i < eyes.length; i++) total += distance(eyes[i - 1], eyes[i]);
  return total > EPS ? clamp(total / 1.2, 4, 60) : 6;
}

function sceneDiagonal(points, bounds) {
  if (bounds) return length(subtract(bounds.max, bounds.min));
  if (!points.length) return 0;
  const min = [...points[0]];
  const max = [...points[0]];
  for (const p of points) for (let i = 0; i < 3; i++) {
    if (p[i] < min[i]) min[i] = p[i];
    if (p[i] > max[i]) max[i] = p[i];
  }
  return length(subtract(max, min));
}

function cameraPose(eye, target, up, projection) {
  return { eye: [...eye], target: [...target], up: [...up], projection };
}

function buildRail(options, camera, bounds) {
  const items = readCaptureViews(options, options.kindLabel ?? 'generateTour');
  if (!items.length) fail(`${options.kindLabel} 需要真实采集相机 captureViews：没有采集相机时不能把自动路径当作采集路径`);
  const directions = resolveDirections(items, camera, bounds, options.kindLabel);
  const ups = resolveUps(items, camera);
  const projections = resolveProjections(items, camera, options.kindLabel);
  const eyes = items.map((item) => item.eye);
  return { eyes, directions, ups, projections };
}

const builders = {
  capture({ options, camera, bounds, duration }) {
    const rail = buildRail({ ...options, kindLabel: 'capture' }, camera, bounds);
    const finalDuration = duration ?? defaultRailDuration(rail.eyes);
    const times = timeByDistance(rail.eyes, finalDuration);
    const keyframes = rail.eyes.map((eye, i) => ({
      t: times[i],
      camera: cameraPose(eye, add(eye, rail.directions[i]), rail.ups[i], rail.projections[i]),
    }));
    return { keyframes, duration: finalDuration, extras: {} };
  },

  offset({ options, camera, bounds, duration }) {
    const rail = buildRail({ ...options, kindLabel: 'offset' }, camera, bounds);
    const scene = sceneDiagonal([...rail.eyes, ...(camera ? [camera.eye, camera.target] : [])], bounds);
    let offset = options.offset;
    if (offset === undefined) offset = clamp(0.05 * scene, 0.2, 2);
    else {
      offset = readNumber(offset, 'offset');
      if (offset === 0) fail('offset 为 0 时路径仍贴着采集中心；要看侧向偏离请给出非零的 offset');
    }
    const eyes = [];
    let previousSide = null;
    for (let i = 0; i < rail.eyes.length; i++) {
      const up = rail.ups[i];
      let side = cross(rail.directions[i], up);
      if (length(side) <= EPS) {
        // 垂直升降的采集路径没有水平右方向，取与 up 垂直的固定轴。
        side = length(cross(up, [1, 0, 0])) > EPS ? cross(up, [1, 0, 0]) : cross(up, [0, 1, 0]);
      }
      side = normalize3(side, 'offset 的侧向');
      // 切线摆动时保持同一侧，避免偏移路径左右跳。
      if (previousSide && dot(side, previousSide) < 0) side = scale(side, -1);
      previousSide = side;
      eyes.push(add(rail.eyes[i], scale(side, offset)));
    }
    const finalDuration = duration ?? defaultRailDuration(eyes);
    const times = timeByDistance(eyes, finalDuration);
    const keyframes = eyes.map((eye, i) => ({
      t: times[i],
      camera: cameraPose(eye, add(eye, rail.directions[i]), rail.ups[i], rail.projections[i]),
    }));
    return { keyframes, duration: finalDuration, extras: {} };
  },

  orbit({ options, camera, bounds, duration }) {
    if (!camera) fail('orbit 需要 options.camera（绕当前 target 环绕）');
    const centre = camera.target;
    const axis = normalize3(camera.up, 'camera.up');
    const delta = subtract(camera.eye, centre);
    const axial = scale(axis, dot(delta, axis));
    const radial = subtract(delta, axial);
    const radialLength = length(radial);
    let radius = options.radius;
    let radialDirection;
    if (radius === undefined) {
      if (radialLength <= EPS) fail('当前视角正对 target，没有可环绕的水平半径；先改变俯仰角，或显式给出 radius');
      radius = radialLength;
      radialDirection = scale(radial, 1 / radialLength);
    } else {
      radius = readNumber(radius, 'radius');
      if (!(radius > 0)) fail('orbit 的 radius 必须大于 0');
      radialDirection = radialLength > EPS ? scale(radial, 1 / radialLength) : [1, 0, 0];
    }
    const frames = 120;
    const finalDuration = duration ?? 12;
    const keyframes = [];
    for (let i = 0; i <= frames; i++) {
      const angle = (2 * Math.PI * i) / frames;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      // Rodrigues：把径向绕 axis 旋转 angle。
      const rotated = add(
        add(scale(radialDirection, cos), scale(cross(axis, radialDirection), sin)),
        scale(axis, dot(axis, radialDirection) * (1 - cos)),
      );
      const eye = add(add(centre, axial), scale(rotated, radius));
      keyframes.push({
        t: (finalDuration * i) / frames,
        camera: cameraPose(eye, centre, camera.up, camera.projection),
      });
    }
    return { keyframes, duration: finalDuration, extras: {} };
  },

  explore({ options, camera, bounds, duration }) {
    if (!camera) fail('explore 需要 options.camera');
    const seed = readSeed(options.seed);
    const random = makeRandom(seed);
    const views = readCaptureViews(options, 'explore');
    const anchorEyes = views.length ? views.map((view) => view.eye) : [camera.eye];
    const scene = sceneDiagonal([...anchorEyes, camera.eye, camera.target], bounds);
    const radius = options.radius === undefined ? clamp(0.15 * scene, 0.3, 50) : readNumber(options.radius, 'radius');
    if (!(radius > 0)) fail('explore 的 radius 必须大于 0');
    const pathLength = polylineLength(anchorEyes);
    const waypointCount = 5 + Math.floor(random() * 2);
    const waypoints = [];
    for (let i = 0; i < waypointCount; i++) {
      const fraction = waypointCount === 1 ? 0.5 : i / (waypointCount - 1);
      const anchor = polylinePoint(anchorEyes, fraction);
      const tangent = (pathLength > EPS ? polylineTangent(anchorEyes, fraction) : null)
        ?? normalize3(subtract(camera.target, camera.eye), 'explore 的视线');
      const cameraUp = camera.up;
      let side = cross(tangent, cameraUp);
      if (length(side) <= EPS) side = length(cross(cameraUp, [1, 0, 0])) > EPS ? cross(cameraUp, [1, 0, 0]) : cross(cameraUp, [0, 1, 0]);
      side = normalize3(side, 'explore 的侧向');
      const sideways = radius * (0.55 + 0.9 * random()) * (i % 2 === 0 ? 1 : -1);
      const lift = (random() * 2 - 1) * scene * 0.04;
      const ahead = (random() * 2 - 1) * pathLength * 0.02;
      let eye = add(add(anchor, scale(side, sideways)), [0, lift, 0]);
      let target = add(anchor, scale(tangent, ahead));
      if (bounds) {
        const clamped = eye.map((value, axisIndex) => clamp(value, bounds.min[axisIndex], bounds.max[axisIndex]));
        if (distance(clamped, target) > radius * 0.1) eye = clamped;
      }
      waypoints.push({ eye, target });
    }
    const segments = waypointCount - 1;
    const stepsPerSegment = 24;
    const finalDuration = duration ?? 16;
    const keyframes = [];
    for (let segment = 0; segment < segments; segment++) {
      const from = waypoints[segment];
      const to = waypoints[segment + 1];
      for (let step = 0; step < stepsPerSegment; step++) {
        const u = step / stepsPerSegment;
        const eased = u * u * (3 - 2 * u);
        const eye = lerp3(from.eye, to.eye, eased);
        const target = lerp3(from.target, to.target, eased);
        if (distance(eye, target) <= EPS) continue;
        keyframes.push({
          t: (finalDuration * (segment + eased)) / segments,
          camera: cameraPose(eye, target, camera.up, camera.projection),
        });
      }
    }
    const last = waypoints[waypoints.length - 1];
    keyframes.push({ t: finalDuration, camera: cameraPose(last.eye, last.target, camera.up, camera.projection) });
    if (keyframes.length > MAX_KEYFRAMES) fail(`explore 生成 ${keyframes.length} 个关键帧，超过上限 ${MAX_KEYFRAMES}`);
    return { keyframes, duration: finalDuration, extras: { seed } };
  },

  formula({ options, camera, duration }) {
    if (!camera) fail('formula 需要 options.camera（提供投影与默认上方向）');
    const spec = options.formula;
    if (!spec || typeof spec !== 'object' || Array.isArray(spec)) {
      fail('formula 需要 options.formula：{eye:[三个表达式], target? :[三个表达式], parameters?:{...}}');
    }
    const samples = readSamples(options.samples === undefined ? spec.samples : options.samples);
    const parameters = readParameters(spec.parameters);
    const eyeSources = readFormulaTriple(spec.eye, 'formula.eye');
    const targetSources = spec.target === undefined
      ? camera.target.map((value) => String(value))
      : readFormulaTriple(spec.target, 'formula.target');
    const eyeFunctions = eyeSources.map((source, i) => compileFormula(source, `formula.eye[${i}]`, parameters));
    const targetFunctions = targetSources.map((source, i) => compileFormula(source, `formula.target[${i}]`, parameters));
    const finalDuration = duration ?? 10;
    const keyframes = [];
    for (let sample = 0; sample < samples; sample++) {
      const unitTime = sample / (samples - 1);
      const time = finalDuration * unitTime;
      const eye = eyeFunctions.map((evaluate, component) =>
        evaluateFormulaSample(evaluate, parameters, unitTime, sample, samples, `formula.eye[${component}]`, eyeSources[component]));
      const target = targetFunctions.map((evaluate, component) =>
        evaluateFormulaSample(evaluate, parameters, unitTime, sample, samples, `formula.target[${component}]`, targetSources[component]));
      if (distance(eye, target) <= EPS) {
        fail(`公式在采样 ${sample + 1}/${samples}（t=${unitTime.toFixed(4)}）得到 eye 与 target 重合，视线为零`);
      }
      keyframes.push({ t: time, camera: cameraPose(eye, target, camera.up, camera.projection) });
    }
    return {
      keyframes,
      duration: finalDuration,
      extras: { formula: { eye: eyeSources, target: targetSources, parameters: { ...parameters }, samples } },
    };
  },
};

export function generateTour(kind, options = {}) {
  if (typeof kind !== 'string') fail('路径类型必须是字符串');
  if (!KINDS.includes(kind)) fail(`未知路径类型 "${kind}"；支持 ${KINDS.join('、')}`);
  if (!options || typeof options !== 'object' || Array.isArray(options)) fail('generateTour 需要选项对象');
  const camera = options.camera === undefined ? null : readPose(options.camera, 'options.camera');
  const bounds = readBounds(options.bounds);
  const duration = options.duration === undefined ? null : readPositiveDuration(options.duration, 'duration');
  const built = builders[kind]({ options, camera, bounds, duration });
  const document = {
    schema: SCHEMA,
    space: SPACE,
    kind,
    keyframes: built.keyframes,
    duration: built.duration,
    ...built.extras,
  };
  return normalizeTour(document);
}

// ---------------------------------------------------------------------------
// explore 的确定性取样

function readSeed(value) {
  if (value === undefined) return 1;
  if (!Number.isSafeInteger(value) || value < 0 || value > 0xffffffff) fail('seed 必须是 0 到 4294967295 之间的整数');
  return value;
}

function makeRandom(seed) {
  let state = seed >>> 0;
  return function random() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function polylineLength(points) {
  let total = 0;
  for (let i = 1; i < points.length; i++) total += distance(points[i - 1], points[i]);
  return total;
}

function polylinePoint(points, fraction) {
  if (points.length === 1) return [...points[0]];
  let total = 0;
  const lengths = [];
  for (let i = 1; i < points.length; i++) {
    const d = distance(points[i - 1], points[i]);
    lengths.push(d);
    total += d;
  }
  if (total <= EPS) return [...points[0]];
  let remaining = clamp(fraction, 0, 1) * total;
  for (let i = 0; i < lengths.length; i++) {
    if (remaining <= lengths[i] || i === lengths.length - 1) {
      const u = lengths[i] > 0 ? clamp(remaining / lengths[i], 0, 1) : 0;
      return lerp3(points[i], points[i + 1], u);
    }
    remaining -= lengths[i];
  }
  return [...points[points.length - 1]];
}

function polylineTangent(points, fraction) {
  const delta = 0.01;
  const before = polylinePoint(points, clamp(fraction - delta, 0, 1));
  const after = polylinePoint(points, clamp(fraction + delta, 0, 1));
  const direction = subtract(after, before);
  if (length(direction) <= EPS) return null;
  return normalize3(direction, 'explore 的路径切线');
}

// ---------------------------------------------------------------------------
// formula：手写词法/语法分析，只求值数字。绝不使用 eval/Function，也不接受属性访问或函数定义。

function tokenizeFormula(source, label) {
  const tokens = [];
  let i = 0;
  while (i < source.length) {
    const ch = source[i];
    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') {
      i++;
      continue;
    }
    if (/[0-9]/.test(ch) || (ch === '.' && /[0-9]/.test(source[i + 1] ?? ''))) {
      const match = /^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/.exec(source.slice(i));
      const value = Number(match[0]);
      if (!Number.isFinite(value)) fail(`${label} 第 ${i + 1} 个字符处的数字 ${match[0]} 不是有限数`);
      tokens.push({ type: 'number', value, pos: i });
      i += match[0].length;
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      const match = /^[A-Za-z_][A-Za-z0-9_]*/.exec(source.slice(i));
      tokens.push({ type: 'name', value: match[0], pos: i });
      i += match[0].length;
      continue;
    }
    if ('+-*/^(),'.includes(ch)) {
      tokens.push({ type: 'op', value: ch, pos: i });
      i++;
      continue;
    }
    fail(`${label} 第 ${i + 1} 个字符 ${describe(ch)} 不在公式语法内（只接受数字、t、pi、参数名、+ - * / ^、括号和 sin/cos 等函数）`);
  }
  tokens.push({ type: 'end', pos: source.length });
  return tokens;
}

function compileFormula(source, label, parameters) {
  const tokens = tokenizeFormula(source, label);
  let position = 0;
  let depth = 0;

  const peek = () => tokens[position];
  const next = () => tokens[position++];
  const isOp = (value) => peek().type === 'op' && peek().value === value;
  const failAt = (token, message) => fail(`${label} 在位置 ${token.pos + 1} ${message}`);

  function enter() {
    depth++;
    if (depth > FORMULA_MAX_DEPTH) fail(`${label} 嵌套超过 ${FORMULA_MAX_DEPTH} 层`);
  }
  function leave() {
    depth--;
  }

  function parseAdd() {
    let node = parseMultiply();
    while (isOp('+') || isOp('-')) {
      const op = next().value;
      node = { type: 'binary', op, left: node, right: parseMultiply() };
    }
    return node;
  }

  function parseMultiply() {
    let node = parseUnary();
    while (isOp('*') || isOp('/')) {
      const op = next().value;
      node = { type: 'binary', op, left: node, right: parseUnary() };
    }
    return node;
  }

  function parseUnary() {
    enter();
    if (isOp('+')) {
      next();
      const node = parseUnary();
      leave();
      return node;
    }
    if (isOp('-')) {
      next();
      const node = { type: 'negate', argument: parseUnary() };
      leave();
      return node;
    }
    const node = parsePower();
    leave();
    return node;
  }

  function parsePower() {
    const base = parseAtom();
    if (isOp('^')) {
      next();
      return { type: 'binary', op: '^', left: base, right: parseUnary() };
    }
    return base;
  }

  function parseAtom() {
    const token = peek();
    if (token.type === 'number') {
      next();
      return { type: 'number', value: token.value };
    }
    if (token.type === 'name') {
      next();
      if (isOp('(')) {
        const definition = FORMULA_FUNCTIONS.get(token.value);
        if (!definition) failAt(token, `调用了不支持的函数 ${describe(token.value)}；只支持 ${[...FORMULA_FUNCTIONS.keys()].join('、')}`);
        next();
        enter();
        const args = [];
        if (!isOp(')')) {
          args.push(parseAdd());
          while (isOp(',')) {
            next();
            args.push(parseAdd());
          }
        }
        if (!isOp(')')) failAt(peek(), '的括号没有闭合');
        next();
        leave();
        if (args.length !== definition.arity) failAt(token, `的函数 ${token.value} 需要 ${definition.arity} 个参数，实际 ${args.length} 个`);
        return { type: 'call', name: token.value, args };
      }
      if (token.value === 'pi') return { type: 'number', value: Math.PI };
      if (token.value === 't') return { type: 'time' };
      if (Object.prototype.hasOwnProperty.call(parameters, token.value)) return { type: 'parameter', name: token.value };
      if (FORMULA_FUNCTIONS.has(token.value)) failAt(token, `的函数 ${token.value} 需要括号，例如 ${token.value}(t)`);
      failAt(token, `含未知名称 ${describe(token.value)}；可用 t、pi 和参数 ${Object.keys(parameters).join('、') || '（无）'}`);
    }
    if (isOp('(')) {
      next();
      enter();
      const node = parseAdd();
      if (!isOp(')')) failAt(peek(), '缺少右括号 )');
      next();
      leave();
      return node;
    }
    failAt(token, `需要数字、名称或括号，实际是 ${token.type === 'end' ? '表达式结尾' : describe(token.value)}`);
  }

  const tree = parseAdd();
  if (peek().type !== 'end') failAt(peek(), `后有多余内容 ${describe(peek().value)}（缺少运算符？）`);
  return (time, values) => evaluateFormula(tree, time, values);
}

function evaluateFormula(node, time, values) {
  switch (node.type) {
    case 'number':
      return node.value;
    case 'time':
      return time;
    case 'parameter':
      return values[node.name];
    case 'negate':
      return -evaluateFormula(node.argument, time, values);
    case 'binary': {
      const a = evaluateFormula(node.left, time, values);
      const b = evaluateFormula(node.right, time, values);
      switch (node.op) {
        case '+': return a + b;
        case '-': return a - b;
        case '*': return a * b;
        case '/': return a / b;
        case '^': return Math.pow(a, b);
        default: fail(`内部错误：未知运算符 ${node.op}`);
      }
      break;
    }
    case 'call': {
      const args = node.args.map((argument) => evaluateFormula(argument, time, values));
      return FORMULA_FUNCTIONS.get(node.name).fn(...args);
    }
    default:
      fail(`内部错误：未知公式节点 ${node.type}`);
  }
}

function evaluateFormulaSample(evaluate, parameters, time, sample, samples, label, source) {
  const value = evaluate(time, parameters);
  if (!Number.isFinite(value)) {
    fail(`公式 ${label} = "${source}" 在采样 ${sample + 1}/${samples}（t=${time.toFixed(4)}）得到 ${value}，不是有限数`);
  }
  if (Math.abs(value) > MAX_ABS) {
    fail(`公式 ${label} = "${source}" 在采样 ${sample + 1}/${samples}（t=${time.toFixed(4)}）得到 ${value}，超出浮点显示范围`);
  }
  return value;
}

function readSamples(value) {
  if (value === undefined) return 121;
  if (!Number.isSafeInteger(value)) fail('samples 必须是整数');
  if (value < 2 || value > FORMULA_MAX_SAMPLES) fail(`samples 必须在 2 到 ${FORMULA_MAX_SAMPLES} 之间，实际是 ${value}`);
  return value;
}

function readFormulaSource(value, where) {
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) fail(`${where} 不是有限数`);
    return String(value);
  }
  if (typeof value !== 'string') fail(`${where} 必须是公式字符串，实际是 ${describe(value)}`);
  const source = value.trim();
  if (!source) fail(`${where} 不能为空`);
  if (source.length > FORMULA_MAX_SOURCE) fail(`${where} 有 ${source.length} 个字符，超过上限 ${FORMULA_MAX_SOURCE}`);
  return source;
}

function readFormulaTriple(value, where) {
  if (!Array.isArray(value) || value.length !== 3) fail(`${where} 必须是三个分量的数组，例如 ["3*cos(2*pi*t)","1.6","3*sin(2*pi*t)"]`);
  return value.map((source, i) => readFormulaSource(source, `${where}[${i}]`));
}

function readParameters(value) {
  if (value === undefined) return {};
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail('formula.parameters 必须是 {名称: 数值} 对象');
  const keys = Object.keys(value);
  if (keys.length > FORMULA_MAX_PARAMETERS) fail(`formula.parameters 有 ${keys.length} 个参数，超过上限 ${FORMULA_MAX_PARAMETERS}`);
  const out = {};
  for (const key of keys) {
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) fail(`formula.parameters 的参数名 ${describe(key)} 不是合法名称（字母/下划线开头，只含字母、数字、下划线）`);
    if (key === 't' || key === 'pi') fail(`formula.parameters 不能使用保留名 ${describe(key)}`);
    if (FORMULA_FUNCTIONS.has(key)) fail(`formula.parameters 不能使用函数名 ${describe(key)} 作参数`);
    const raw = value[key];
    if (typeof raw !== 'number' || !Number.isFinite(raw)) fail(`formula.parameters.${key} 必须是有限数`);
    if (Math.abs(raw) > MAX_ABS) fail(`formula.parameters.${key} 超出浮点显示范围：${raw}`);
    out[key] = raw;
  }
  return out;
}
