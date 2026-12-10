// 轨迹设计面板（studio-tour.mjs）。给人和 AI 共用：按钮、键盘和 action 走同一套逻辑。
//
// 分工：
// - 路径文档、时间轴、面板 DOM 在这里；相机怎么动由 tour-core.mjs（viewer-tour/v1）决定。
// - 相机是 {eye, target, up, projection}，与 tour-core 完全一致；左右联动由窗口主负责，
//   面板只对一侧调用 host.apply(pose, 'left' | 'right')。
// - 场景身份写进文档的 scene 字段：换场景后旧路径只保留、不自动套用。
//
// 文档坐标是显示坐标（Y-up，右手 GL），keyframes[].t 是秒（tour-core 的约定）。
// 距离与采集相机同一坐标系，单位是场景单位，不是米；它只表示位移，不代表该处被观测到。

import { generateTour, validateTour, sampleTour, captureDistance } from './tour-core.mjs';

const SCHEMA = 'viewer-tour/v1';
const SPACE = 'display-y-up';
const SIDES = ['left', 'right'];
const MAX_DURATION = 3600;
const MIN_DURATION = 0.2;

// 类型名沿用 tour-core 的 kind；track 只是对外的别名。
const KINDS = [
  ['capture', '沿采集轨迹'],
  ['offset', '侧向偏离'],
  ['orbit', '绕当前点'],
  ['explore', '自动探索'],
  ['formula', '数学曲线'],
];
const KIND_LABEL = Object.fromEntries(KINDS);
KIND_LABEL.manual = '手动关键帧';
KIND_LABEL.custom = '自定义路径';
const KIND_ALIAS = { track: 'capture', path: 'capture', sides: 'offset', math: 'formula', random: 'explore', circle: 'orbit' };

const CSS_URL = new URL('./studio-tour.css', import.meta.url);

// ---------------------------------------------------------------------------
// 小工具与错误

// 命令失败一律抛异常（带 code），命令行调用会拿到非零回执；面板内部捕获后显示原因。
class PanelError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'PanelError';
    this.code = code;
  }
}

function fail(code, message) {
  throw new PanelError(code, message);
}

function el(tag, props, ...children) {
  const node = document.createElement(tag);
  if (props) {
    for (const [key, value] of Object.entries(props)) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key === 'text') node.textContent = String(value);
      else if (key === 'value') node.value = value;
      else if (key.startsWith('on') && typeof value === 'function') node.addEventListener(key.slice(2).toLowerCase(), value);
      else if (value === true) node.setAttribute(key, '');
      else node.setAttribute(key, String(value));
    }
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function clamp(value, lo, hi) {
  return value < lo ? lo : value > hi ? hi : value;
}

function finite(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function vec3(value) {
  if (Array.isArray(value) && value.length === 3 && value.every(finite)) return [value[0], value[1], value[2]];
  if (value && typeof value === 'object') {
    if (finite(value.x) && finite(value.y) && finite(value.z)) return [value.x, value.y, value.z];
    if (typeof value.toArray === 'function') {
      const out = value.toArray();
      if (Array.isArray(out) && out.length === 3 && out.every(finite)) return [out[0], out[1], out[2]];
    }
  }
  return null;
}

function dist3(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function fmtSeconds(value) {
  if (!finite(value)) return '0.0';
  return value >= 60 ? `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, '0')}` : value.toFixed(1);
}

// 场景单位：和点云同一坐标系，这里没有米制标定，不换算成米。
function fmtUnits(value) {
  if (!finite(value)) return '—';
  if (value >= 100) return `${Math.round(value)}`;
  if (value >= 10) return value.toFixed(1);
  return value.toFixed(2);
}

function nextId(prefix) {
  nextId.n = (nextId.n || 0) + 1;
  return `${prefix}-${Date.now().toString(36)}-${nextId.n.toString(36)}`;
}

// ---------------------------------------------------------------------------
// 相机适配：host 的相机就是 core 的 pose

// 读的时候容忍 {position, lookAt} 这类别名（窗口主可能中途改过），写回一律用 core 的字段。
function readHostCamera(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const eye = vec3(raw.eye) || vec3(raw.position);
  let target = vec3(raw.target) || vec3(raw.lookAt) || vec3(raw.center);
  const up = vec3(raw.up) || [0, 1, 0];
  if (!eye) return null;
  if (!target) {
    const forward = vec3(raw.forward) || vec3(raw.direction);
    if (!forward) return null;
    target = [eye[0] + forward[0], eye[1] + forward[1], eye[2] + forward[2]];
  }
  if (dist3(eye, target) < 1e-6) return null;
  return { eye, target, up, projection: readHostProjection(raw) };
}

function readHostProjection(raw) {
  const value = raw.projection;
  if (value && typeof value === 'object') {
    if (value.kind === 'calibrated' && Array.isArray(value.K) && Array.isArray(value.resolution)) {
      return { kind: 'calibrated', K: value.K, resolution: value.resolution };
    }
    if (value.kind === 'perspective' && finite(value.fovY) && value.fovY > 0) {
      return { kind: 'perspective', fovY: value.fovY };
    }
  }
  if (Array.isArray(raw.K) && Array.isArray(raw.resolution)) {
    return { kind: 'calibrated', K: raw.K, resolution: raw.resolution };
  }
  if (finite(raw.fovY) && raw.fovY > 0) return { kind: 'perspective', fovY: raw.fovY };
  return { kind: 'perspective', fovY: 60 };
}

function toCorePose(camera) {
  return { eye: [...camera.eye], target: [...camera.target], up: [...camera.up], projection: camera.projection };
}

// ---------------------------------------------------------------------------
// 场景身份

function sceneKeyOf(asset) {
  if (asset === undefined || asset === null) return '';
  if (typeof asset === 'string') return asset;
  if (typeof asset === 'number') return String(asset);
  if (typeof asset === 'object') {
    for (const key of ['id', 'slug', 'key', 'path', 'name', 'title', 'label']) {
      if (typeof asset[key] === 'string' && asset[key]) return asset[key];
    }
    try {
      return JSON.stringify(asset, Object.keys(asset).sort()).slice(0, 240);
    } catch {
      return '';
    }
  }
  return '';
}

function sceneLabelOf(asset) {
  if (typeof asset === 'string') return asset.split('/').filter(Boolean).pop() || asset;
  if (asset && typeof asset === 'object') {
    for (const key of ['name', 'title', 'label', 'slug', 'path', 'id']) {
      if (typeof asset[key] === 'string' && asset[key]) return asset[key].split('/').filter(Boolean).pop() || asset[key];
    }
  }
  return '未命名场景';
}

// ---------------------------------------------------------------------------
// 面板

export function createTourPanel(container, host, options) {
  if (!container) throw new Error('createTourPanel 需要一个容器元素');
  if (!host || typeof host.current !== 'function' || typeof host.apply !== 'function') {
    throw new Error('createTourPanel 需要 host.current / host.apply');
  }
  ensureStyle();

  const report = (error) => {
    try {
      if (typeof host.reportError === 'function') host.reportError(error);
    } catch {
      /* host 自己的错误处理不应打断面板 */
    }
  };
  // detail.origin 区分人工操作和 AI 调用，避免同一动作被记两次。
  const notify = (kind, detail, origin) => {
    try {
      if (typeof host.notify === 'function') host.notify(kind, { ...(detail || {}), origin: origin || 'auto' });
    } catch {
      /* 记录失败不影响操作 */
    }
  };

  // ---- 状态 -------------------------------------------------------------
  let tour = null;              // 已通过 validateTour 的文档（viewer-tour/v1）
  let source = 'empty';         // empty | generated | edited | imported | kept
  let side = 'left';            // 当前操作侧；左右联动由窗口主做
  let time = 0;                 // 秒
  let playing = false;
  let speed = 1;
  let loop = true;
  let snapshot = null;          // { key, label, camera, captureViews, bounds, views, spacing, side }
  let lastPose = null;
  let applying = false;
  let rafId = 0;
  let lastTick = 0;
  let lastUi = 0;
  let lastDist = 0;
  let manualAt = -1e9; // 首次人工操作不能被 400ms 去抖吞掉
  let errorTimer = 0;
  let listSignature = '';
  const kept = new Map();       // 场景 key -> 该场景最近一条路径；只保留，不自动套用

  const ui = build();
  container.replaceChildren(ui.root);
  bind();
  refreshSnapshot();
  fillFormulaInputs(formulaTemplate());
  render();

  // ---- host 读取 --------------------------------------------------------
  function readCurrent(forSide) {
    // 显式给了侧就问那一侧；没给就问 host 当前操作侧。绝不拿本地旧值猜。
    const arg = SIDES.includes(forSide) ? forSide : undefined;
    try {
      return host.current(arg) || null;
    } catch {
      // 画面未就绪、视口已关闭都是正常状态，不弹错误；等下一次刷新。
      return null;
    }
  }

  function normalizeViews(raw) {
    const list = Array.isArray(raw) ? raw : [];
    const eyes = [];
    for (const view of list) {
      let point = null;
      if (Array.isArray(view)) point = vec3(view);
      else if (view && typeof view === 'object') point = vec3(view.eye) || vec3(view.position) || vec3(view.center);
      if (point) eyes.push(point);
    }
    return eyes;
  }

  // 采集相机的典型间距：只用于判断“离采集位置远不远”，不是几何真值。
  function viewSpacing(eyes) {
    if (eyes.length < 2) return 0;
    const stride = Math.max(1, Math.ceil(eyes.length / 160));
    const sample = [];
    for (let i = 0; i < eyes.length; i += stride) sample.push(eyes[i]);
    const nearest = [];
    for (const point of sample) {
      let best = Infinity;
      for (const other of eyes) {
        if (other === point) continue;
        const d = dist3(point, other);
        if (d > 0 && d < best) best = d;
      }
      if (best < Infinity) nearest.push(best);
    }
    if (!nearest.length) return 0;
    nearest.sort((a, b) => a - b);
    return nearest[Math.floor(nearest.length / 2)];
  }

  function refreshSnapshot(explicitSide) {
    const current = readCurrent(explicitSide);
    if (!current) {
      snapshot = null;
      return snapshot;
    }
    const key = sceneKeyOf(current.asset);
    const views = normalizeViews(current.captureViews);
    const reuse = snapshot && snapshot.key === key && snapshot.captureViews === current.captureViews;
    const reported = SIDES.includes(current.side) ? current.side
      : SIDES.includes(explicitSide) ? explicitSide : side;
    snapshot = {
      key,
      label: sceneLabelOf(current.asset),
      rawCamera: current.camera,
      camera: readHostCamera(current.camera),
      captureViews: Array.isArray(current.captureViews) ? current.captureViews : [],
      bounds: current.bounds,
      views: reuse ? snapshot.views : views,
      spacing: reuse ? snapshot.spacing : viewSpacing(views),
      side: reported,
    };
    // 读到的这一侧就是接下来写的那一侧。
    side = reported;
    return snapshot;
  }

  function handleSceneChange(before, after) {
    const wasPlaying = playing;
    if (wasPlaying) stopPlay();
    let staleNow = false;
    if (tour && tour.scene && tour.scene.key && tour.scene.key !== after && snapshot && tour.side === snapshot.side) {
      // 旧路径不套新场景：只标记，等用户或 AI 显式载入。
      lastPose = null;
      staleNow = true;
    }
    notify('tour-scene-change', {
      before,
      after,
      label: snapshot ? snapshot.label : '',
      stale: staleNow,
      kept: kept.has(after),
    });
    render();
    if (staleNow) showNote(`已换到「${snapshot ? snapshot.label : '新场景'}」：当前路径属于其他场景，已停住，不套用。`, 'warn');
  }

  function sceneKeyForSide(sideId) {
    if (snapshot && snapshot.side === sideId) return snapshot.key;
    const current = readCurrent(sideId);
    return current ? sceneKeyOf(current.asset) : '';
  }

  // 只看路径自己那一侧的场景，切到另一侧不会误判旧路径。
  function isStale() {
    if (!tour || !tour.scene || !tour.scene.key) return false;
    const key = sceneKeyForSide(SIDES.includes(tour.side) ? tour.side : side);
    return !!key && key !== tour.scene.key;
  }

  function hasViews() {
    return !!(snapshot && snapshot.views && snapshot.views.length);
  }

  // 最近采集相机：只表示“离采集位置多远”，不代表该处被观测到。
  function nearestView() {
    const pose = playing && lastPose ? lastPose : snapshot && snapshot.camera ? snapshot.camera : lastPose;
    if (!pose || !snapshot || !snapshot.views.length) return { distance: null, index: null };
    const eye = pose.eye || pose;
    let best = Infinity;
    let index = -1;
    for (let i = 0; i < snapshot.views.length; i++) {
      const d = dist3(eye, snapshot.views[i]);
      if (d < best) {
        best = d;
        index = i;
      }
    }
    let value = best === Infinity ? null : best;
    try {
      const core = captureDistance(eye, snapshot.captureViews);
      if (finite(core) && core !== Infinity) value = core;
    } catch {
      /* 采集相机格式异常时退回自算值 */
    }
    return { distance: value, index: index >= 0 ? index : null };
  }

  // 只是“离采集位置远近”，不要读成覆盖率，更不能当作几何真值。
  function proximityOf(distance) {
    if (!snapshot || !snapshot.views.length) return 'unknown';
    if (!finite(distance)) return 'unknown';
    const spacing = snapshot.spacing > 0 ? snapshot.spacing : 1;
    if (distance <= Math.max(2.5, 3 * spacing)) return 'near';
    if (distance <= Math.max(6, 8 * spacing)) return 'edge';
    return 'far';
  }

  // ---- 应用与播放 -------------------------------------------------------
  function pushPose(pose, forSide) {
    if (!pose) return;
    const camera = { eye: [...pose.eye], target: [...pose.target], up: [...pose.up], projection: pose.projection };
    const valid = [camera.eye, camera.target, camera.up].every((v) => Array.isArray(v) && v.length === 3 && v.every(finite));
    if (!valid) fail('invalid-pose', '内部错误：生成的相机不是三组有限数，拒绝写入视口。');
    applying = true;
    try {
      host.apply(camera, SIDES.includes(forSide) ? forSide : side);
    } catch (error) {
      // 视口拒绝这一帧时必须让命令失败，不能报成功。
      throw new PanelError('apply-failed', `视口拒绝了这一帧：${error && error.message ? error.message : error}`);
    } finally {
      applying = false;
    }
    lastPose = pose;
  }

  function applyAt(seconds) {
    if (!tour) return;
    let pose;
    try {
      pose = sampleTour(tour, clamp(seconds, 0, tour.duration));
    } catch (error) {
      fail('sample-failed', `这一帧取不到相机：${error.message}`);
    }
    pushPose(pose, side);
  }

  function startPlay(from, origin) {
    if (!tour) fail('empty', '还没有路径，先生成或添加关键帧。');
    if (isStale()) fail('stale', '当前路径属于其他场景，先重置或载入本场景的路径。');
    if (from !== undefined && finite(from)) time = clamp(from, 0, tour.duration);
    if (time >= tour.duration - 1e-6) time = 0;
    playing = true;
    lastTick = performance.now();
    lastUi = 0;
    cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(tick);
    notify('tour-play', { side, speed, time: round(time) }, origin);
    render();
    return ok({});
  }

  function stopPlay() {
    const was = playing;
    playing = false;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
    return was;
  }

  function tick(now) {
    if (!playing || !tour) return;
    const dt = Math.max(0, (now - lastTick) / 1000);
    lastTick = now;
    time += dt * speed;
    if (time >= tour.duration) {
      if (loop) {
        time = tour.duration > 0 ? time % tour.duration : 0;
      } else {
        time = tour.duration;
        stopPlay();
        try {
          applyAt(time);
        } catch (error) {
          report(error);
          showNote(error && error.message ? error.message : String(error), 'error');
        }
        render();
        return;
      }
    }
    try {
      applyAt(time);
    } catch (error) {
      stopPlay();
      report(error);
      showNote(error && error.message ? error.message : String(error), 'error');
      render();
      return;
    }
    if (now - lastUi > 60) {
      lastUi = now;
      renderTime();
      if (now - lastDist > 240) {
        lastDist = now;
        renderMeta();
      }
    }
    rafId = requestAnimationFrame(tick);
  }

  // ---- 文档 -------------------------------------------------------------
  function validateDoc(input) {
    try {
      return validateTour(input);
    } catch (error) {
      fail('invalid-tour', `路径校验未通过：${error.message}`);
    }
    return null;
  }

  // 统一入口：场景检查 -> 校验 -> 采纳 -> 保留 -> 应用首帧。
  function setDoc(input, from, flags) {
    const opts = flags || {};
    if (typeof input === 'string') {
      try {
        input = JSON.parse(input);
      } catch (error) {
        fail('invalid-json', `JSON 解析失败：${error.message}`);
      }
    }
    if (!input || typeof input !== 'object' || Array.isArray(input)) fail('invalid-tour', '路径文档必须是对象。');
    const raw = input.tour && typeof input.tour === 'object' ? input.tour : input;
    if (!Array.isArray(raw.keyframes) || raw.keyframes.length === 0) {
      fail('invalid-tour', '路径文档缺少 keyframes（数组且至少一帧）。');
    }
    const wantedSide = SIDES.includes(raw.side) ? raw.side : SIDES.includes(opts.side) ? opts.side : undefined;
    refreshSnapshot(wantedSide);
    const currentKey = snapshot ? snapshot.key : '';
    const declared = raw.scene && typeof raw.scene === 'object' ? raw.scene.key : undefined;
    if (declared && currentKey && declared !== currentKey) {
      notify('tour-stale-guard', { reason: 'scene-mismatch', declared, current: currentKey }, opts.origin);
      fail('scene-mismatch', `这份路径属于「${raw.scene.label || declared}」，与当前场景不符；换场景的旧路径不会自动套用。`);
    }
    const candidate = { ...raw, keyframes: raw.keyframes };
    if (raw.scene && typeof raw.scene === 'object') candidate.scene = { ...raw.scene };
    if (!candidate.scene && currentKey) candidate.scene = { key: currentKey, label: snapshot.label };
    // 写入的侧必须与刚才读取、校验场景的侧一致，避免左读右写。
    candidate.side = snapshot && SIDES.includes(snapshot.side) ? snapshot.side
      : SIDES.includes(candidate.side) ? candidate.side : side;
    candidate.loop = candidate.loop !== false;
    candidate.title = typeof candidate.title === 'string' && candidate.title ? candidate.title : KIND_LABEL[candidate.kind] || '自定义路径';
    candidate.id = typeof candidate.id === 'string' && candidate.id ? candidate.id : nextId('tour');
    candidate.createdAt = typeof candidate.createdAt === 'string' ? candidate.createdAt : new Date().toISOString();
    tour = validateDoc(candidate);
    source = from || 'kept';
    side = SIDES.includes(tour.side) ? tour.side : side;
    loop = tour.loop !== false;
    time = opts.keepTime ? clamp(time, 0, tour.duration) : 0;
    if (tour.scene && tour.scene.key) kept.set(tour.scene.key, tour);
    applyAt(time);
    render();
    return ok({ keyframes: tour.keyframes.length, duration: round(tour.duration) });
  }

  function generate(args, origin) {
    const kind = normalizeKind(args.kind);
    if (!kind) fail('invalid-args', `未知路径类型 ${args.kind}。`);
    // 新建路径：显式 side 优先，否则用 host 当前活动栏。绝不沿用旧路径的侧，
    // 否则“在左栏生成过路径、切到右栏再生成”会又把右栏相机写到左栏。
    const wanted = SIDES.includes(args.side) ? args.side : undefined;
    refreshSnapshot(wanted);
    if (!snapshot || !snapshot.camera) fail('not-ready', '视口还没有可用的相机，等场景载入后再生成。');
    const duration = numberArg(args.duration);
    if (duration !== undefined && !(duration > 0 && duration <= MAX_DURATION)) {
      fail('invalid-args', `时长必须在 ${MIN_DURATION}–${MAX_DURATION} 秒之间。`);
    }
    const coreOptions = {
      camera: toCorePose(snapshot.camera),
      captureViews: snapshot.captureViews,
      bounds: snapshot.bounds,
      duration: duration === undefined ? (tour && tour.duration ? tour.duration : undefined) : duration,
      offset: numberArg(args.offset) ?? numberArg(ui.offset.value),
      radius: numberArg(args.radius) ?? numberArg(ui.radius.value),
      seed: numberArg(args.seed) ?? (ui.seed.value === '' ? undefined : Number(ui.seed.value)),
      samples: numberArg(args.samples) ?? (ui.samples.value === '' ? undefined : Number(ui.samples.value)),
    };
    if (coreOptions.offset !== undefined && coreOptions.offset === 0) {
      fail('invalid-args', '侧向偏离为 0 时路径仍贴着采集中心；要给非零的偏离距离。');
    }
    if (kind === 'formula') coreOptions.formula = readFormula(args);
    let generated;
    try {
      generated = generateTour(kind, coreOptions);
    } catch (error) {
      const message = error && error.message ? error.message : String(error);
      const code = /采集相机|captureViews/.test(message) ? 'no-capture' : 'core-error';
      fail(code, message);
    }
    const result = setDoc({
      ...generated,
      title: typeof args.title === 'string' && args.title ? args.title : KIND_LABEL[kind],
      side,
      loop,
    }, 'generated', { origin });
    notify('tour-generate', { kind, side, duration: round(tour.duration), keyframes: tour.keyframes.length }, origin);
    if (kind === 'formula') fillFormulaInputs(tour.formula);
    return result;
  }

  function readFormula(args) {
    const raw = args.formula && typeof args.formula === 'object' && !Array.isArray(args.formula)
      ? args.formula
      : { eye: ui.fEye.map((input) => input.value.trim()), target: ui.fTarget.map((input) => input.value.trim()) };
    const eye = raw.eye;
    const target = raw.target;
    if (!Array.isArray(eye) || eye.length !== 3 || eye.some((item) => typeof item !== 'string' || !item.trim())) {
      fail('invalid-formula', '公式的 eye 需要三个非空表达式（X/Y/Z）。');
    }
    if (target !== undefined && (!Array.isArray(target) || target.length !== 3 || target.some((item) => typeof item !== 'string' || !item.trim()))) {
      fail('invalid-formula', '公式的 target 需要三个非空表达式（X/Y/Z）。');
    }
    let parameters = {};
    const rawParameters = raw.parameters !== undefined ? raw.parameters : ui.fParams.value.trim();
    if (typeof rawParameters === 'string') {
      if (rawParameters) {
        try {
          parameters = JSON.parse(rawParameters);
        } catch (error) {
          fail('invalid-formula', `参数不是合法 JSON：${error.message}`);
        }
      }
    } else if (rawParameters && typeof rawParameters === 'object') {
      parameters = rawParameters;
    }
    if (!parameters || typeof parameters !== 'object' || Array.isArray(parameters)) {
      fail('invalid-formula', '参数必须是 JSON 对象，例如 {"r": 3}。');
    }
    return { eye: eye.map((item) => item.trim()), target: (target || []).map((item) => item.trim()), parameters };
  }

  // 模板从当前相机出发：eye 绕当前点、target 用当前 target，不把人扔到原点。
  function formulaTemplate() {
    const camera = snapshot && snapshot.camera;
    const base = camera || { eye: [0, 1.6, 0], target: [0, 1.2, -3] };
    const [ex, ey, ez] = base.eye;
    const [tx, ty, tz] = base.target;
    return {
      eye: [`${round(ex)} + r*cos(2*pi*t)`, `${round(ey)}`, `${round(ez)} + r*sin(2*pi*t)`],
      target: [`${round(tx)}`, `${round(ty)}`, `${round(tz)}`],
      parameters: { r: 3 },
    };
  }

  function fillFormulaInputs(formula) {
    const spec = formula && Array.isArray(formula.eye) ? formula : formulaTemplate();
    const eye = spec.eye || [];
    const target = spec.target || [];
    ui.fEye.forEach((input, i) => { input.value = eye[i] === undefined ? '' : String(eye[i]); });
    ui.fTarget.forEach((input, i) => { input.value = target[i] === undefined ? '' : String(target[i]); });
    if (spec.parameters && typeof spec.parameters === 'object') ui.fParams.value = JSON.stringify(spec.parameters);
  }

  function addKeyframe(atSeconds, origin, explicitSide) {
    if (isStale()) fail('stale', '当前路径属于其他场景，先重置或载入本场景的路径。');
    // 新建路径时用当前活动栏；编辑已有路径时用路径所属栏。读哪侧就写哪侧。
    if (!tour) refreshSnapshot(SIDES.includes(explicitSide) ? explicitSide : undefined);
    else refreshSnapshot(SIDES.includes(explicitSide) ? explicitSide : tour.side);
    if (!snapshot || !snapshot.camera) fail('not-ready', '视口还没有可用的相机。');
    const pose = toCorePose(snapshot.camera);
    const t = atSeconds === undefined ? time : clamp(atSeconds, 0, tour ? tour.duration : 8);
    if (!tour) {
      const first = { schema: SCHEMA, space: SPACE, kind: 'manual', title: KIND_LABEL.manual, side, loop, duration: 8, keyframes: [{ t: 0, camera: pose }] };
      setDoc(first, 'edited', { origin });
      notify('tour-keyframe', { op: 'add', keyframes: tour.keyframes.length, time: 0 }, origin);
      return ok({ keyframes: tour.keyframes.length });
    }
    const frames = tour.keyframes.map((frame) => ({ t: frame.t, camera: frame.camera }));
    const near = frames.findIndex((frame) => Math.abs(frame.t - t) < 0.05);
    let op = 'add';
    if (near >= 0) {
      frames[near] = { t: frames[near].t, camera: pose };
      op = 'replace';
    } else {
      frames.push({ t, camera: pose });
      frames.sort((a, b) => a.t - b.t);
    }
    setDoc({ ...tour, side, keyframes: frames }, 'edited', { keepTime: true, origin });
    notify('tour-keyframe', { op, keyframes: tour.keyframes.length, time: round(t) }, origin);
    return ok({ keyframes: tour.keyframes.length, time: round(t) });
  }

  function removeKeyframe(indexOrTime, origin) {
    if (!tour) fail('empty', '还没有路径。');
    if (isStale()) fail('stale', '当前路径属于其他场景，先重置或载入本场景的路径。');
    const frames = tour.keyframes.map((frame) => ({ t: frame.t, camera: frame.camera }));
    let index = -1;
    if (typeof indexOrTime === 'number' && Number.isInteger(indexOrTime) && indexOrTime >= 0 && indexOrTime < frames.length) {
      index = indexOrTime;
    } else {
      const target = finite(indexOrTime) ? indexOrTime : time;
      let best = Infinity;
      frames.forEach((frame, i) => {
        const d = Math.abs(frame.t - target);
        if (d < best) {
          best = d;
          index = i;
        }
      });
    }
    if (index < 0 || index >= frames.length) fail('invalid-args', '没有可移除的关键帧。');
    const removedT = frames[index].t;
    frames.splice(index, 1);
    if (!frames.length) {
      tour = null;
      source = 'empty';
      time = 0;
      lastPose = null;
      render();
      notify('tour-keyframe', { op: 'remove', keyframes: 0, time: round(removedT) }, origin);
      return ok({ keyframes: 0 });
    }
    // 首帧必须 t=0：把整条时间轴前移。
    const shift = frames[0].t;
    if (shift > 0) for (const frame of frames) frame.t = Math.max(0, frame.t - shift);
    setDoc({ ...tour, keyframes: frames }, 'edited', { keepTime: true, origin });
    notify('tour-keyframe', { op: 'remove', keyframes: tour.keyframes.length, time: round(removedT) }, origin);
    return ok({ keyframes: tour.keyframes.length });
  }

  function setDuration(next, origin) {
    if (!tour) fail('empty', '先有路径再改时长。');
    if (isStale()) fail('stale', '当前路径属于其他场景，先重置或载入本场景的路径。');
    if (!finite(next) || !(next > 0) || next > MAX_DURATION) fail('invalid-args', `时长必须在 ${MIN_DURATION}–${MAX_DURATION} 秒之间。`);
    const ratio = next / tour.duration;
    const frames = tour.keyframes.map((frame) => ({ t: frame.t * ratio, camera: frame.camera }));
    setDoc({ ...tour, duration: next, keyframes: frames }, 'edited', { keepTime: true, origin });
    time = clamp(time * ratio, 0, tour.duration);
    applyAt(time);
    render();
    notify('tour-duration', { duration: round(tour.duration) }, origin);
    return ok({ duration: round(tour.duration) });
  }

  function setKeyframeTime(index, seconds, origin) {
    if (!tour) fail('empty', '还没有路径。');
    const frames = tour.keyframes.map((frame) => ({ t: frame.t, camera: frame.camera }));
    if (!Number.isInteger(index) || index < 0 || index >= frames.length) fail('invalid-args', '关键帧下标越界。');
    if (!finite(seconds)) fail('invalid-args', '时间必须是数字。');
    const lo = index === 0 ? 0 : frames[index - 1].t + 0.01;
    const hi = index === frames.length - 1 ? tour.duration : frames[index + 1].t - 0.01;
    // 首帧固定从 0 开始；其余帧夹在邻居之间，保证严格递增。
    const value = index === 0 ? 0 : clamp(seconds, Math.max(0.01, lo), Math.max(lo, hi));
    frames[index] = { t: value, camera: frames[index].camera };
    setDoc({ ...tour, keyframes: frames }, 'edited', { keepTime: true, origin });
    notify('tour-keyframe', { op: 'retime', keyframes: tour.keyframes.length, time: round(value) }, origin);
    return ok({ time: round(value) });
  }

  function seek(seconds, origin) {
    if (!tour) fail('empty', '还没有路径。');
    if (isStale()) fail('stale', '当前路径属于其他场景，先重置或载入本场景的路径。');
    if (!finite(seconds)) fail('invalid-args', '定位时间必须是数字（秒）。');
    time = clamp(seconds, 0, tour.duration);
    applyAt(time);
    renderTime();
    renderMeta();
    if (origin !== 'silent') notify('tour-seek', { time: round(time) }, origin);
    return ok({ time: round(time) });
  }

  // ---- 面板动作 ---------------------------------------------------------
  function action(name, args, meta) {
    const origin = meta && meta.origin === 'user' ? 'user' : 'api';
    return Promise.resolve()
      .then(() => dispatch(name, args || {}, origin))
      .catch((error) => {
        if (!error || !error.code) report(error);
        throw error;
      });
  }

  function dispatch(name, args, origin) {
    switch (name) {
      case 'tour-generate':
        return generate(args, origin);
      case 'tour-set': {
        const input = args.tour !== undefined ? args.tour : args.doc !== undefined ? args.doc : args.keyframes ? args : undefined;
        if (input === undefined) fail('invalid-args', 'tour-set 需要 {tour} 或直接给路径文档。');
        const result = setDoc(input, 'imported', { origin });
        notify('tour-set', { source: origin, kind: tour.kind, keyframes: tour.keyframes.length }, origin);
        return result;
      }
      case 'tour-get':
        return ok({ tour: tour ? JSON.parse(JSON.stringify(tour)) : null });
      case 'tour-play': {
        if (args.side !== undefined) {
          if (!SIDES.includes(args.side)) fail('invalid-args', 'side 只能是 left / right（左右联动由主程序做）。');
          refreshSnapshot(args.side);
        } else {
          refreshSnapshot(side);
        }
        if (args.speed !== undefined) {
          const value = numberArg(args.speed);
          if (value === undefined || value < 0.1 || value > 8) fail('invalid-args', '速度必须在 0.1–8 之间。');
          speed = value;
        }
        if (args.loop !== undefined) loop = args.loop !== false;
        return startPlay(args.from !== undefined ? numberArg(args.from) : undefined, origin);
      }
      case 'tour-pause': {
        const was = stopPlay();
        if (tour) applyAt(time);
        render();
        if (was) notify('tour-pause', { time: round(time) }, origin);
        return ok({ time: round(time) });
      }
      case 'tour-seek':
        return seek(numberArg(args.t !== undefined ? args.t : args.time), origin);
      case 'tour-add-keyframe':
        return addKeyframe(numberArg(args.t), origin, args.side);
      case 'tour-remove-keyframe':
        return removeKeyframe(args.index !== undefined ? Number(args.index) : numberArg(args.t), origin);
      case 'tour-reset': {
        const had = !!tour;
        tour = null;
        source = 'empty';
        time = 0;
        lastPose = null;
        stopPlay();
        render();
        notify('tour-reset', { had }, origin);
        return ok({});
      }
      case 'tour-duration':
        return setDuration(numberArg(args.duration !== undefined ? args.duration : args.seconds), origin);
      case 'tour-import': {
        const text = args.json !== undefined ? args.json : args.tour !== undefined ? args.tour : args;
        const result = setDoc(text, 'imported', { origin });
        notify('tour-import', { source: 'file', kind: tour.kind, keyframes: tour.keyframes.length }, origin);
        return result;
      }
      case 'tour-export': {
        if (!tour) fail('empty', '还没有路径可导出。');
        notify('tour-export', { keyframes: tour.keyframes.length, duration: round(tour.duration) }, origin);
        return ok({ json: JSON.stringify(tour, null, 2) });
      }
      case 'tour-library': {
        const list = [...kept.entries()].map(([key, doc]) => ({
          scene: key,
          label: doc.scene && doc.scene.label ? doc.scene.label : '',
          kind: doc.kind,
          title: doc.title,
          duration: round(doc.duration),
          keyframes: doc.keyframes.length,
          current: !!snapshot && key === snapshot.key,
        }));
        if (args.load !== undefined) {
          const key = String(args.load);
          const doc = kept.get(key);
          if (!doc) fail('invalid-args', '没有这个场景保留的路径。');
          if (snapshot && key !== snapshot.key) fail('scene-mismatch', '这份路径属于其他场景，不会自动套用。');
          return setDoc(doc, 'kept', { origin });
        }
        return ok({ tours: list });
      }
      default:
        fail('unknown-action', `未知命令 ${name}。`);
    }
  }

  function ok(extra) {
    return { ok: true, ...(extra || {}), state: state() };
  }

  function state() {
    if (!playing) refreshSnapshot(side);
    const { distance, index } = nearestView();
    return {
      kind: tour ? tour.kind : null,
      title: tour ? tour.title || '' : '',
      side,
      time: round(time),
      duration: round(tour ? tour.duration : 0),
      playing,
      speed,
      loop,
      keyframes: tour ? tour.keyframes.length : 0,
      t: tour && tour.duration > 0 ? round(clamp(time / tour.duration, 0, 1), 4) : 0,
      distance: finite(distance) ? round(distance) : null,
      distanceUnit: 'scene',
      nearest: index,
      proximity: proximityOf(distance),
      stale: isStale(),
      source,
      scene: snapshot ? snapshot.label : '',
      kept: kept.size,
      formula: !!(tour && tour.formula),
    };
  }

  return {
    action,
    state,
    pause() {
      if (!stopPlay()) return;
      render();
      if (tour) {
        try {
          applyAt(time);
        } catch (error) {
          report(error);
          showNote(error && error.message ? error.message : String(error), 'error');
        }
      }
    },
    onSceneChange() {
      const before = snapshot ? snapshot.key : null;
      refreshSnapshot();
      const after = snapshot ? snapshot.key : '';
      if (before === after) return;
      handleSceneChange(before, after);
    },
    manualInteraction,
  };

  // =========================================================================
  // 内部：键盘、人工操作、渲染

  function onKeyDown(event) {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target;
    const tag = target && target.tagName ? target.tagName : '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (target && target.isContentEditable)) {
      if (event.key === 'Escape') target.blur();
      return;
    }
    if (tag === 'BUTTON' && (event.key === ' ' || event.key === 'Enter')) return; // 交给按钮原生点击
    switch (event.key) {
      case ' ':
        event.preventDefault();
        run(playing ? 'tour-pause' : 'tour-play');
        break;
      case 'ArrowLeft':
      case 'ArrowRight': {
        if (!tour) break;
        event.preventDefault();
        const step = (event.shiftKey ? 2 : 0.5) * (event.key === 'ArrowLeft' ? -1 : 1);
        run('tour-seek', { t: clamp(time + step, 0, tour.duration) });
        break;
      }
      case 'Home':
        if (!tour) break;
        event.preventDefault();
        run('tour-seek', { t: 0 });
        break;
      case 'End':
        if (!tour) break;
        event.preventDefault();
        run('tour-seek', { t: tour.duration });
        break;
      case 'k':
      case 'K':
        event.preventDefault();
        run('tour-add-keyframe');
        break;
      case 'Delete':
      case 'Backspace':
        event.preventDefault();
        run('tour-remove-keyframe');
        break;
      case 'Escape':
        ui.root.focus();
        break;
      default:
        break;
    }
  }

  function manualInteraction() {
    if (applying) return;
    if (playing) {
      // 播放中人工接管：停播，但不要把相机弹回当前帧，让用户接着拖。
      stopPlay();
      render();
      notify('tour-manual', { time: round(time), distance: state().distance }, 'user');
      return;
    }
    refreshSnapshot(tour ? side : undefined);
    const now = performance.now();
    if (now - manualAt < 400) return;
    manualAt = now;
    const { distance } = nearestView();
    notify('tour-manual', { time: round(time), distance: finite(distance) ? round(distance) : null }, 'user');
    renderMeta();
  }

  function round(value, digits) {
    if (!finite(value)) return 0;
    const scale = 10 ** (digits === undefined ? 3 : digits);
    return Math.round(value * scale) / scale;
  }

  function showNote(text, kind) {
    ui.note.textContent = text || '';
    ui.note.className = `tp-note${kind ? ` is-${kind}` : ''}`;
    if (errorTimer) clearTimeout(errorTimer);
    if (text) errorTimer = setTimeout(() => { ui.note.textContent = ''; ui.note.className = 'tp-note'; }, 7000);
  }

  // UI 入口：统一转成人工来源，失败显示在面板里。
  function run(name, args) {
    return action(name, args, { origin: 'user' }).catch((error) => {
      showNote(error && error.message ? error.message : String(error), 'error');
      return null;
    });
  }

  function render() {
    ui.badge.textContent = tour ? KIND_LABEL[tour.kind] || tour.kind : '无路径';
    ui.badge.className = `tp-badge${tour ? ' has-tour' : ''}${isStale() ? ' is-stale' : ''}`;
    ui.play.textContent = playing ? '暂停' : '播放';
    ui.play.setAttribute('aria-pressed', playing ? 'true' : 'false');
    ui.play.disabled = !tour || isStale();
    ui.range.disabled = !tour || isStale();
    ui.dur.disabled = !tour;
    ui.add.disabled = !snapshot || !snapshot.camera;
    ui.del.disabled = !tour;
    ui.reset.disabled = !tour;
    ui.exportBtn.disabled = !tour;
    ui.range.max = String(tour ? Math.max(tour.duration, 0.01) : 1);
    ui.dur.value = tour ? round(tour.duration, 2) : '';
    ui.stale.hidden = !isStale();
    if (isStale()) {
      ui.staleText.textContent = `路径属于「${tour.scene && tour.scene.label ? tour.scene.label : '其他场景'}」，未套用到当前场景。`;
      const currentKept = !!(snapshot && kept.has(snapshot.key));
      ui.staleLoad.hidden = !currentKept;
      ui.staleLoad.textContent = currentKept ? '载入本场景路径' : '';
    }
    ui.keptNote.textContent = kept.size ? `已保留 ${kept.size} 个场景的路径（各一条，换场景不自动套用）。` : '本会话还没有保留其他路径。';
    renderTime();
    renderMeta();
    renderList();
  }

  function renderTime() {
    ui.time.textContent = `${fmtSeconds(time)} / ${fmtSeconds(tour ? tour.duration : 0)} s`;
    ui.range.value = String(tour ? clamp(time, 0, tour.duration) : 0);
    ui.range.setAttribute('aria-valuetext', `${fmtSeconds(time)} 秒，共 ${fmtSeconds(tour ? tour.duration : 0)} 秒`);
    const label = playing ? '暂停' : '播放';
    if (ui.play.textContent !== label) ui.play.textContent = label;
    ui.play.setAttribute('aria-pressed', playing ? 'true' : 'false');
  }

  function renderMeta() {
    const { distance, index } = nearestView();
    const proximity = proximityOf(distance);
    ui.kf.textContent = `${tour ? tour.keyframes.length : 0} 帧`;
    if (distance === null) {
      ui.dist.textContent = '距最近采集相机 —';
      ui.cov.textContent = hasViews() ? '无法判断远近' : '没有采集相机数据';
      ui.cov.className = 'tp-cov';
      ui.distHint.textContent = hasViews() ? '' : '没有采集相机数据，无法判断当前位置是否偏离采集路径。';
      return;
    }
    ui.dist.textContent = `距采集相机 ${fmtUnits(distance)} 场景单位`;
    ui.dist.setAttribute('aria-label', `距最近采集相机的距离 ${fmtUnits(distance)} 场景单位`);
    ui.dist.title = `${index === null ? '' : `最近的是第 ${index + 1} 个采集视角；`}场景单位与点云同坐标系，不是米；位移不等于观测，画面不是几何真值。`;
    ui.cov.textContent = proximity === 'near' ? '在采集位置附近' : proximity === 'edge' ? '已偏离采集路径' : proximity === 'far' ? '离采集路径很远' : '无法判断远近';
    ui.cov.className = `tp-cov is-${proximity}`;
    // 距离只是位移：离采集位置远时，画面是外推，不是几何真值。
    ui.distHint.textContent = proximity === 'edge'
      ? '已偏离采集路径：这里是位移，不代表该处被观测到；画面不是几何真值。'
      : proximity === 'far'
        ? '离采集路径很远：几乎没有本地观测，画面不是几何真值。'
        : '';
  }

  function renderList() {
    ui.listBody.replaceChildren();
    if (!tour) {
      ui.listWrap.hidden = true;
      listSignature = '';
      return;
    }
    const signature = `${tour.id}|${tour.keyframes.length}|${tour.duration}`;
    if (signature === listSignature && ui.listBody.childElementCount) {
      ui.listWrap.hidden = false;
      return;
    }
    listSignature = signature;
    ui.listWrap.hidden = false;
    const frames = tour.keyframes;
    const limit = Math.min(frames.length, 80);
    for (let i = 0; i < limit; i++) {
      const frame = frames[i];
      const row = el('div', { class: 'tp-kf-row' },
        el('button', { class: 'tp-kf-go', type: 'button', title: '定位到这一帧', text: `#${i + 1}`, onclick: () => run('tour-seek', { t: frame.t }) }),
        el('input', { class: 'tp-kf-t', type: 'number', min: '0', step: '0.1', value: String(round(frame.t, 2)), 'aria-label': `第 ${i + 1} 帧时间（秒）` }),
        el('span', { class: 'tp-unit', text: 's' }),
        el('button', { class: 'tp-kf-del', type: 'button', title: '删除这一帧', text: '删', onclick: () => run('tour-remove-keyframe', { index: i }) }),
      );
      row.querySelector('.tp-kf-t').addEventListener('change', (event) => {
        try {
          const result = setKeyframeTime(i, Number(event.target.value), 'user');
          event.target.value = String(round(result.time, 2));
          render();
        } catch (error) {
          showNote(error.message, 'error');
          listSignature = '';
          renderList();
        }
      });
      ui.listBody.append(row);
    }
    if (frames.length > limit) {
      ui.listBody.append(el('p', { class: 'tp-note', text: `只显示前 ${limit} 帧（共 ${frames.length} 帧）。` }));
    }
  }

  // =========================================================================
  // 内部：DOM

  function build() {
    const kindSelect = el('select', { class: 'tp-kind', 'aria-label': '路径类型' },
      ...KINDS.map(([value, label]) => el('option', { value, text: label })));
    const generate = el('button', { class: 'tp-btn tp-primary', type: 'button', title: '按当前视角和采集轨迹生成路径', text: '生成' });
    const play = el('button', { class: 'tp-btn tp-play', type: 'button', text: '播放', 'aria-pressed': 'false', 'aria-label': '播放或暂停' });
    const add = el('button', { class: 'tp-btn', type: 'button', text: '＋当前视角', title: '把当前相机加为关键帧（K）' });
    const del = el('button', { class: 'tp-btn', type: 'button', text: '移除', title: '移除离当前时间最近的关键帧（Delete）' });
    const reset = el('button', { class: 'tp-btn tp-quiet', type: 'button', text: '重置', title: '清空当前路径（保留在库中）' });
    const range = el('input', { class: 'tp-range', type: 'range', min: '0', step: '0.05', value: '0', 'aria-label': '时间轴' });
    const time = el('span', { class: 'tp-time', text: '0.0 / 0.0 s' });
    const dur = el('input', { class: 'tp-dur', type: 'number', min: String(MIN_DURATION), max: String(MAX_DURATION), step: '0.5', 'aria-label': '路径时长（秒）' });
    const badge = el('span', { class: 'tp-badge', text: '无路径' });
    const kf = el('span', { class: 'tp-kf', text: '0 关键帧' });
    const dist = el('span', { class: 'tp-dist', text: '距最近采集相机 —' });
    const cov = el('span', { class: 'tp-cov', text: '无法判断远近' });

    const staleText = el('span', { class: 'tp-stale-text' });
    const staleLoad = el('button', { class: 'tp-btn tp-small', type: 'button' });
    const stale = el('div', { class: 'tp-stale', hidden: true }, staleText, staleLoad);

    const offset = el('input', { class: 'tp-num', type: 'number', step: '0.1', placeholder: '自动', 'aria-label': '侧向偏离距离（场景单位）' });
    const radius = el('input', { class: 'tp-num', type: 'number', step: '0.1', placeholder: '自动', 'aria-label': '半径或探索范围（场景单位）' });
    const seed = el('input', { class: 'tp-num', type: 'number', step: '1', placeholder: '自动', 'aria-label': '自动探索的随机种子' });
    const samples = el('input', { class: 'tp-num', type: 'number', step: '10', min: '9', max: '4001', placeholder: '121', 'aria-label': '公式采样数' });
    const loopBox = el('input', { type: 'checkbox', class: 'tp-loop', checked: true, 'aria-label': '循环播放' });

    const fEye = [0, 1, 2].map((i) => el('input', { class: 'tp-expr', type: 'text', 'aria-label': `eye 第 ${i + 1} 轴表达式`, placeholder: i === 0 ? 'x' : i === 1 ? 'y' : 'z' }));
    const fTarget = [0, 1, 2].map((i) => el('input', { class: 'tp-expr', type: 'text', 'aria-label': `target 第 ${i + 1} 轴表达式`, placeholder: i === 0 ? 'x' : i === 1 ? 'y' : 'z' }));
    const fParams = el('input', { class: 'tp-expr tp-params', type: 'text', placeholder: '{"r": 3}', 'aria-label': '公式参数（JSON）' });
    const formulaReset = el('button', { class: 'tp-btn tp-small', type: 'button', text: '用当前视角重设模板' });

    const importBtn = el('button', { class: 'tp-btn tp-small', type: 'button', text: '导入 JSON' });
    const exportBtn = el('button', { class: 'tp-btn tp-small', type: 'button', text: '下载 JSON' });
    const fileInput = el('input', { type: 'file', accept: '.json,application/json', hidden: true });
    const keptNote = el('p', { class: 'tp-hint' });

    const note = el('p', { class: 'tp-note', role: 'status', 'aria-live': 'polite' });
    const listBody = el('div', { class: 'tp-kf-list' });
    const listWrap = el('div', { class: 'tp-kf-wrap', hidden: true },
      el('div', { class: 'tp-kf-head' }, el('span', { text: '关键帧' }), el('span', { class: 'tp-hint', text: '首帧固定在 0 秒' })),
      listBody);

    const advanced = el('details', { class: 'tp-adv' },
      el('summary', { text: '高级编辑' }),
      el('div', { class: 'tp-grid' },
        el('label', { class: 'tp-field' }, el('span', { text: '侧向偏离' }), offset),
        el('label', { class: 'tp-field' }, el('span', { text: '半径' }), radius),
        el('label', { class: 'tp-field' }, el('span', { text: '种子' }), seed),
        el('label', { class: 'tp-field' }, el('span', { text: '公式采样' }), samples),
        el('label', { class: 'tp-field tp-check' }, loopBox, el('span', { text: '循环' })),
      ),
      el('p', { class: 'tp-hint', text: '长度单位与点云相同（场景单位，不是米）；采集数据里没有米制标定。' }),
      el('h4', { text: '数学曲线公式' }),
      el('p', { class: 'tp-hint', text: 't 是 0–1 的归一化时间，可用 pi、sin/cos 等；参数写成 JSON。' }),
      el('div', { class: 'tp-formula' },
        el('span', { class: 'tp-axis', text: 'eye' }), ...fEye,
        el('span', { class: 'tp-axis', text: 'target' }), ...fTarget,
        el('span', { class: 'tp-axis', text: '参数' }), fParams,
      ),
      el('div', { class: 'tp-row' }, formulaReset),
      listWrap,
      el('div', { class: 'tp-row' }, importBtn, exportBtn, fileInput),
      el('h4', { text: '路径保留' }),
      keptNote,
    );

    const distHint = el('p', { class: 'tp-hint tp-dist-hint' });

    const root = el('div', { class: 'tp', tabindex: '0', role: 'region', 'aria-label': '轨迹工作台' },
      el('div', { class: 'tp-head' },
        el('span', { class: 'tp-title', text: '轨迹' }),
        badge,
        el('span', { class: 'tp-spacer' }),
        kf,
        time,
      ),
      stale,
      el('div', { class: 'tp-row' }, kindSelect, generate),
      el('div', { class: 'tp-row tp-transport' }, play, add, del, reset),
      el('div', { class: 'tp-row tp-timeline' }, range),
      el('div', { class: 'tp-row tp-meta' }, dist, cov, el('span', { class: 'tp-spacer' }), el('label', { class: 'tp-durlabel' }, '时长', dur, el('span', { class: 'tp-unit', text: 's' }))),
      distHint,
      advanced,
      note,
    );

    return {
      root, kindSelect, generate, play, add, del, reset, range, time, dur, badge, kf, dist, cov,
      stale, staleText, staleLoad, offset, radius, seed, samples, loopBox,
      fEye, fTarget, fParams, formulaReset, importBtn, exportBtn, fileInput, keptNote,
      note, listBody, listWrap, distHint,
    };
  }

  function bind() {
    ui.root.addEventListener('keydown', onKeyDown);
    ui.generate.addEventListener('click', () => run('tour-generate', { kind: ui.kindSelect.value }));
    ui.play.addEventListener('click', () => run(playing ? 'tour-pause' : 'tour-play'));
    ui.add.addEventListener('click', () => run('tour-add-keyframe'));
    ui.del.addEventListener('click', () => run('tour-remove-keyframe'));
    ui.reset.addEventListener('click', () => run('tour-reset'));
    ui.dur.addEventListener('change', () => {
      try {
        setDuration(Number(ui.dur.value), 'user');
      } catch (error) {
        showNote(error.message, 'error');
        ui.dur.value = tour ? round(tour.duration, 2) : '';
      }
    });
    ui.range.addEventListener('pointerdown', () => {
      if (playing) {
        stopPlay();
        render();
      }
    });
    ui.range.addEventListener('input', () => {
      if (!tour) return;
      time = clamp(Number(ui.range.value), 0, tour.duration);
      applyAt(time);
      renderTime();
    });
    ui.range.addEventListener('change', () => {
      if (!tour) return;
      notify('tour-seek', { time: round(time) }, 'user');
      renderMeta();
    });
    ui.loopBox.addEventListener('change', () => { loop = ui.loopBox.checked; });
    ui.formulaReset.addEventListener('click', () => {
      fillFormulaInputs(formulaTemplate());
      ui.kindSelect.value = 'formula';
    });
    ui.importBtn.addEventListener('click', () => ui.fileInput.click());
    ui.fileInput.addEventListener('change', async () => {
      const file = ui.fileInput.files && ui.fileInput.files[0];
      if (!file) return;
      const text = await file.text();
      const result = await run('tour-import', { json: text });
      if (result) showNote(`已导入 ${file.name}。`, 'ok');
      ui.fileInput.value = '';
    });
    ui.exportBtn.addEventListener('click', async () => {
      const result = await run('tour-export');
      if (!result || !result.json) return;
      const blob = new Blob([result.json], { type: 'application/json' });
      const link = document.createElement('a');
      const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '');
      link.href = URL.createObjectURL(blob);
      link.download = `tour-${tour ? tour.kind : 'path'}-${stamp}.json`;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      showNote('已下载当前路径 JSON。', 'ok');
    });
    ui.staleLoad.addEventListener('click', () => {
      if (!snapshot || !kept.has(snapshot.key)) return;
      run('tour-library', { load: snapshot.key });
    });
  }
}

// ---------------------------------------------------------------------------
// 样式只在第一次创建时补一次；studio.html 里链接了就不重复。

function ensureStyle() {
  if (typeof document === 'undefined') return;
  if (document.querySelector('link[data-studio-tour-css]')) return;
  if (document.querySelector(`link[href="${CSS_URL.pathname}"]`)) return;
  const link = document.createElement('link');
  link.rel = 'stylesheet';
  link.href = CSS_URL.href;
  link.dataset.studioTourCss = '1';
  document.head.append(link);
}

// ---------------------------------------------------------------------------
// 参数小工具

function normalizeKind(value) {
  if (typeof value !== 'string' || !value) return null;
  const key = KIND_ALIAS[value] || value;
  return KIND_LABEL[key] ? key : null;
}

function numberArg(value) {
  if (value === undefined || value === null || value === '') return undefined;
  const number = Number(value);
  return Number.isFinite(number) ? number : undefined;
}
