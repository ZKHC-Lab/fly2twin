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

import { generateTour, validateTour, sampleTour, tourOverview, pickWaypoint } from './tour-core.mjs';

const SCHEMA = 'viewer-tour/v1';
const SPACE = 'display-y-up';
const SIDES = ['left', 'right'];
const MAX_DURATION = 3600;
const MIN_DURATION = 0.2;
const MAP_WIDTH = 320, MAP_HEIGHT = 164;
const PAGE_SIZE = 6;
const NO_VIEWS = [];

// 类型名沿用 tour-core 的 kind；track 只是对外的别名。
const KINDS = [
  ['capture', '沿采集轨迹'],
  ['offset', '侧向偏离'],
  ['orbit', '绕当前点'],
  ['explore', '自动探索'],
  ['formula', '数学曲线'],
];
const KIND_LABEL = Object.fromEntries(KINDS);
KIND_LABEL.manual = '自制路径';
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
  let page = 0;
  let captureIndex = 0;
  let overview = null;
  let zoom = 1, panX = 0, panY = 0;
  let rendered = null;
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

  function normalizeViews(list) {
    const views = [], captureViews = [];
    for (const view of list) {
      let point = null;
      if (Array.isArray(view)) point = vec3(view);
      else if (view && typeof view === 'object') point = vec3(view.eye) || vec3(view.position) || vec3(view.center);
      if (point) {
        views.push(point);
        captureViews.push(view);
      }
    }
    return { rawViews: list, captureViews, views, spacing: viewSpacing(views) };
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
    const reported = SIDES.includes(current.side) ? current.side
      : SIDES.includes(explicitSide) ? explicitSide : side;
    const list = Array.isArray(current.captureViews) && current.captureViews.length ? current.captureViews : NO_VIEWS;
    const reuse = snapshot && snapshot.key === key && snapshot.side === reported && snapshot.rawViews === list;
    if (!reuse) {
      captureIndex = 0;
      zoom = 1; panX = panY = 0;
    }
    snapshot = {
      ...(reuse ? snapshot : normalizeViews(list)),
      key,
      label: sceneLabelOf(current.asset),
      camera: readHostCamera(current.camera),
      bounds: current.bounds,
      side: reported,
    };
    // 读到的这一侧就是接下来写的那一侧。
    side = reported;
    return snapshot;
  }

  // 主窗口切换操作栏、加载完相机或移动镜头时调用。只读，不把旧镜头写回视口。
  function refresh() {
    refreshSnapshot();
    if (rendered?.key !== snapshot?.key || rendered?.side !== snapshot?.side) {
      stopPlay();
      lastPose = null;
      if (snapshot && tour?.scene?.key === snapshot.key) tour.side = side;
      notify('tour-scene-change', { before: rendered?.key, after: snapshot?.key, side,
        label: snapshot?.label, stale: isStale(), kept: kept.has(snapshot?.key) });
    } else if (rendered?.views === snapshot?.views && !!rendered?.camera === !!snapshot?.camera) {
      renderMeta();
      return;
    }
    render();
  }

  function isStale() {
    return !!tour && (!snapshot || tour.side !== side || tour.scene?.key !== snapshot.key);
  }

  function requirePath() {
    if (!tour) fail('empty', '还没有路径。');
    refreshSnapshot(side);
    if (isStale()) fail('stale', '当前路径属于其他场景，不能在此使用。');
  }

  function hasViews() {
    return !!(snapshot && snapshot.views && snapshot.views.length);
  }

  // 最近采集相机：只表示“离采集位置多远”，不代表该处被观测到。
  function nearestView() {
    const pose = playing && lastPose ? lastPose : snapshot?.camera;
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
    return { distance: finite(best) ? best : null, index: index >= 0 ? index : null };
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
    if (snapshot) snapshot.camera = pose;
  }

  function applyAt(seconds) {
    requirePath();
    let pose;
    try {
      pose = sampleTour(tour, clamp(seconds, 0, tour.duration));
    } catch (error) {
      fail('sample-failed', `这一帧取不到相机：${error.message}`);
    }
    pushPose(pose, side);
  }

  function startPlay(from, origin) {
    requirePath();
    if (tour.keyframes.length < 2) fail('too-short', '添加第二个路径点后才能播放。');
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
      renderMap();
      if (now - lastDist > 240) {
        lastDist = now;
        renderDistance();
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

  // 统一入口：场景检查 -> 校验 -> 写入视口 -> 采纳并保留。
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
    const wantedSide = SIDES.includes(opts.side) ? opts.side : SIDES.includes(raw.side) ? raw.side : undefined;
    refreshSnapshot(wantedSide);
    if (!snapshot?.key || !snapshot.camera) fail('not-ready', '视口还没有可用的场景和相机。');
    const currentKey = snapshot.key;
    const declared = raw.scene && typeof raw.scene === 'object' ? raw.scene.key : undefined;
    if (declared && currentKey && declared !== currentKey) {
      notify('tour-stale-guard', { reason: 'scene-mismatch', declared, current: currentKey }, opts.origin);
      fail('scene-mismatch', `这份路径属于「${raw.scene.label || declared}」，与当前场景不符；换场景的旧路径不会自动套用。`);
    }
    const candidate = { ...raw, keyframes: raw.keyframes };
    if (raw.scene && typeof raw.scene === 'object') candidate.scene = { ...raw.scene };
    if (!declared) candidate.scene = { key: currentKey, label: snapshot.label };
    // 写入的侧必须与刚才读取、校验场景的侧一致，避免左读右写。
    candidate.side = snapshot.side;
    candidate.loop = candidate.loop !== false;
    candidate.title = typeof candidate.title === 'string' && candidate.title ? candidate.title : KIND_LABEL[candidate.kind] || '自定义路径';
    candidate.id = typeof candidate.id === 'string' && candidate.id ? candidate.id : nextId('tour');
    candidate.createdAt = typeof candidate.createdAt === 'string' ? candidate.createdAt : new Date().toISOString();
    const next = validateDoc(candidate);
    const nextTime = clamp(opts.time ?? 0, 0, next.duration);
    // 先试写镜头。载入失败不能把用户之前编辑的路径覆盖掉。
    pushPose(sampleTour(next, nextTime), next.side);
    stopPlay();
    tour = next;
    source = from || 'kept';
    side = SIDES.includes(tour.side) ? tour.side : side;
    loop = tour.loop !== false;
    time = nextTime;
    page = Math.floor((opts.index ?? 0) / PAGE_SIZE);
    if (tour.scene && tour.scene.key) kept.set(tour.scene.key, tour);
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
    if (duration !== undefined && !(duration >= MIN_DURATION && duration <= MAX_DURATION)) {
      fail('invalid-args', `时长必须在 ${MIN_DURATION}–${MAX_DURATION} 秒之间。`);
    }
    const coreOptions = {
      camera: toCorePose(snapshot.camera),
      captureViews: snapshot.captureViews,
      bounds: snapshot.bounds,
      duration: duration ?? (isStale() ? undefined : tour?.duration || undefined),
      offset: numberArg(args.offset) ?? numberArg(ui.offset.value),
      radius: numberArg(args.radius) ?? numberArg(ui.radius.value),
      seed: numberArg(args.seed) ?? (ui.seed.value === '' ? undefined : Number(ui.seed.value)),
      samples: numberArg(args.samples) ?? (ui.samples.value === '' ? undefined : Number(ui.samples.value)),
    };
    if (kind === 'offset' && coreOptions.offset === 0) {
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

  function capturePose(index) {
    if (!Number.isInteger(index) || !snapshot?.views[index]) fail('no-capture', '没有这个采集点。');
    const raw = snapshot.captureViews[index];
    const pose = readHostCamera(raw);
    if (pose) {
      if (!raw.projection && !raw.K && !raw.fovY) pose.projection = snapshot.camera.projection;
      return pose;
    }
    // 只有位置时平移当前镜头，不冒充原始相机朝向。
    const eye = snapshot.views[index], current = snapshot.camera;
    return { ...current, eye, target: eye.map((v, i) => v + current.target[i] - current.eye[i]) };
  }

  function locateCapture(index, origin) {
    refreshSnapshot(side);
    if (!snapshot?.camera) fail('not-ready', '视口还没有可用的相机。');
    pushPose(capturePose(index), side);
    stopPlay();
    captureIndex = index;
    render();
    notify('tour-capture', { side, index, frame_id: snapshot.captureViews[index].frame_id }, origin);
    return ok({ index });
  }

  function addKeyframe(args, origin) {
    refreshSnapshot(args.side ?? (tour ? side : undefined));
    if (!snapshot?.camera) fail('not-ready', '视口还没有可用的相机。');
    if (isStale() && !args.fresh) fail('stale', '当前路径属于其他场景。');
    const doc = !tour || isStale()
      ? { schema: SCHEMA, space: SPACE, kind: 'manual', title: KIND_LABEL.manual, side, loop, duration: 2, keyframes: [] }
      : tour;
    const camera = args.capture === undefined ? toCorePose(snapshot.camera) : capturePose(args.capture);
    const frames = [...doc.keyframes];
    const last = frames.at(-1);
    // “加入”始终追加，不按播放头附近的时间覆盖已有路径点。替换必须指定下标或精确时间。
    let t = last ? (last.t < doc.duration ? doc.duration : last.t + 2) : 0;
    if (args.t !== undefined) {
      t = numberArg(args.t);
      if (t === undefined || t < 0 || (!last && t !== 0)) fail('invalid-args', '路径点时间无效，首点必须是 0 秒。');
    }
    if (args.index !== undefined) {
      if (!Number.isInteger(args.index) || !frames[args.index]) fail('invalid-args', '路径点下标越界。');
      t = frames[args.index].t;
    }
    if (t > MAX_DURATION) fail('invalid-args', '达到路径时长上限，请先缩短总时长。');
    let index = frames.findIndex(frame => frame.t >= t);
    if (index < 0) index = frames.length;
    const replace = frames[index]?.t === t;
    frames.splice(index, replace ? 1 : 0, { t, camera });
    const result = setDoc({ ...doc, duration: Math.max(doc.duration, t), keyframes: frames }, 'edited', { time: t, index });
    notify('tour-keyframe', { side, op: replace ? 'replace' : 'add', index, keyframes: frames.length, time: round(t) }, origin);
    return { ...result, time: round(t) };
  }

  function removeKeyframe(args, origin) {
    requirePath();
    const frames = tour.keyframes.map((frame) => ({ t: frame.t, camera: frame.camera }));
    let index = numberArg(args.index);
    if (args.index === undefined) {
      const target = numberArg(args.t) ?? time;
      let best = Infinity;
      frames.forEach((frame, i) => {
        const d = Math.abs(frame.t - target);
        if (d < best) {
          best = d;
          index = i;
        }
      });
    }
    if (!Number.isInteger(index) || !frames[index]) fail('invalid-args', '没有可移除的关键帧。');
    const removedT = frames[index].t;
    frames.splice(index, 1);
    if (!frames.length) {
      stopPlay();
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
    index = Math.min(index, frames.length - 1);
    const duration = frames.length > 1 ? frames.at(-1).t : tour.duration;
    setDoc({ ...tour, duration, keyframes: frames }, 'edited', { time: frames[index].t, index });
    notify('tour-keyframe', { op: 'remove', keyframes: tour.keyframes.length, time: round(removedT) }, origin);
    return ok({ keyframes: tour.keyframes.length });
  }

  function setDuration(next, origin) {
    requirePath();
    if (!finite(next) || next < MIN_DURATION || next > MAX_DURATION) fail('invalid-args', `时长必须在 ${MIN_DURATION}–${MAX_DURATION} 秒之间。`);
    const ratio = tour.duration ? next / tour.duration : 1;
    const frames = tour.keyframes.map(frame => ({ t: Math.min(next, frame.t * ratio), camera: frame.camera }));
    setDoc({ ...tour, duration: next, keyframes: frames }, 'edited', { time: time * ratio, index: page * PAGE_SIZE });
    notify('tour-duration', { duration: round(tour.duration) }, origin);
    return ok({ duration: round(tour.duration) });
  }

  function setKeyframeTime(index, seconds, origin) {
    requirePath();
    const frames = tour.keyframes.map((frame) => ({ t: frame.t, camera: frame.camera }));
    if (!Number.isInteger(index) || index < 0 || index >= frames.length) fail('invalid-args', '关键帧下标越界。');
    if (!finite(seconds)) fail('invalid-args', '时间必须是数字。');
    if (!index || seconds <= frames[index - 1].t || seconds >= (frames[index + 1]?.t ?? Infinity) || seconds > tour.duration) {
      fail('invalid-args', '时间必须在相邻路径点之间，不能超过总时长。');
    }
    frames[index].t = seconds;
    setDoc({ ...tour, keyframes: frames }, 'edited', { time: seconds, index });
    notify('tour-keyframe', { op: 'retime', keyframes: tour.keyframes.length, time: round(seconds) }, origin);
  }

  function seek(seconds, origin) {
    if (!finite(seconds)) fail('invalid-args', '定位时间必须是数字（秒）。');
    applyAt(seconds);
    time = clamp(seconds, 0, tour.duration);
    renderTime();
    renderMeta();
    if (origin !== 'silent') notify('tour-seek', { time: round(time) }, origin);
    return ok({ time: round(time) });
  }

  // ---- 面板动作 ---------------------------------------------------------
  function action(name, args, meta) {
    const origin = meta && meta.origin === 'user' ? 'user' : 'api';
    return Promise.resolve()
      .then(() => {
        const before = side;
        try {
          return dispatch(name, args || {}, origin);
        } catch (error) {
          // 在另一栏生成或导入失败时，仍可继续编辑原栏路径。
          if (side !== before) { refreshSnapshot(before); render(); }
          if (!error || !error.code) report(error);
          throw error;
        }
      });
  }

  function dispatch(name, args, origin) {
    switch (name) {
      case 'tour-generate':
        return generate(args, origin);
      case 'tour-set': {
        const input = args.tour !== undefined ? args.tour : args.doc !== undefined ? args.doc : args.keyframes ? args : undefined;
        if (input === undefined) fail('invalid-args', 'tour-set 需要 {tour} 或直接给路径文档。');
        const result = setDoc(input, 'imported', { origin, side: args.side });
        notify('tour-set', { source: origin, kind: tour.kind, keyframes: tour.keyframes.length }, origin);
        return result;
      }
      case 'tour-get':
        return ok({ tour: tour ? JSON.parse(JSON.stringify(tour)) : null });
      case 'tour-play': {
        if (args.side !== undefined) {
          if (!SIDES.includes(args.side)) fail('invalid-args', 'side 只能是 left / right（左右联动由主程序做）。');
          if (args.side !== side) fail('stale', '请先在指定栏载入路径。');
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
        refreshSnapshot(side);
        render();
        if (was) notify('tour-pause', { time: round(time) }, origin);
        return ok({ time: round(time) });
      }
      case 'tour-seek':
        return seek(numberArg(args.t !== undefined ? args.t : args.time), origin);
      case 'tour-capture':
        return locateCapture(args.index, origin);
      case 'tour-add-keyframe':
        return addKeyframe(args, origin);
      case 'tour-remove-keyframe':
        return removeKeyframe(args, origin);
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
        const result = setDoc(text, 'imported', { origin, side: args.side });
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
          return setDoc(doc, 'kept', { origin, side });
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
      captures: snapshot?.views.length ?? 0,
      captureIndex: hasViews() ? captureIndex : null,
      frame_id: snapshot?.captureViews[captureIndex]?.frame_id ?? null,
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
      refreshSnapshot(side);
      render();
    },
    refresh,
    // A click on a marker inside a renderer has already changed the camera.
    // Select that same point for “加入路径” without writing the pose twice.
    selectCapture(index) {
      refreshSnapshot();
      if (!Number.isInteger(index) || !snapshot?.captureViews[index]) return;
      captureIndex = index;
      renderMeta();
    },
    onSceneChange: refresh,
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
        appendWaypoint();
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
    // 播放中人工接管：停播，但不要把相机弹回当前帧，让用户接着拖。
    const was = stopPlay();
    refresh();
    if (was) renderTime();
    const now = performance.now();
    if (!was && now - manualAt < 400) return;
    manualAt = now;
    const { distance } = nearestView();
    notify('tour-manual', { time: round(time), distance: finite(distance) ? round(distance) : null }, 'user');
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
    if (hasViews() && !rendered?.views.length) ui.kindSelect.value = 'capture';
    rendered = snapshot;
    const stale = isStale(), path = stale ? null : tour;
    const count = path?.keyframes.length ?? 0;
    ui.mapTitle.textContent = `${side === 'right' ? 'B' : 'A'} 栏俯视`;
    ui.captureWrap.hidden = !hasViews();
    ui.captureNo.max = String(snapshot?.views.length || 1);
    ui.captureCount.textContent = `/ ${snapshot?.views.length || 0}`;
    ui.mapHint.textContent = hasViews() ? '点青色机位定位，滚轮缩放。重叠时按序号选。' : '没有采集机位，可移动镜头后加入当前视角。';
    ui.kindSelect.querySelectorAll?.('option').forEach(opt => {
      opt.disabled = !hasViews() && ['capture', 'offset'].includes(opt.value);
    });
    if (!hasViews() && ['capture', 'offset'].includes(ui.kindSelect.value)) ui.kindSelect.value = 'orbit';
    ui.generate.disabled = !snapshot?.camera;
    ui.badge.textContent = path ? (source === 'edited' ? '自制路径' : KIND_LABEL[path.kind] || '自定义路径') : '未建路径';
    ui.badge.className = `tp-badge${path ? ' has-tour' : ''}`;
    ui.kf.textContent = `${count} 个路径点`;
    ui.play.disabled = ui.range.disabled = count < 2;
    ui.dur.disabled = !path;
    ui.add.disabled = !snapshot?.camera;
    ui.reset.disabled = ui.exportBtn.disabled = !path;
    ui.range.max = String(path?.duration || 1);
    ui.dur.value = path ? round(path.duration, 3) : '';
    ui.loopBox.checked = loop;
    ui.staleLoad.hidden = !!path || !kept.has(snapshot?.key);
    ui.stale.hidden = !stale && ui.staleLoad.hidden;
    ui.staleText.textContent = stale ? '已保留其他场景的路径，未套用。' : '路径已清空。';
    ui.staleLoad.textContent = '恢复本场景路径';
    ui.pathHint.hidden = count >= 2;
    ui.pathHint.textContent = count ? '再加一个路径点就能播放。' : '按顺序添加路径点，或直接生成整条路径。';
    ui.keptNote.textContent = kept.size ? `已保留 ${kept.size} 个场景的路径（各一条，换场景不自动套用）。` : '本会话还没有保留其他路径。';
    renderTime();
    renderMeta();
    renderList();
  }

  function renderTime() {
    const duration = isStale() ? 0 : tour?.duration || 0;
    const at = clamp(time, 0, duration);
    ui.time.textContent = `${fmtSeconds(at)} / ${fmtSeconds(duration)} s`;
    ui.range.value = String(at);
    ui.range.setAttribute('aria-valuetext', `${fmtSeconds(at)} 秒，共 ${fmtSeconds(duration)} 秒`);
    const label = playing ? '暂停' : '播放';
    if (ui.play.textContent !== label) ui.play.textContent = label;
    ui.play.setAttribute('aria-pressed', playing ? 'true' : 'false');
  }

  function renderMeta() {
    renderMap();
    renderDistance();
    if (!hasViews()) return;
    const raw = snapshot.captureViews[captureIndex];
    if (document.activeElement !== ui.captureNo) ui.captureNo.value = String(captureIndex + 1);
    ui.capturePrev.disabled = captureIndex === 0;
    ui.captureNext.disabled = captureIndex === snapshot.views.length - 1;
    ui.captureLabel.textContent = `${raw.frame_id == null ? '' : `帧 ${raw.frame_id}`}${readHostCamera(raw) ? '' : ' 仅位置，沿用当前朝向'}`;
    ui.addCapture.textContent = `＋采集点 ${captureIndex + 1} 加入路径`;
    ui.addCapture.disabled = ui.captureGo.disabled = !snapshot.camera;
  }

  function renderMap() {
    const camera = playing && lastPose ? lastPose : snapshot?.camera;
    overview = tourOverview(snapshot?.views || [], isStale() ? [] : tour?.keyframes || [], camera, MAP_WIDTH, MAP_HEIGHT, 17);
    if (zoom !== 1) {
      const transform = ([x, y]) => [zoom * x + panX, zoom * y + panY];
      overview.captures = overview.captures.map(transform);
      overview.path = overview.path.map(transform);
      if (overview.position) overview.position = transform(overview.position);
    }
    const ctx = ui.map.getContext?.('2d');
    if (!ctx?.arc) return;
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.clearRect(0, 0, MAP_WIDTH, MAP_HEIGHT);
    ctx.lineJoin = ctx.lineCap = 'round';
    const { captures, path, position, heading } = overview;
    const cyan = '#86ead2', gold = '#f1c483', ink = '#091820';
    function dot([x, y], r, fill, border) {
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = fill; ctx.fill();
      if (border) { ctx.strokeStyle = border; ctx.lineWidth = 1.5; ctx.stroke(); }
    }
    function line(points, color, width) {
      ctx.beginPath();
      for (const [x, y] of points) ctx.lineTo(x, y);
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
    }
    line(captures, '#478f8c', 3.5);
    ctx.fillStyle = cyan;
    for (const [x, y] of captures) ctx.fillRect(x - 1.25, y - 1.25, 2.5, 2.5);
    ctx.setLineDash([5, 3]); line(path, gold, 2); ctx.setLineDash([]);
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.font = 'bold 10px system-ui';
    path.forEach((point, i) => {
      if (path.length <= 16 || i === 0 || i === path.length - 1) {
        // 镜头经常正好停在路径点上，编号避开白色箭头。
        let label = point;
        if (position && Math.hypot(point[0] - position[0], point[1] - position[1]) < 12) {
          const sign = point[0] < MAP_WIDTH / 2 ? 1 : -1;
          label = [point[0] + 20 * sign, point[1] + (point[1] < MAP_HEIGHT / 2 ? 16 : -16)];
          line([point, label], gold, 1);
        }
        dot(label, path.length > 99 ? 13 : 8, gold, ink);
        ctx.fillStyle = ink; ctx.fillText(String(i + 1), label[0], label[1], 24);
      } else if (path.length <= 100) dot(point, 2.5, gold, ink);
    });
    if (captures[captureIndex]) dot(captures[captureIndex], 10, 'transparent', cyan);
    if (position) {
      ctx.save(); ctx.translate(...position);
      if (heading !== null) {
        ctx.rotate(heading);
        ctx.beginPath(); ctx.moveTo(15, 0); ctx.lineTo(4, -5); ctx.lineTo(4, 5); ctx.closePath();
        ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.stroke(); ctx.fillStyle = 'white'; ctx.fill();
      }
      dot([0, 0], 4, 'white', ink);
      ctx.restore();
    }
  }

  function renderDistance() {
    const { distance, index } = nearestView();
    const proximity = proximityOf(distance);
    ui.meta.hidden = !hasViews();
    if (distance === null) {
      ui.dist.textContent = '距最近采集相机 —';
      ui.cov.textContent = hasViews() ? '无法判断远近' : '没有采集相机数据';
      ui.cov.className = 'tp-cov';
      ui.distHint.textContent = '';
      return;
    }
    ui.dist.textContent = `距采集相机 ${fmtUnits(distance)} 场景单位`;
    ui.dist.setAttribute('aria-label', `距最近采集相机的距离 ${fmtUnits(distance)} 场景单位`);
    ui.dist.title = `${index === null ? '' : `最近的是第 ${index + 1} 个采集视角；`}距离沿用输入场景的单位；位移不等于观测，画面不是几何真值。`;
    ui.cov.textContent = proximity === 'near' ? '在采集位置附近' : proximity === 'edge' ? '已偏离采集路径' : proximity === 'far' ? '离采集路径很远' : '无法判断远近';
    ui.cov.className = `tp-cov is-${proximity}`;
    // 距离只是位移：离采集位置远时，画面是外推，不是几何真值。
    ui.distHint.textContent = proximity === 'edge' || proximity === 'far'
      ? '距离仅表示位置差，不能判断该处是否被拍到。' : '';
  }

  function renderList() {
    ui.listBody.replaceChildren();
    ui.listWrap.hidden = !tour || isStale();
    if (ui.listWrap.hidden) return;
    const frames = tour.keyframes;
    const first = page * PAGE_SIZE, limit = Math.min(frames.length, first + PAGE_SIZE);
    ui.pages.hidden = frames.length <= PAGE_SIZE;
    ui.prevPage.disabled = page === 0;
    ui.nextPage.disabled = limit === frames.length;
    ui.pageNo.value = String(page + 1);
    ui.pageNo.max = String(Math.ceil(frames.length / PAGE_SIZE));
    ui.pageCount.textContent = `/ ${ui.pageNo.max} 页`;
    for (let i = first; i < limit; i++) {
      const frame = frames[i];
      const row = el('div', { class: 'tp-kf-row' },
        el('button', { class: 'tp-kf-go', type: 'button', title: `跳到路径点 ${i + 1}`, text: `跳到 ${i + 1}`, onclick: () => jumpTo(i) }),
        el('input', { class: 'tp-kf-t', type: 'number', disabled: !i, min: '0', step: 'any', value: String(round(frame.t, 6)), 'aria-label': `第 ${i + 1} 个路径点时间（秒）` }),
        el('span', { class: 'tp-unit', text: 's' }),
        el('button', { class: 'tp-kf-replace', type: 'button', title: `用当前视角替换路径点 ${i + 1}`, text: '用当前替换', onclick: () => run('tour-add-keyframe', { index: i }) }),
        el('button', { class: 'tp-kf-del', type: 'button', title: `移除路径点 ${i + 1}`, text: '移除', onclick: () => run('tour-remove-keyframe', { index: i }) }),
      );
      row.querySelector('.tp-kf-t').addEventListener('change', (event) => {
        try {
          setKeyframeTime(i, Number(event.target.value), 'user');
        } catch (error) {
          showNote(error.message, 'error');
          renderList();
        }
      });
      ui.listBody.append(row);
    }
  }

  function jumpTo(index) {
    stopPlay();
    page = Math.floor(index / PAGE_SIZE);
    renderList();
    run('tour-seek', { t: tour.keyframes[index].t });
  }

  // =========================================================================
  // 内部：DOM

  function build() {
    const button = (cls, text, title) => el('button', { class: `tp-btn tp-small ${cls}`, type: 'button', text, title });
    const mapTitle = el('strong', { class: 'tp-title' });
    const map = el('canvas', { class: 'tp-map', width: 2 * MAP_WIDTH, height: 2 * MAP_HEIGHT,
      'aria-label': '路线俯视图，青色采集点、金色路径点、白色当前镜头。可用下方序号定位。' });
    const fit = button('tp-fit', '全图', '恢复完整路线俯视图');
    const mapHint = el('p', { class: 'tp-hint' });
    const capturePrev = button('tp-capture-prev', '‹', '上一个采集点');
    const captureNext = button('tp-capture-next', '›', '下一个采集点');
    const captureNo = el('input', { class: 'tp-capture-no', type: 'number', min: '1', step: '1', 'aria-label': '采集点序号' });
    const captureCount = el('span', { class: 'tp-hint' });
    const captureLabel = el('span', { class: 'tp-capture-label tp-hint' });
    const captureGo = button('tp-capture-go', '定位', '跳到指定序号的采集机位');
    const addCapture = button('tp-add-capture', '＋采集点', '追加所选采集机位到路径末尾');
    const captureWrap = el('div', { class: 'tp-capture' },
      el('div', { class: 'tp-row' }, '采集点', capturePrev, captureNo, captureCount, captureNext, captureGo),
      el('div', { class: 'tp-row' }, captureLabel, el('span', { class: 'tp-spacer' }), addCapture));
    const kindSelect = el('select', { class: 'tp-kind', 'aria-label': '路径类型' },
      ...KINDS.map(([value, label]) => el('option', { value, text: label })));
    const generate = el('button', { class: 'tp-btn tp-primary', type: 'button', title: '按所选类型生成整条路径', text: '生成路径' });
    const play = el('button', { class: 'tp-btn tp-play', type: 'button', text: '播放', 'aria-pressed': 'false', 'aria-label': '播放或暂停' });
    const add = button('tp-add', '＋当前视角', '追加当前视角到路径末尾（K）');
    const reset = button('tp-reset tp-quiet', '清空路径', '清空当前路径，创建新路径前可恢复');
    const pathHint = el('p', { class: 'tp-hint' });
    const range = el('input', { class: 'tp-range', type: 'range', min: '0', step: '0.05', value: '0', 'aria-label': '时间轴' });
    const time = el('span', { class: 'tp-time', text: '0.0 / 0.0 s' });
    const dur = el('input', { class: 'tp-dur', type: 'number', min: String(MIN_DURATION), max: String(MAX_DURATION), step: '0.5', 'aria-label': '路径时长（秒）' });
    const badge = el('span', { class: 'tp-badge', text: '无路径' });
    const kf = el('span', { class: 'tp-kf', text: '0 关键帧' });
    const dist = el('span', { class: 'tp-dist', text: '距最近采集相机 —' });
    const cov = el('span', { class: 'tp-cov', text: '无法判断远近' });

    const staleText = el('span', { class: 'tp-stale-text' });
    const staleLoad = button('tp-restore', '恢复本场景路径');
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
    const prevPage = button('tp-prev-page', '上一页');
    const nextPage = button('tp-next-page', '下一页');
    const pageNo = el('input', { type: 'number', class: 'tp-page-no', min: '1', step: '1', 'aria-label': '路径点页码' });
    const pageCount = el('span', { class: 'tp-hint' });
    const pages = el('div', { class: 'tp-row tp-pages' }, prevPage, pageNo, pageCount, nextPage);
    const listWrap = el('div', { class: 'tp-kf-wrap', hidden: true },
      el('div', { class: 'tp-kf-head' }, el('span', { text: '路径点 · 到达时间' }), el('span', { class: 'tp-hint', text: '首点固定在 0 秒' })),
      listBody, pages);

    const advanced = el('details', { class: 'tp-adv' },
      el('summary', { text: '生成参数与数学曲线' }),
      el('div', { class: 'tp-grid' },
        el('label', { class: 'tp-field' }, el('span', { text: '侧向偏离' }), offset),
        el('label', { class: 'tp-field' }, el('span', { text: '半径' }), radius),
        el('label', { class: 'tp-field' }, el('span', { text: '种子' }), seed),
        el('label', { class: 'tp-field' }, el('span', { text: '公式采样' }), samples),
      ),
      el('p', { class: 'tp-hint', text: '长度沿用输入场景的单位，只有输入声明米制时才是米。' }),
      el('h4', { text: '数学曲线公式' }),
      el('p', { class: 'tp-hint', text: 't 是 0–1 的归一化时间，可用 pi、sin/cos 等；参数写成 JSON。' }),
      el('div', { class: 'tp-formula' },
        el('span', { class: 'tp-axis', text: 'eye' }), ...fEye,
        el('span', { class: 'tp-axis', text: 'target' }), ...fTarget,
        el('span', { class: 'tp-axis', text: '参数' }), fParams,
      ),
      el('div', { class: 'tp-row' }, formulaReset),
    );

    const distHint = el('p', { class: 'tp-hint tp-dist-hint' });
    const meta = el('div', { class: 'tp-row tp-meta' }, dist, cov);

    const root = el('div', { class: 'tp', tabindex: '0', role: 'region', 'aria-label': '轨迹工作台' },
      el('div', { class: 'tp-row tp-legend' }, mapTitle, el('span', { class: 'tp-spacer' }),
        el('span', { class: 'tp-rail', text: '● 采集' }), el('span', { class: 'tp-path', text: '┄ 路径' }), '➤ 当前', fit),
      map, mapHint, captureWrap,
      stale,
      note,
      el('div', { class: 'tp-head' },
        badge,
        kf,
        time,
      ),
      el('div', { class: 'tp-row tp-transport' }, add, el('span', { class: 'tp-spacer' }), reset, play),
      pathHint,
      el('div', { class: 'tp-row tp-timeline' }, range),
      el('div', { class: 'tp-row' }, el('label', { class: 'tp-field tp-check' }, loopBox, '循环播放'),
        el('label', { class: 'tp-durlabel' }, '总时长', dur, el('span', { class: 'tp-unit', text: 's' }))),
      listWrap,
      el('div', { class: 'tp-row' }, kindSelect, generate),
      advanced,
      el('div', { class: 'tp-row' }, importBtn, exportBtn, fileInput), keptNote,
      meta, distHint,
    );

    return {
      root, kindSelect, generate, play, add, reset, range, time, dur, badge, kf, dist, cov,
      map, fit, mapTitle, mapHint, capturePrev, captureNext, captureNo, captureCount, captureLabel,
      captureWrap, captureGo, addCapture, pathHint, pages, prevPage, nextPage, pageNo, pageCount, meta,
      stale, staleText, staleLoad, offset, radius, seed, samples, loopBox,
      fEye, fTarget, fParams, formulaReset, importBtn, exportBtn, fileInput, keptNote,
      note, listBody, listWrap, distHint,
    };
  }

  function appendWaypoint(capture) {
    if (isStale() && !canReplace()) return;
    run('tour-add-keyframe', { capture, fresh: isStale() });
  }

  function mapPoint(event) {
    const rect = ui.map.getBoundingClientRect();
    return [(event.clientX - rect.left) * MAP_WIDTH / rect.width, (event.clientY - rect.top) * MAP_HEIGHT / rect.height];
  }

  function canReplace() {
    const previous = kept.get(sceneKeyOf(readCurrent()?.asset));
    return !tour || !previous ||
      confirm(`将替换本场景已保留的 ${previous.keyframes.length} 个路径点。要保留请先下载 JSON。继续吗？`);
  }

  function bind() {
    ui.root.addEventListener('keydown', onKeyDown);
    ui.map.addEventListener('click', event => {
      const [x, y] = mapPoint(event);
      const index = pickWaypoint(overview.captures, x, y, 10);
      if (index >= 0) return run('tour-capture', { index });
      const waypoint = pickWaypoint(overview.path, x, y, 10);
      if (waypoint >= 0) jumpTo(waypoint);
    });
    ui.map.addEventListener('wheel', event => {
      if (event.ctrlKey || !event.deltaY) return;
      event.preventDefault();
      const [x, y] = mapPoint(event);
      const next = clamp(zoom * (event.deltaY < 0 ? 1.5 : 1 / 1.5), 1, 64);
      panX = clamp(x - (x - panX) * next / zoom, MAP_WIDTH * (1 - next), 0);
      panY = clamp(y - (y - panY) * next / zoom, MAP_HEIGHT * (1 - next), 0);
      zoom = next;
      renderMap();
    }, { passive: false });
    ui.fit.addEventListener('click', () => { zoom = 1; panX = panY = 0; renderMap(); });
    ui.capturePrev.addEventListener('click', () => run('tour-capture', { index: captureIndex - 1 }));
    ui.captureNext.addEventListener('click', () => run('tour-capture', { index: captureIndex + 1 }));
    ui.captureNo.addEventListener('input', () => {
      const index = Number(ui.captureNo.value) - 1;
      if (!Number.isInteger(index) || !snapshot?.views[index]) {
        ui.addCapture.disabled = ui.captureGo.disabled = true;
        return;
      }
      captureIndex = index;
      renderMeta();
    });
    ui.captureNo.addEventListener('change', () => { ui.captureNo.value = String(captureIndex + 1); renderMeta(); });
    ui.captureNo.addEventListener('keydown', event => {
      if (event.key === 'Enter') run('tour-capture', { index: Number(ui.captureNo.value) - 1 });
    });
    ui.captureGo.addEventListener('click', () => run('tour-capture', { index: Number(ui.captureNo.value) - 1 }));
    ui.addCapture.addEventListener('click', () => appendWaypoint(captureIndex));
    ui.prevPage.addEventListener('click', () => { page--; renderList(); });
    ui.nextPage.addEventListener('click', () => { page++; renderList(); });
    ui.pageNo.addEventListener('change', () => {
      page = clamp(Math.trunc(Number(ui.pageNo.value)) || 1, 1, Number(ui.pageNo.max)) - 1;
      renderList();
    });
    ui.generate.addEventListener('click', () => {
      if (canReplace()) run('tour-generate', { kind: ui.kindSelect.value });
    });
    ui.play.addEventListener('click', () => run(playing ? 'tour-pause' : 'tour-play'));
    ui.add.addEventListener('click', () => appendWaypoint());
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
      stopPlay();
      try { seek(Number(ui.range.value), 'silent'); }
      catch (error) { showNote(error.message, 'error'); render(); }
    });
    ui.range.addEventListener('change', () => {
      if (!tour) return;
      notify('tour-seek', { time: round(time) }, 'user');
      renderMeta();
    });
    ui.loopBox.addEventListener('change', () => {
      loop = ui.loopBox.checked;
      if (tour && !isStale()) tour.loop = loop;
    });
    ui.formulaReset.addEventListener('click', () => {
      fillFormulaInputs(formulaTemplate());
      ui.kindSelect.value = 'formula';
    });
    ui.importBtn.addEventListener('click', () => ui.fileInput.click());
    ui.fileInput.addEventListener('change', async () => {
      const file = ui.fileInput.files && ui.fileInput.files[0];
      if (!file) return;
      ui.fileInput.value = '';
      const before = snapshot;
      const text = await file.text();
      if (!before || side !== before.side || snapshot?.key !== before.key) return showNote('场景已切换，请重新导入。', 'error');
      if (!canReplace()) return;
      const result = await run('tour-import', { json: text, side });
      if (result) showNote(`已导入 ${file.name}。`, 'ok');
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
