// 轨迹面板的 DOM 级回归：最小 DOM 桩 + 假 host，不启动浏览器、不碰渲染器。
// 覆盖：生成/播放/定位/关键帧/时长/导入导出、双视口选侧（左读右写回归）、
// 活动栏新建、既有路径按所属栏播放与编辑、apply 失败必须非成功回执。
import test from 'node:test';
import assert from 'node:assert/strict';

// ---------------------------------------------------------------------------
// 最小 DOM 桩：只实现面板用到的节点能力

class FakeNode {
  constructor(tag) {
    this.tagName = tag ? tag.toUpperCase() : '';
    this.children = [];
    this.attributes = {};
    this.listeners = new Map();
    this.dataset = {};
    this.className = '';
    this.textContent = '';
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.type = '';
    this.files = null;
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  setAttribute(name, value) {
    this.attributes[name] = String(value);
    if (name === 'value') this.value = String(value);
    if (name === 'hidden') this.hidden = true;
  }
  getAttribute(name) { return this.attributes[name]; }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  fire(type, event) { for (const fn of this.listeners.get(type) || []) fn(event); }
  get childElementCount() { return this.children.length; }
  querySelector(selector) {
    const cls = selector.startsWith('.') ? selector.slice(1) : null;
    const walk = (node) => {
      for (const child of node.children) {
        if (!(child instanceof FakeNode)) continue;
        if (cls && String(child.className).split(/\s+/).includes(cls)) return child;
        const found = walk(child);
        if (found) return found;
      }
      return null;
    };
    return walk(this);
  }
  focus() {} blur() {} click() {} remove() {}
}
class FakeText extends FakeNode {
  constructor(text) { super(''); this.textContent = String(text); }
}

globalThis.Node = FakeNode;
globalThis.document = {
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => new FakeText(text),
  querySelector: () => null,
  head: new FakeNode('head'),
  body: new FakeNode('body'),
};

const frames = new Map();
let frameId = 1;
let clock = performance.now();
globalThis.requestAnimationFrame = (cb) => { const id = frameId++; frames.set(id, cb); return id; };
globalThis.cancelAnimationFrame = (id) => { frames.delete(id); };
function pump(ms) {
  clock += ms;
  const callbacks = [...frames.values()];
  frames.clear();
  for (const cb of callbacks) cb(clock);
}

const { createTourPanel } = await import(new URL('../web/studio-tour.mjs', import.meta.url).href);

// ---------------------------------------------------------------------------
// 假 host：左右是两个不同场景、不同相机

function setup() {
  const leftCamera = { eye: [0, 2, 0], target: [0, 1.5, -5], up: [0, 1, 0], projection: { kind: 'perspective', fovY: 60 } };
  const rightCamera = { eye: [30, 8, 30], target: [31, 7.4, 29.6], up: [0, 1, 0], projection: { kind: 'perspective', fovY: 58 } };
  const panes = {
    left: { asset: 'scene-A', camera: leftCamera, captureViews: [[0, 2, 0], [1, 2, -1], [2, 2, -2], [3, 2, -3], [4, 2, -4], [5, 2, -5]].map((p) => ({ eye: p })) },
    right: { asset: 'scene-B', camera: rightCamera, captureViews: [] },
  };
  const host = {
    active: 'left',
    ready: false,
    failApply: false,
    applied: [],
    log: [],
    errors: [],
    current(side) {
      if (!this.ready) throw new Error('画面尚未就绪');
      const id = side || this.active;
      const pane = panes[id];
      return {
        side: id,
        camera: pane.camera,
        captureViews: pane.captureViews,
        bounds: { min: [-5, 0, -6], max: [5, 3, 2] },
        asset: pane.asset,
      };
    },
    apply(pose, side) {
      if (this.failApply) throw new TypeError('pose.eye must be [x, y, z] with finite numbers');
      this.applied.push({ pose: JSON.parse(JSON.stringify(pose)), side });
      panes[side].camera = { ...pose };
    },
    notify(kind, detail) { this.log.push({ kind, detail }); },
    reportError(error) { this.errors.push(error); },
  };
  const container = new FakeNode('section');
  container.setAttribute('id', 'tour-panel');
  const panel = createTourPanel(container, host, {});
  return { panel, host, panes, container, root: container.children[0], leftCamera, rightCamera };
}

// ---------------------------------------------------------------------------

test('生成、播放、定位、关键帧、时长与 JSON 往返', async () => {
  const { panel, host, container } = setup();
  // 画面没就绪时挂载：不误报，state 仍可用
  let state = panel.state();
  assert.equal(state.kind, null);
  assert.equal(state.keyframes, 0);
  assert.deepEqual(host.errors, []);
  host.ready = true;

  let result = await panel.action('tour-generate', { kind: 'track' }); // track 是 capture 的别名
  assert.equal(result.ok, true);
  assert.equal(result.state.kind, 'capture');
  assert.equal(result.state.keyframes, 6);
  assert.equal(host.applied.at(-1).side, 'left');
  assert.deepEqual(Object.keys(host.applied.at(-1).pose).sort(), ['eye', 'projection', 'target', 'up']);
  assert.equal(result.state.distanceUnit, 'scene');

  result = await panel.action('tour-play', { speed: 2 });
  assert.equal(result.state.playing, true);
  pump(100); pump(100); pump(100);
  assert.ok(panel.state().time > 0.4, `播放应推进时间，实际 ${panel.state().time}`);
  await panel.action('tour-pause');

  result = await panel.action('tour-seek', { t: 1.5 });
  assert.ok(Math.abs(result.state.time - 1.5) < 1e-6);
  result = await panel.action('tour-seek', { time: 99 });
  assert.ok(Math.abs(result.state.time - result.state.duration) < 1e-6);

  const before = panel.state().keyframes;
  result = await panel.action('tour-add-keyframe', { t: 0.37 });
  assert.equal(result.state.keyframes, before + 1);
  result = await panel.action('tour-remove-keyframe', { t: 0.37 });
  assert.equal(result.state.keyframes, before);
  result = await panel.action('tour-remove-keyframe', { index: 0 });
  assert.equal(result.ok, true);

  const exported = await panel.action('tour-export');
  const doc = JSON.parse(exported.json);
  assert.equal(doc.schema, 'viewer-tour/v1');
  assert.equal(doc.space, 'display-y-up');
  assert.equal(doc.keyframes[0].t, 0);
  for (let i = 1; i < doc.keyframes.length; i++) assert.ok(doc.keyframes[i].t > doc.keyframes[i - 1].t);

  result = await panel.action('tour-duration', { duration: 20 });
  assert.ok(Math.abs(result.state.duration - 20) < 1e-6);
  const scaled = JSON.parse((await panel.action('tour-export')).json);
  assert.ok(scaled.keyframes.at(-1).t <= 20 + 1e-9);

  result = await panel.action('tour-import', { json: exported.json });
  assert.equal(result.ok, true);
  assert.equal(result.state.keyframes, doc.keyframes.length);

  // 键盘：空格播放，K 加帧
  container.children[0].fire('keydown', { key: ' ', preventDefault() {}, target: { tagName: 'DIV' } });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(panel.state().playing, true);
  container.children[0].fire('keydown', { key: 'k', preventDefault() {}, target: { tagName: 'DIV' } });
  await new Promise((resolve) => setTimeout(resolve, 0));
  await panel.action('tour-pause');
  assert.deepEqual(host.errors, []);
});

test('显式右侧生成读右相机、写右侧；apply 失败必须非成功回执', async () => {
  const { panel, host, panes, rightCamera } = setup();
  host.ready = true;
  const leftBefore = JSON.stringify(panes.left.camera);

  const result = await panel.action('tour-generate', { kind: 'orbit', side: 'right', duration: 4 });
  assert.equal(result.state.side, 'right');
  assert.equal(result.state.scene, 'scene-B');
  assert.equal(host.applied.at(-1).side, 'right');
  const pose = host.applied.at(-1).pose;
  assert.ok(Math.abs(pose.target[0] - rightCamera.target[0]) < 1e-6);
  assert.ok(Math.abs(pose.eye[0] - rightCamera.eye[0]) < 1e-3);
  assert.equal(JSON.stringify(panes.left.camera), leftBefore);
  assert.equal(result.state.distance, null);
  assert.equal(result.state.proximity, 'unknown');

  // 没有采集相机时 capture 必须拒绝，不能拿自动路径冒充采集
  await assert.rejects(
    panel.action('tour-generate', { kind: 'capture', side: 'right' }),
    (error) => error.code === 'no-capture',
  );

  // 视口拒绝这一帧：命令必须失败
  host.failApply = true;
  await assert.rejects(
    panel.action('tour-generate', { kind: 'orbit', radius: 3, duration: 3 }),
    (error) => error.code === 'apply-failed',
  );
  host.failApply = false;
  assert.deepEqual(host.errors, []);
});

test('界面新建路径用当前活动栏；既有路径的播放/定位/编辑只用所属栏', async () => {
  const { panel, host, panes, root } = setup();
  host.ready = true;
  host.active = 'left';
  await panel.action('tour-generate', { kind: 'capture', side: 'left', duration: 6 });
  assert.equal(panel.state().side, 'left');

  // 关闭联动后选中右栏，界面上不指定 side 点“生成”：必须用右栏
  const leftBefore = JSON.stringify(panes.left.camera);
  host.active = 'right';
  root.querySelector('.tp-kind').value = 'orbit';
  root.querySelector('.tp-primary').fire('click');
  await new Promise((resolve) => setTimeout(resolve, 20));
  let state = panel.state();
  assert.equal(state.kind, 'orbit');
  assert.equal(state.side, 'right');
  assert.equal(host.applied.at(-1).side, 'right');
  assert.equal(JSON.stringify(panes.left.camera), leftBefore);

  // 活动栏切回左栏，播放/定位/编辑右栏路径仍只用右栏
  host.active = 'left';
  await panel.action('tour-play');
  pump(120); pump(120);
  assert.equal(host.applied.at(-1).side, 'right');
  await panel.action('tour-pause');
  await panel.action('tour-seek', { t: 2 });
  assert.equal(host.applied.at(-1).side, 'right');
  await panel.action('tour-duration', { duration: 8 });
  assert.equal(host.applied.at(-1).side, 'right');
  assert.equal(panel.state().side, 'right');
  assert.deepEqual(host.errors, []);
});
