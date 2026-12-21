#!/usr/bin/env node
// Headful, discrete-GPU E2E for the unified scene viewer.
//
// Usage:
//   node viewer/studio/tests/check_studio.cjs --scene /path/to/export [--out DIR]
//   node viewer/studio/tests/check_studio.cjs --scene fixture [--out DIR]
//
// It starts exactly one foreground `python3 -m viewer open ... --no-browser --single
// --ready-file ...` on 127.0.0.1, opens that URL with Playwright 1.64.1's Edge
// (headed, PRIME/EGL) and drives the *same page* through the real CLI:
//   ctl --session READY state
//   ctl --session READY gesture --args '{"kind":"rotate","dx":25,"dy":0}'
//   ctl --session READY events  --args '{"since":0}'
//   ctl --session READY snapshot --out FILE
//
// It also generates a tiny RGB PLY with two window ids, two frames and two
// original images, so provenance/filter behavior is testable without touching
// the supplied export. The supplied scene directory is only read, never written.
//
// This file is intentionally standalone: no test framework and no extra files.
// The runner owns the service and browser; both are closed in `finally`. On
// failure a page screenshot, the page state and the CLI state are kept in OUT.
'use strict';

const fs = require('node:fs');
const fsp = fs.promises;
const path = require('node:path');
const os = require('node:os');
const crypto = require('node:crypto');
const {spawn, execFile} = require('node:child_process');
const {promisify} = require('node:util');
const assert = require('node:assert/strict');

const execFileAsync = promisify(execFile);
const ROOT = path.resolve(__dirname, '../../..');
const PLAYWRIGHT_ROOT = path.join(ROOT, 'viewer', 'tools', 'node_modules', 'playwright-core');
const PYTHON = process.env.PYTHON || 'python3';
const PRIME_ENV = {
  __NV_PRIME_RENDER_OFFLOAD: '1',
  __GLX_VENDOR_LIBRARY_NAME: 'nvidia',
  __EGL_VENDOR_LIBRARY_FILENAMES: '/usr/share/glvnd/egl_vendor.d/10_nvidia.json',
};
const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

// A valid 1x1 PNG is enough for the original-image route; the viewer only checks
// suffix, existence and MIME, not pixels.
const TINY_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
);

let chromium;
try {
  ({chromium} = require(PLAYWRIGHT_ROOT));
} catch (error) {
  console.error(`无法加载 Playwright 1.64.1：${PLAYWRIGHT_ROOT}\n${error.message}`);
  process.exit(2);
}

const log = (message) => process.stdout.write(`${new Date().toISOString()} ${message}\n`);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function usage() {
  return [
    '用法：node viewer/studio/tests/check_studio.cjs --scene EXPORT|fixture [选项]',
    '',
    '  --scene PATH       真实 export 目录 / scene.json；或字面量 fixture',
    '  --out DIR          截图和 JSON 输出目录；默认 out/check-studio-<时间戳>',
    '  --browser PATH     Edge/Chromium 可执行文件；默认 /usr/bin/microsoft-edge',
    '  --timeout SEC      单次页面等待上限；默认 240',
    '  --keep             保留临时夹具/服务日志（失败时默认保留）',
    '  --help             显示本说明',
  ].join('\n');
}

function parseArgs(argv) {
  const opts = {scene: null, out: null, browser: null, timeout: 240, keep: false};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') {
      process.stdout.write(`${usage()}\n`);
      process.exit(0);
    }
    const value = () => {
      if (i + 1 >= argv.length) throw new Error(`${arg} 缺少参数`);
      return argv[++i];
    };
    if (arg === '--scene') opts.scene = value();
    else if (arg.startsWith('--scene=')) opts.scene = arg.slice('--scene='.length);
    else if (arg === '--out') opts.out = value();
    else if (arg.startsWith('--out=')) opts.out = arg.slice('--out='.length);
    else if (arg === '--browser') opts.browser = value();
    else if (arg.startsWith('--browser=')) opts.browser = arg.slice('--browser='.length);
    else if (arg === '--timeout') opts.timeout = Number(value());
    else if (arg === '--keep') opts.keep = true;
    else throw new Error(`未知参数：${arg}\n${usage()}`);
  }
  if (!opts.scene) throw new Error(`缺少 --scene\n${usage()}`);
  if (!Number.isFinite(opts.timeout) || opts.timeout < 60) throw new Error('--timeout 至少 60 秒');
  opts.timeout = Math.round(opts.timeout);
  return opts;
}

function edgePath(explicit) {
  const candidates = [
    explicit,
    process.env.EDGE,
    process.env.CHROME,
    '/usr/bin/microsoft-edge',
    '/usr/bin/microsoft-edge-stable',
    '/usr/bin/google-chrome',
  ].filter(Boolean);
  for (const candidate of candidates) {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
  }
  throw new Error(`找不到 Edge/Chromium：${candidates.join(', ')}；用 --browser PATH 指定`);
}

function sha256(bytes) {
  return crypto.createHash('sha256').update(bytes).digest('hex');
}

function writeJson(file, value) {
  fs.mkdirSync(path.dirname(file), {recursive: true});
  fs.writeFileSync(file, `${JSON.stringify(value, null, 2)}\n`);
}

function plyFor(points) {
  const lines = [
    'ply',
    'format binary_little_endian 1.0',
    `element vertex ${points.length}`,
    'property float x',
    'property float y',
    'property float z',
    'property uchar red',
    'property uchar green',
    'property uchar blue',
    'property uchar window_id',
    'end_header',
    '',
  ];
  const header = Buffer.from(lines.join('\n'), 'ascii');
  const body = Buffer.alloc(points.length * 16);
  points.forEach((p, i) => {
    body.writeFloatLE(p.x, i * 16);
    body.writeFloatLE(p.y, i * 16 + 4);
    body.writeFloatLE(p.z, i * 16 + 8);
    body[i * 16 + 12] = p.r;
    body[i * 16 + 13] = p.g;
    body[i * 16 + 14] = p.b;
    body[i * 16 + 15] = p.window;
  });
  return Buffer.concat([header, body]);
}

// Tiny fixture: 8 points, two window ids (12, 13), two frames (12:0, 13:1),
// two registered PNGs. Runs are contiguous and cover the whole file.
function makeFixture(root) {
  const dir = path.join(root, 'fixture');
  fs.mkdirSync(dir, {recursive: true});
  const points = [
    {x: 0, y: 0, z: 0, r: 240, g: 60, b: 60, window: 12},
    {x: 1, y: 0, z: 0, r: 240, g: 60, b: 60, window: 12},
    {x: 0, y: 1, z: 0, r: 240, g: 60, b: 60, window: 12},
    {x: 1, y: 1, z: 0, r: 240, g: 60, b: 60, window: 12},
    {x: 0, y: 0, z: 1, r: 50, g: 160, b: 240, window: 13},
    {x: 1, y: 0, z: 1, r: 50, g: 160, b: 240, window: 13},
    {x: 0, y: 1, z: 1, r: 50, g: 160, b: 240, window: 13},
    {x: 1, y: 1, z: 1, r: 50, g: 160, b: 240, window: 13},
  ];
  const cloud = plyFor(points);
  fs.writeFileSync(path.join(dir, 'cloud.ply'), cloud);
  fs.writeFileSync(path.join(dir, 'rgb_12_0.png'), TINY_PNG);
  fs.writeFileSync(path.join(dir, 'rgb_13_1.png'), TINY_PNG);
  const sources = {
    schema: 'pointcloud-provenance/v1',
    point_count: points.length,
    pointcloud_sha256: sha256(cloud),
    frame_index_meaning: '夹具窗口内原始帧，从 0 开始',
    runs: [[0, 4, 12, 0], [4, 4, 13, 1]],
    windows: {
      '12': {original_frames: 1, model_frames: 1, excluded_prefix: 0},
      '13': {original_frames: 2, model_frames: 2, excluded_prefix: 0},
    },
    frames: [
      {
        window_id: 12, frame_id: 0, model_input_index: 0,
        timestamp_ns: '1788943476010485172', rgb_path: 'rgb_12_0.png',
      },
      {
        window_id: 13, frame_id: 1, model_input_index: 1,
        timestamp_ns: '1788943476011485172', rgb_path: 'rgb_13_1.png',
      },
    ],
  };
  writeJson(path.join(dir, 'sources.json'), sources);
  const config = {
    title: '工作台 E2E 夹具',
    default: 'fixture-source',
    methods: [
      {
        id: 'fixture-source',
        title: '夹具点云 · 有来源',
        description: '两窗、两帧、两张登记原图',
        ply: 'fixture/cloud.ply',
        provenance: 'fixture/sources.json',
      },
      {
        id: 'fixture-nosource',
        title: '夹具点云 · 无来源',
        ply: 'fixture/cloud.ply',
      },
    ],
  };
  const configPath = path.join(root, 'fixture-config.json');
  writeJson(configPath, config);
  return {dir, cloudPath: path.join(dir, 'cloud.ply'), sourcesPath: path.join(dir, 'sources.json'), configPath};
}

async function waitForFile(file, child, timeoutMs, logs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (child.exitCode !== null || child.signalCode !== null) {
      throw new Error(
        `viewer open 提前退出（exit=${child.exitCode}, signal=${child.signalCode}）\n` +
        `stdout:\n${logs.stdout()}\nstderr:\n${logs.stderr()}`,
      );
    }
    if (fs.existsSync(file)) {
      try {
        const document = JSON.parse(fs.readFileSync(file, 'utf8'));
        if (document && document.url && document.session) return document;
      } catch {
        // The CLI writes atomically, but a transient read is still harmless.
      }
    }
    await sleep(100);
  }
  throw new Error(
    `等待 ready 文件超时（${timeoutMs}ms）：${file}\n` +
    `stdout:\n${logs.stdout()}\nstderr:\n${logs.stderr()}`,
  );
}

async function startService(inputs, tempDir, timeoutMs, layout = 'single') {
  assert.ok(['single', 'compare'].includes(layout));
  const readyPath = path.join(tempDir, 'ready.json');
  const child = spawn(
    PYTHON,
    ['-m', 'viewer', 'open', ...inputs, '--no-browser', `--${layout}`, '--ready-file', readyPath],
    {
      cwd: ROOT,
      env: {...process.env, PYTHONPATH: ROOT},
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  );
  let stdout = '';
  let stderr = '';
  child.stdout.on('data', (chunk) => { stdout += chunk.toString(); });
  child.stderr.on('data', (chunk) => { stderr += chunk.toString(); });
  const logs = {stdout: () => stdout, stderr: () => stderr.replace(/#token=[A-Za-z0-9_-]+/g, '#token=[redacted]')};
  try {
    const ready = await waitForFile(readyPath, child, timeoutMs, logs);
    const session = path.isAbsolute(ready.session)
      ? ready.session
      : path.resolve(path.dirname(readyPath), ready.session);
    const details = JSON.parse(fs.readFileSync(session, 'utf8'));
    return {child, ready, readyPath, session, details, logs, stop: () => stopService({child})};
  } catch (error) {
    // The service may have bound a port before the ready file became usable.
    await stopService({child});
    throw error;
  }
}

function waitChild(child, timeoutMs) {
  return new Promise((resolve) => {
    if (child.exitCode !== null || child.signalCode !== null) return resolve();
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      child.off('exit', finish);
      resolve();
    };
    const timer = setTimeout(finish, timeoutMs);
    child.once('exit', finish);
  });
}

async function stopService(service) {
  if (!service) return;
  const child = service.child;
  try {
    if (child.exitCode === null && child.signalCode === null) {
      child.kill('SIGTERM');
      await waitChild(child, 6000);
    }
    if (child.exitCode === null && child.signalCode === null) {
      child.kill('SIGKILL');
      await waitChild(child, 2000);
    }
  } catch {
    // Cleanup must never hide the real failure.
  }
}

function parseJsonOutput(stdout, action) {
  const lines = String(stdout || '').split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i--) {
    try {
      const value = JSON.parse(lines[i]);
      if (value && typeof value === 'object') return value;
    } catch {
      // keep looking
    }
  }
  throw new Error(`ctl ${action} 没有返回 JSON：${JSON.stringify(stdout).slice(0, 2000)}`);
}

async function ctl(service, action, args = {}, opts = {}) {
  const timeout = opts.timeout || 110;
  const argv = [
    '-m', 'viewer', 'ctl', '--session', service.session, action,
    ...(opts.argsFile ? ['--args-file', opts.argsFile] : ['--args', JSON.stringify(args || {})]),
    '--timeout', String(timeout),
  ];
  if (opts.out) argv.push('--out', opts.out);
  let result;
  try {
    result = await execFileAsync(PYTHON, argv, {
      cwd: ROOT,
      env: {...process.env, PYTHONPATH: ROOT},
      timeout: timeout * 1000 + 15000,
      maxBuffer: 64 * 1024 * 1024,
      encoding: 'utf8',
    });
  } catch (error) {
    const stdout = error.stdout || '';
    const stderr = error.stderr || '';
    throw new Error(
      `ctl ${action} 失败：${error.message}\n` +
      `args=${JSON.stringify(args)}\nstdout:\n${stdout.slice(-8000)}\nstderr:\n${stderr.slice(-8000)}`,
    );
  }
  return parseJsonOutput(result.stdout, action);
}

async function pageState(page) {
  return page.evaluate(() => {
    try {
      return window.studio && typeof window.studio.getState === 'function'
        ? window.studio.getState()
        : null;
    } catch (error) {
      return {error: String(error && error.message ? error.message : error)};
    }
  });
}

function finiteVec3(value) {
  return Array.isArray(value) && value.length === 3 && value.every((item) => typeof item === 'number' && Number.isFinite(item));
}

function cameraValid(camera) {
  return !!camera && finiteVec3(camera.eye) && finiteVec3(camera.target) && finiteVec3(camera.up);
}

function cameraDelta(a, b) {
  if (!cameraValid(a) || !cameraValid(b)) return Infinity;
  return Math.max(
    Math.hypot(a.eye[0] - b.eye[0], a.eye[1] - b.eye[1], a.eye[2] - b.eye[2]),
    Math.hypot(a.target[0] - b.target[0], a.target[1] - b.target[1], a.target[2] - b.target[2]),
  );
}

function pointCount(side) {
  const renderer = side && side.renderer ? side.renderer : {};
  for (const value of [renderer.visiblePoints, renderer.render && renderer.render.vertices, side && side.drawn, renderer.vertices]) {
    if (typeof value === 'number' && Number.isFinite(value)) return value;
  }
  return null;
}

function effectiveColorMode(side) {
  const renderer = (side && side.renderer) || {};
  if (typeof renderer.effectiveColorMode === 'number') return renderer.effectiveColorMode;
  if (renderer.render && typeof renderer.render.effectiveColorMode === 'number') return renderer.render.effectiveColorMode;
  return null;
}

function gpuReport(side) {
  const renderer = (side && side.renderer) || {};
  const device = renderer.device || {};
  const name = String(
    renderer.gpuName || renderer.deviceName || renderer.gpu || device.renderer || device.gpuName || renderer.renderer || '',
  );
  const software = typeof renderer.software === 'boolean'
    ? renderer.software
    : typeof device.software === 'boolean'
      ? device.software
      : /swiftshader|llvmpipe|software|subzero/i.test(name);
  const count = renderer.gaussianCount ?? renderer.splatCount
    ?? (renderer.render && renderer.render.gaussianCount) ?? renderer.points;
  return {name, software, count};
}

function assertPointSide(side, label) {
  assert.equal(side.representation, 'points', `${label} 应为点云`);
  assert.ok(cameraValid(side.camera), `${label} camera 不是有限 XYZ`);
  const count = pointCount(side);
  assert.ok(typeof count === 'number' && Number.isFinite(count) && count >= 0, `${label} 没有有限可见点数`);
  const gpu = gpuReport(side);
  assert.ok(gpu.name, `${label} 没有上报 renderer/GPU 名`);
  assert.equal(gpu.software, false, `${label} 使用软件渲染：${gpu.name}`);
}

function assertGaussianSide(side, label) {
  assert.equal(side.representation, 'gaussian', `${label} 应为 3DGS`);
  assert.ok(cameraValid(side.camera), `${label} camera 不是有限 XYZ`);
  const gpu = gpuReport(side);
  assert.ok(gpu.name, `${label} 没有上报 renderer/GPU 名`);
  assert.equal(gpu.software, false, `${label} 使用软件渲染：${gpu.name}`);
  assert.ok(typeof gpu.count === 'number' && Number.isFinite(gpu.count) && gpu.count > 0, `${label} 高斯数量非有限或为 0`);
}

function assertPng(file) {
  assert.ok(fs.existsSync(file), `截图不存在：${file}`);
  const bytes = fs.readFileSync(file);
  assert.ok(bytes.length > 1024, `截图过小：${file} (${bytes.length} bytes)`);
  assert.deepEqual([...bytes.subarray(0, 8)], [...PNG_MAGIC], `不是 PNG：${file}`);
  return bytes;
}

function eventList(value) {
  return Array.isArray(value && value.events) ? value.events : [];
}

function findEvent(events, predicate) {
  return events.find((event) => event && predicate(event)) || null;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  const out = path.resolve(opts.out || path.join(ROOT, 'out', `check-studio-${stamp}`));
  fs.mkdirSync(out, {recursive: true});
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'studio-e2e-'));
  const result = {
    passed: false,
    headless: false,
    scene: opts.scene,
    out,
    temp,
    started: new Date().toISOString(),
    steps: [],
    skipped: [],
    warnings: [],
    errors: [],
    pageErrors: [],
    consoleErrors: [],
    artifacts: {},
    service: null,
    checks: {},
  };
  let browser = null, browserProcess = null;
  let page = null;
  let service = null;
  let failed = false;

  const pageErrors = [];
  const consoleErrors = [];

  const recordStep = (name, ok, startedAt, detail) => {
    result.steps.push({
      name,
      ok,
      ms: Date.now() - startedAt,
      ...(detail === undefined ? {} : {detail}),
    });
  };

  const step = async (name, fn) => {
    const startedAt = Date.now();
    log(`▶ ${name}`);
    try {
      const detail = await fn();
      result.checks[name] = true;
      recordStep(name, true, startedAt, detail);
      log(`✓ ${name} (${Date.now() - startedAt}ms)`);
      return detail;
    } catch (error) {
      result.checks[name] = false;
      recordStep(name, false, startedAt, String(error && error.message ? error.message : error));
      throw error;
    }
  };

  const skip = (name, reason) => {
    result.skipped.push({name, reason});
    result.checks[name] = null;
    log(`○ ${name}: ${reason}`);
  };

  const ensureSamePage = async () => {
    const live = await pageState(page);
    assert.ok(live, 'window.studio.getState() 不存在');
    assert.equal(live.schema, 'viewer-state/v1', '页面状态 schema 不正确');
    assert.ok(typeof live.pageId === 'string' && live.pageId.length > 0, '页面缺少 pageId');
    const cli = await ctl(service, 'state', {}, {timeout: 60});
    assert.equal(cli.schema, 'viewer-state/v1', 'CLI 状态 schema 不正确');
    assert.equal(cli.pageId, live.pageId, 'CLI 与页面不是同一个工作台页面');
    return cli;
  };

  const waitSide = async (side, representation, asset) => {
    await page.waitForFunction(
      ({side, representation, asset}) => {
        const state = window.studio && window.studio.getState ? window.studio.getState() : null;
        const pane = state && state.sides ? state.sides[side] : null;
        return !!(
          state && state.ready && pane && pane.ready &&
          (!representation || pane.representation === representation) &&
          (!asset || pane.asset === asset)
        );
      },
      {side, representation: representation || null, asset: asset || null},
      {timeout: opts.timeout * 1000, polling: 100},
    );
    return ensureSamePage();
  };

  const actualSelect = async (side, assetId, representation) => {
    const index = side === 'left' ? 0 : 1;
    const pane = page.locator('#viewports .pane').nth(index);
    await pane.locator('select.asset').selectOption(assetId);
    if (representation) await pane.locator('select.representation').selectOption(representation);
  };

  const humanDrag = async (side, dx, dy, {wheel = false} = {}) => {
    const canvas = page.frameLocator(`#${side}-frame`).locator('canvas');
    await canvas.waitFor({state: 'visible', timeout: 60000});
    const box = await canvas.boundingBox();
    assert.ok(box && box.width > 20 && box.height > 20, `${side} canvas 没有可用尺寸`);
    const x = box.x + box.width / 2;
    const y = box.y + box.height / 2;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + dx, y + dy, {steps: 10});
    if (wheel) await page.mouse.wheel(0, 18);
    await page.mouse.up();
    await sleep(350);
  };

  const snapshot = async (name) => {
    const file = path.join(out, `${name}.png`);
    const response = await ctl(service, 'snapshot', {}, {out: file, timeout: 110});
    assert.ok(response && response.ok === true, `snapshot ${name} 回执失败`);
    const bytes = assertPng(file);
    assert.ok(response.state, `snapshot ${name} 没有状态 sidecar`);
    const sidecar = response.state;
    assert.ok(fs.existsSync(sidecar), `snapshot ${name} 的 sidecar 不存在：${sidecar}`);
    const meta = JSON.parse(fs.readFileSync(sidecar, 'utf8'));
    assert.equal(meta.png, file, `snapshot ${name} 的 sidecar 指向另一张 PNG`);
    assert.equal(meta.bytes, bytes.length, `snapshot ${name} 的 sidecar 字节数不一致`);
    assert.ok(meta.state && meta.state.schema === 'viewer-state/v1', `snapshot ${name} 的 sidecar 缺少页面状态`);
    assert.ok(meta.state.pageId, `snapshot ${name} 的 sidecar 缺少 pageId`);
    const live = await pageState(page);
    assert.ok(live && live.pageId, `snapshot ${name} 时页面 state 不可用`);
    assert.equal(meta.state.pageId, live.pageId,
      `snapshot ${name} 的 PNG/JSON 不属于当前工作台页面`);
    result.artifacts[name] = file;
    result.artifacts[`${name}.json`] = sidecar;
    return {file, response, sidecar, meta, bytes};
  };

  // Wait until the GS renderer has stopped moving and two more frames have been
  // presented. Spark's sort is asynchronous; a screenshot taken immediately
  // after setCamera can catch a half-sorted frame.
  const waitSettled = async (side, label) => {
    await page.waitForFunction(
      (side) => {
        const state = window.studio && window.studio.getState ? window.studio.getState() : null;
        const pane = state && state.sides ? state.sides[side] : null;
        const renderer = pane && pane.renderer ? pane.renderer : {};
        // Point passes are synchronous after `ready`; only GS has an asynchronous
        // Spark sort and the idle flag.
        if (pane && pane.representation !== 'gaussian') return !!pane.ready;
        return !!(pane && pane.ready && renderer.idleSettled === true &&
          (renderer.renderLoopRunning === false || renderer.renderLoopRunning === undefined));
      },
      side,
      {timeout: 60000, polling: 50},
    ).catch((error) => {
      throw new Error(`${label} 等待 GS 静止/排序稳定超时：${error.message}`);
    });
    await page.evaluate(() => new Promise((resolve) => {
      requestAnimationFrame(() => requestAnimationFrame(resolve));
    }));
    await sleep(250);
  };

  const catalog = async () => page.evaluate(async () => {
    const response = await fetch('/api/catalog', {cache: 'no-store'});
    if (!response.ok) throw new Error(`/api/catalog HTTP ${response.status}`);
    return response.json();
  });

  try {
    log(`工作树：${ROOT}`);
    log(`输出：${out}`);
    const fixture = makeFixture(temp);
    result.fixture = fixture.dir;
    const realExport = opts.scene !== 'fixture';
    const scenePath = realExport ? path.resolve(opts.scene) : '';
    if (realExport) {
      if (!fs.existsSync(scenePath)) throw new Error(`--scene 不存在：${scenePath}`);
      log(`真实场景：${scenePath}`);
    } else {
      log('仅夹具模式：不提供真实 export，GS/轨迹采集路径会跳过');
    }
    const inputs = realExport ? [scenePath, fixture.configPath] : [fixture.configPath];

    await step('start-service', async () => {
      service = await startService(inputs, temp, Math.min(opts.timeout * 1000, 120000));
      result.service = {
        pid: service.details.pid,
        url: service.ready.url,
        layout: service.details.layout,
        session: service.session,
      };
      assert.equal(service.details.layout, 'single', '--single 没有生效');
      return result.service;
    });

    const executablePath = edgePath(opts.browser);
    log(`浏览器：${executablePath}`);
    await step('launch-headed-browser', async () => {
      // Playwright's normal page bootstrap forces every tab to appear focused.
      // Drive a disposable native window without focus emulation, as in `viewer open`.
      const profile = path.join(temp,'browser-profile');
      browserProcess = spawn(executablePath,[`--user-data-dir=${profile}`, '--remote-debugging-address=127.0.0.1',
        '--remote-debugging-port=0','--use-angle=gl-egl','--disable-software-rasterizer','--no-first-run',
        '--no-default-browser-check','--window-size=1680,1000','about:blank'],
        {env:{...process.env,...PRIME_ENV},stdio:'ignore'});
      const portFile = path.join(profile,'DevToolsActivePort'), until=Date.now()+20000;
      while(!fs.existsSync(portFile)&&Date.now()<until&&browserProcess.exitCode===null) await sleep(75);
      const port = Number(fs.readFileSync(portFile,'utf8').split('\n')[0]);
      assert.ok(Number.isInteger(port) && port>0,'验收浏览器未分配本机调试端口');
      browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`,{noDefaults:true});
      const context = browser.contexts()[0];
      page = context.pages()[0];
      await page.setViewportSize({width:1680,height:1000});
      page.setDefaultTimeout(120000);
      page.on('pageerror', (error) => pageErrors.push(String(error && error.stack ? error.stack : error)));
      page.on('console', (message) => {
        if (message.type() === 'error') consoleErrors.push(message.text());
      });
      page.on('crash', () => pageErrors.push('page crashed'));
      await page.goto(service.details.url, {waitUntil: 'domcontentloaded', timeout: 120000});
      await page.bringToFront();
      await page.waitForFunction(
        () => !!(window.studio && typeof window.studio.getState === 'function'),
        {},
        {timeout: 60000},
      );
      return {executablePath};
    });

    await step('wait-page-ready', async () => {
      await page.waitForFunction(
        () => {
          const frame = document.querySelector('#left-frame');
          return !!(frame && frame.contentWindow && frame.contentWindow.studioPort &&
            typeof frame.contentWindow.studioPort.getState === 'function');
        },
        {},
        {timeout: Math.min(opts.timeout * 1000, 120000), polling: 100},
      ).catch((error) => {
        throw new Error(
          `左视口没有暴露 contentWindow.studioPort（viewer 桥未安装或加载失败）：${error.message}\n` +
          `pageState=${JSON.stringify(result.pageState || null).slice(0, 6000)}`,
        );
      });
      await page.waitForFunction(
        () => {
          const state = window.studio && window.studio.getState ? window.studio.getState() : null;
          return !!(state && state.ready === true);
        },
        {},
        {timeout: opts.timeout * 1000, polling: 100},
      );
      await page.waitForFunction(
        () => document.querySelector('#connection')?.textContent?.includes('同屏协作'),
        {},
        {timeout: 45000, polling: 100},
      );
      result.pageState = await pageState(page);
      const live = result.pageState;
      assert.equal(live.schema, 'viewer-state/v1');
      assert.ok(live.sides && live.sides.left, '页面没有 left side');
      const cli = await ensureSamePage();
      assert.equal(cli.layout, 'single');
      const left = cli.sides.left;
      assertPointSide(left, 'initial left');
      assert.equal(left.asset, 'fixture-source', '默认结果不是夹具来源点云');
      assert.equal(left.renderer.provenanceAvailable, true, '默认点云来源标签不可用');
      return {pageId: live.pageId, layout: cli.layout, asset: left.asset};
    });

    await step('window-studio-api', async () => {
      const live = await page.evaluate(async () => {
        const state = await window.studio.action('state', {});
        const cleaned = await window.studio.action('display', {clean: true});
        const restored = await window.studio.action('display', {clean: false});
        return {state, cleaned, restored};
      });
      assert.equal(live.state.schema, 'viewer-state/v1');
      assert.ok(live.state.pageId);
      assert.equal(live.cleaned.clean, true);
      assert.equal(live.restored.clean, false);
      return {pageId: live.state.pageId};
    });

    await step('human-drag-to-cli', async () => {
      const baseline = await ctl(service, 'events', {since: 0}, {timeout: 60});
      const before = await ensureSamePage();
      assertPointSide(before.sides.left, 'before human drag');
      await humanDrag('left', 25, 0);
      await page.waitForFunction(
        (eye) => {
          const state = window.studio && window.studio.getState ? window.studio.getState() : null;
          const camera = state && state.sides && state.sides.left ? state.sides.left.camera : null;
          return !!(camera && Math.hypot(
            camera.eye[0] - eye[0], camera.eye[1] - eye[1], camera.eye[2] - eye[2],
          ) > 1e-5);
        },
        before.sides.left.camera.eye,
        {timeout: 30000, polling: 100},
      );
      const after = await ensureSamePage();
      assert.ok(cameraDelta(before.sides.left.camera, after.sides.left.camera) > 1e-5,
        '人工拖动后相机没有变化');
      const events = eventList(await ctl(service, 'events', {since: baseline.since}, {timeout: 60}));
      const human = findEvent(events, (event) => event.actor === 'human' &&
        ['camera', 'interaction'].includes(event.action));
      assert.ok(human, `人工拖动后没有 human camera 事件：${JSON.stringify(events).slice(0, 4000)}`);
      result.artifacts.humanDrag = path.join(out, 'human-drag.png');
      await page.screenshot({path: result.artifacts.humanDrag});
      return {event: human, before: before.sides.left.camera.eye, after: after.sides.left.camera.eye};
    });

    await step('cli-gesture-to-page-and-pixels', async () => {
      const baseline = await ctl(service, 'events', {since: 0}, {timeout: 60});
      const before = await ensureSamePage();
      const beforeShot = await snapshot('before-cli-gesture');
      const gesture = await ctl(service, 'gesture', {kind: 'rotate', dx: 25, dy: 0}, {timeout: 110});
      assert.ok(gesture && gesture.sides && gesture.sides.left, 'gesture 没有返回页面状态');
      assert.ok(cameraDelta(before.sides.left.camera, gesture.sides.left.camera) > 1e-5,
        'CLI gesture 没有改变相机');
      const after = await ensureSamePage();
      assert.ok(cameraDelta(before.sides.left.camera, after.sides.left.camera) > 1e-5,
        'CLI gesture 后页面相机没有变化');
      const events = eventList(await ctl(service, 'events', {since: baseline.since}, {timeout: 60}));
      const ai = findEvent(events, (event) => event.actor === 'ai' && event.action === 'gesture');
      assert.ok(ai, `CLI gesture 没有 ai 事件：${JSON.stringify(events).slice(0, 4000)}`);
      const afterShot = await snapshot('after-cli-gesture');
      const beforeBytes = assertPng(beforeShot.file);
      const afterBytes = assertPng(afterShot.file);
      assert.ok(!beforeBytes.equals(afterBytes), 'CLI gesture 前后像素完全相同');
      result.artifacts.cliGesture = afterShot.file;
      return {event: ai, beforeBytes: beforeBytes.length, afterBytes: afterBytes.length};
    });

    const pageCatalog = await catalog();
    const gsAsset = (pageCatalog.assets || []).find((asset) => asset && asset.manifest) || null;
    const fixtureSource = (pageCatalog.assets || []).find((asset) => asset && asset.id === 'fixture-source') || null;
    const fixtureNoSource = (pageCatalog.assets || []).find((asset) => asset && asset.id === 'fixture-nosource') || null;

    await step('actual-header-select', async () => {
      if (!gsAsset) {
        skip('actual-header-select', '没有真实 export，无法用表头选择 GS');
        return null;
      }
      await actualSelect('left', gsAsset.id, 'gaussian');
      const state = await waitSide('left', 'gaussian', gsAsset.id);
      assertGaussianSide(state.sides.left, 'header-selected GS');
      await waitSettled('left', '单 GS 参考视角');
      await snapshot('real-gs-single');
      return {asset: gsAsset.id, representation: 'gaussian'};
    });

    await step('layout-compare', async () => {
      await ctl(service, 'layout', {layout: 'compare'}, {timeout: 60});
      await page.waitForFunction(
        () => {
          const state = window.studio && window.studio.getState ? window.studio.getState() : null;
          return !!(state && state.layout === 'compare' && state.sides && state.sides.right && state.sides.right.ready);
        },
        {},
        {timeout: opts.timeout * 1000, polling: 100},
      );
      const state = await ensureSamePage();
      assert.equal(state.layout, 'compare');
      assert.ok(state.sides.right, '并排后没有 right side');
      return {left: state.sides.left.asset, right: state.sides.right.asset};
    });

    await step('gs-and-points-same-camera', async () => {
      if (!gsAsset) {
        skip('gs-and-points-same-camera', '没有真实 export，无法测试 GS 与真实点云同屏');
        return null;
      }
      let pointAsset = gsAsset.id;
      if (!gsAsset.points) {
        pointAsset = fixtureSource ? fixtureSource.id : null;
        assert.ok(pointAsset, '没有可用的点云资产');
        result.warnings.push('export 没有 cloud.ply；GS+点云同屏改用夹具点云，相机值仍相同');
      }
      await ctl(service, 'select', {side: 'left', asset: pointAsset, representation: 'points'}, {timeout: 60});
      await ctl(service, 'select', {side: 'right', asset: gsAsset.id, representation: 'gaussian'}, {timeout: 60});
      let state = await waitSide('left', 'points', pointAsset);
      state = await waitSide('right', 'gaussian', gsAsset.id);
      assertPointSide(state.sides.left, 'same-camera points');
      assertGaussianSide(state.sides.right, 'same-camera GS');

      // The reference camera must come from the loaded GS scene, not from the
      // fixture/origin. getCaptureViews() returns the real training poses.
      const captureViews = await page.evaluate(() => {
        const frame = document.querySelector('#right-frame');
        const port = frame && frame.contentWindow ? frame.contentWindow.studioPort : null;
        return port && typeof port.getCaptureViews === 'function' ? port.getCaptureViews() : [];
      });
      assert.ok(Array.isArray(captureViews) && captureViews.length > 0,
        'GS 视口没有返回 getCaptureViews()，无法选真实训练机位');
      const referenceIndex = Math.floor(captureViews.length / 2);
      const referencePose = captureViews[referenceIndex];
      assert.ok(cameraValid(referencePose), `getCaptureViews()[${referenceIndex}] 不是有限相机`);
      await ctl(service, 'sync', {camera: true}, {timeout: 60});
      await ctl(service, 'camera', {side: 'right', camera: referencePose}, {timeout: 60});
      await waitSettled('right', 'GS+点云参考视角');
      await waitSettled('left', 'GS+点云参考视角点云侧');
      state = await ensureSamePage();
      assert.ok(cameraDelta(state.sides.left.camera, state.sides.right.camera) < 1e-3,
        '真实训练机位设置后左右相机不一致');
      await snapshot('gs-and-points');
      return {pointAsset, gsAsset: gsAsset.id, referenceIndex, captureViews: captureViews.length};
    });

    await step('dual-gs-different-camera', async () => {
      if (!gsAsset) {
        skip('dual-gs-different-camera', '没有真实 export，无法测试双 GS');
        return null;
      }
      await ctl(service, 'select', {side: 'left', asset: gsAsset.id, representation: 'gaussian'}, {timeout: 60});
      await ctl(service, 'select', {side: 'right', asset: gsAsset.id, representation: 'gaussian'}, {timeout: 60});
      let state = await waitSide('left', 'gaussian', gsAsset.id);
      state = await waitSide('right', 'gaussian', gsAsset.id);
      assertGaussianSide(state.sides.left, 'dual GS left');
      assertGaussianSide(state.sides.right, 'dual GS right');
      await ctl(service, 'sync', {camera: false}, {timeout: 60});
      const before = await ensureSamePage();
      await ctl(service, 'gesture', {side: 'right', kind: 'rotate', dx: 25, dy: 0}, {timeout: 110});
      await sleep(400);
      const after = await ensureSamePage();
      assertGaussianSide(after.sides.left, 'dual GS left after gesture');
      assertGaussianSide(after.sides.right, 'dual GS right after gesture');
      assert.ok(cameraDelta(before.sides.right.camera, after.sides.right.camera) > 1e-5,
        '右侧独立手势没有改变右侧相机');
      const leftDelta=cameraDelta(before.sides.left.camera, after.sides.left.camera);
      if(leftDelta>=1e-6) writeJson(path.join(out,'unexpected-camera-change.json'), {before,after,events:await ctl(service,'events',{since:before.seq})});
      assert.ok(leftDelta < 1e-6, `关闭联动后左侧相机变动 ${leftDelta}；见 unexpected-camera-change.json`);
      await waitSettled('left', '双 GS 左侧');
      await waitSettled('right', '双 GS 右侧');
      await snapshot('dual-gs');
      // Folding away the owner of a running tour must not move the other side.
      await ctl(service,'tour-generate',{side:'right',kind:'capture',duration:4});
      await ctl(service,'tour-play',{side:'right'});
      await ctl(service,'layout',{layout:'single'});
      const single=await ensureSamePage();
      assert.equal(single.tour.playing,false);assert.equal(single.sides.right,undefined);
      assert.ok(cameraDelta(single.sides.left.camera,after.sides.left.camera)<1e-6);
      return {left: after.sides.left.camera.eye, right: after.sides.right.camera.eye};
    });

    await step('points-provenance-and-filters', async () => {
      assert.ok(fixtureSource && fixtureNoSource, '夹具点云资产未登记');
      await ctl(service, 'layout', {layout: 'compare'}, {timeout: 60});
      await ctl(service, 'select', {side: 'left', asset: fixtureSource.id, representation: 'points'}, {timeout: 60});
      await ctl(service, 'select', {side: 'right', asset: fixtureNoSource.id, representation: 'points'}, {timeout: 60});
      let state = await waitSide('left', 'points', fixtureSource.id);
      state = await waitSide('right', 'points', fixtureNoSource.id);
      const leftBefore = pointCount(state.sides.left);
      const rightBefore = pointCount(state.sides.right);
      assert.equal(state.sides.left.renderer.provenanceAvailable, true, '有来源侧 provenanceAvailable 应为 true');
      assert.equal(state.sides.right.renderer.provenanceAvailable, false, '无来源侧 provenanceAvailable 应为 false');
      assert.ok(leftBefore > 0 && rightBefore > 0, '点云没有可见点');

      const sourceProbe = await page.evaluate(async () => {
        const response = await fetch('/cloud/fixture-source/sources.json', {cache: 'no-store'});
        if (!response.ok) return {status: response.status};
        const document = await response.json();
        const frame = Array.isArray(document.frames) ? document.frames[0] : null;
        const image = frame && frame.rgb_url ? await fetch(frame.rgb_url) : null;
        return {status: response.status, frames: document.frames?.length || 0, rgbStatus: image ? image.status : null};
      });
      assert.equal(sourceProbe.status, 200, '来源 JSON 不可读取');
      assert.ok(sourceProbe.frames >= 2, '来源 JSON 少于两帧');
      assert.equal(sourceProbe.rgbStatus, 200, '来源原图不可读取');

      const frameFilter = {from: 99, to: 99, groupSize: 10, groups: null, hiddenWindows: []};
      await ctl(service, 'filters', {side: 'left', filters: frameFilter}, {timeout: 60});
      let filtered = await ensureSamePage();
      assert.equal(pointCount(filtered.sides.left), 0, '有来源侧帧范围 99 没有隐藏全部点');

      await ctl(service, 'filters', {side: 'right', filters: frameFilter}, {timeout: 60});
      filtered = await ensureSamePage();
      assert.equal(pointCount(filtered.sides.right), rightBefore, '无来源侧不应应用帧范围筛选');

      const windowFilter = {from: 0, to: null, groupSize: 10, groups: null, hiddenWindows: [12]};
      await ctl(service, 'filters', {side: 'left', filters: windowFilter}, {timeout: 60});
      filtered = await ensureSamePage();
      assert.equal(pointCount(filtered.sides.left), 4, '隐藏窗口 12 后应有 4 个点');

      await ctl(service, 'filters', {side: 'left', filters: {from: 0, to: null, groupSize: 10, groups: null, hiddenWindows: []}}, {timeout: 60});
      await ctl(service, 'display', {side: 'left', colorMode: 2}, {timeout: 60});
      let colored = await ensureSamePage();
      assert.equal(effectiveColorMode(colored.sides.left), 2, '有来源侧时间组着色未生效');
      await ctl(service, 'display', {side: 'right', colorMode: 2}, {timeout: 60});
      colored = await ensureSamePage();
      assert.equal(effectiveColorMode(colored.sides.right), 0, '无来源侧时间组着色应回退 RGB');
      await ctl(service, 'display', {side: 'left', colorMode: 0}, {timeout: 60});
      await snapshot('points-provenance');
      return {leftBefore, rightBefore, sourceProbe};
    });

    await step('tour-generate-get-seek-play-takeover', async () => {
      if (!gsAsset) {
        skip('tour-generate-get-seek-play-takeover', '没有真实 export，缺少采集相机');
        return null;
      }
      await ctl(service, 'layout', {layout: 'single'}, {timeout: 60});
      await ctl(service, 'select', {side: 'left', asset: gsAsset.id, representation: 'gaussian'}, {timeout: 60});
      let state = await waitSide('left', 'gaussian', gsAsset.id);
      assertGaussianSide(state.sides.left, 'tour GS');

      const capture = await ctl(service, 'tour-generate', {side: 'left', kind: 'capture', duration: 2}, {timeout: 110});
      assert.ok(capture && capture.ok === true, 'tour-generate capture 失败');
      assert.ok(capture.state && capture.state.keyframes >= 2, 'capture 少于两个关键帧');
      const captureDoc = await ctl(service, 'tour-get', {}, {timeout: 60});
      assert.ok(captureDoc && captureDoc.tour, 'tour-get 没有返回路径');
      assert.equal(captureDoc.tour.schema, 'viewer-tour/v1');
      assert.equal(captureDoc.tour.space, 'display-y-up');
      assert.equal(captureDoc.tour.kind, 'capture');

      const offset = await ctl(service, 'tour-generate', {side: 'left', kind: 'offset', duration: 2, offset: 0.2}, {timeout: 110});
      assert.ok(offset && offset.ok === true, 'tour-generate offset 失败');
      assert.ok(offset.state && offset.state.keyframes >= 2, 'offset 少于两个关键帧');

      state = await ensureSamePage();
      const camera = state.sides.left.camera;
      assert.ok(cameraValid(camera), '公式生成前相机无效');
      const formula = {
        eye: [
          `${camera.eye[0]}+0.05*t`,
          `${camera.eye[1]}`,
          `${camera.eye[2]}`,
        ],
        target: [
          `${camera.target[0]}`,
          `${camera.target[1]}`,
          `${camera.target[2]}`,
        ],
      };
      const formulaResult = await ctl(service, 'tour-generate', {
        side: 'left', kind: 'formula', duration: 2, samples: 12, formula,
      }, {timeout: 110});
      assert.ok(formulaResult && formulaResult.ok === true, 'tour-generate formula 失败');
      assert.ok(formulaResult.state && formulaResult.state.formula === true, 'formula 状态没有标记 formula');

      const second = {
        eye: [camera.eye[0] + 0.25, camera.eye[1] + 0.05, camera.eye[2]],
        target: [camera.target[0] + 0.25, camera.target[1] + 0.05, camera.target[2]],
        up: [...camera.up],
        projection: camera.projection,
      };
      const arbitrary = {
        schema: 'viewer-tour/v1',
        space: 'display-y-up',
        kind: 'keyframes',
        duration: 2,
        keyframes: [
          {t: 0, camera},
          {t: 2, camera: second},
        ],
      };
      const setResult = await ctl(service, 'tour-set', {tour: arbitrary}, {timeout: 60});
      assert.ok(setResult && setResult.ok === true, 'tour-set 失败');
      const got = await ctl(service, 'tour-get', {}, {timeout: 60});
      assert.ok(got && got.tour, 'tour-set 后 tour-get 没有路径');
      assert.equal(got.tour.schema, 'viewer-tour/v1');
      assert.equal(got.tour.space, 'display-y-up');
      assert.equal(got.tour.duration, 2);
      assert.equal(got.tour.keyframes.length, 2);

      const seek = await ctl(service, 'tour-seek', {t: 1}, {timeout: 60});
      assert.ok(seek && seek.state && Math.abs(seek.state.time - 1) < 0.05,
        `tour-seek t=1 返回 ${seek && seek.state && seek.state.time}`);
      await waitSettled('left', 'tour seek');
      await snapshot('tour-seek');

      const tourEvents = await ctl(service, 'events', {since: 0}, {timeout: 60});
      const play = await ctl(service, 'tour-play', {from: 0}, {timeout: 60});
      assert.ok(play && play.state && play.state.playing === true, 'tour-play 没有进入播放');
      await sleep(450);
      await humanDrag('left', 24, 0, {wheel: true});
      await sleep(600);
      const taken = await ensureSamePage();
      assert.ok(taken.tour, '人工接管后 tour 状态丢失');
      assert.equal(taken.tour.playing, false, '播放中人工拖动没有停止路径');
      assert.ok(taken.tour.time > 0, '人工接管后路径时间没有前进');
      const events = eventList(await ctl(service, 'events', {since: tourEvents.since}, {timeout: 60}));
      assert.ok(findEvent(events, (event) => event.actor === 'human' && event.action === 'tour-manual'),
        '人工接管没有 tour-manual 事件');
      await ctl(service, 'tour-pause', {}, {timeout: 60});
      await waitSettled('left', 'tour takeover');
      await snapshot('tour-takeover');
      return {capture: capture.state, offset: offset.state, seek: seek.state, takeover: taken.tour};
    });

    await step('picked-source-stays-on-shared-page', async () => {
      await ctl(service,'select',{side:'left',asset:'fixture-source',representation:'points'});
      await ctl(service,'sync',{camera:false});
      await ctl(service,'camera',{side:'left',camera:{eye:[0,0,3],target:[0,0,0],up:[0,1,0],projection:{kind:'perspective',fovY:52}}});
      await ctl(service,'display',{side:'left',pickMode:true});
      const child = page.frameLocator('#left-frame');
      await child.locator('canvas').click();
      const shared = await ensureSamePage();
      assert.ok(shared.sides.left.renderer.lastPicked?.rgb_url, '真实像素拾取未返回登记原图');
      await child.locator('#picked a').click();
      await page.waitForFunction(()=>document.getElementById('photo').open === true,null,{timeout:5000});
      assert.equal(page.context().pages().length,1,'点击原图不能新开看不见的页');
      const withPhoto=await ensureSamePage();
      assert.equal(withPhoto.sourceImage.frame,shared.sides.left.renderer.lastPicked.frame_id);
      await snapshot('registered-photo');
      await page.locator('#photo-close').click();
      assert.equal((await ensureSamePage()).sourceImage,null);
    });

    await step('hidden-page-refuses-gesture', async () => {
      const before=await ensureSamePage();
      const blank=await page.context().newPage();
      try {
        await blank.bringToFront();
        await page.waitForFunction(()=>document.hidden,null,{timeout:5000,polling:100});
        await assert.rejects(ctl(service,'gesture',{side:'left',kind:'pan',dx:60,duration:120},{timeout:8}),/不可见|标签页隐藏/);
      } finally {await blank.close();await page.bringToFront();}
      const after=await ensureSamePage();assert.equal(after.pageId,before.pageId);
      assert.ok(cameraDelta(after.sides.left.camera,before.sides.left.camera)<1e-6,'隐藏时相机不应改变');
    });

    await step('page-errors', async () => {
      assert.deepEqual(pageErrors, [], `页面错误：\n${pageErrors.join('\n')}`);
      assert.deepEqual(consoleErrors, [], `控制台错误：\n${consoleErrors.join('\n')}`);
      return {pageErrors: pageErrors.length, consoleErrors: consoleErrors.length};
    });

    result.passed = true;
  } catch (error) {
    failed = true;
    const message = String(error && error.stack ? error.stack : error);
    result.errors.push(message);
    log(`✗ 失败：${message}`);
    // Keep a precise page screenshot and both states for triage.
    try {
      if (page && !page.isClosed()) {
        result.artifacts.failurePage = path.join(out, 'failure-page.png');
        await page.screenshot({path: result.artifacts.failurePage, fullPage: true, timeout: 30000});
        result.pageState = await pageState(page);
        writeJson(path.join(out, 'failure-state.json'), result.pageState || {error: 'no page state'});
      }
    } catch (diagnosticError) {
      result.warnings.push(`失败页面截图/状态失败：${diagnosticError.message}`);
    }
    try {
      if (service) {
        result.cliState = await ctl(service, 'state', {}, {timeout: 30});
        writeJson(path.join(out, 'failure-cli-state.json'), result.cliState);
      }
    } catch (diagnosticError) {
      result.warnings.push(`失败 CLI 状态失败：${diagnosticError.message}`);
    }
    try {
      if (service) {
        result.artifacts.failureSnapshot = path.join(out, 'failure-snapshot.png');
        const response = await ctl(service, 'snapshot', {}, {out: result.artifacts.failureSnapshot, timeout: 45});
        if (response && response.ok) assertPng(result.artifacts.failureSnapshot);
      }
    } catch (diagnosticError) {
      result.warnings.push(`失败 snapshot 不可用：${diagnosticError.message}`);
    }
  } finally {
    // Browser first: closing the HTTP service while a page is still alive makes
    // the page log ERR_EMPTY_RESPONSE. That is a teardown artifact, not a viewer
    // error; we still collect every page/console error raised during the run.
    try {
      if (browser) {
        await Promise.race([
          browser.close(),
          sleep(15000).then(() => { throw new Error('browser.close 超时'); }),
        ]).catch((error) => {
          result.warnings.push(`关闭浏览器失败：${error.message}`);
          try {
            browser.process()?.kill('SIGKILL');
          } catch {
            // best effort only
          }
        });
      }
    } catch (error) {
      result.warnings.push(`浏览器清理异常：${error.message}`);
    }
    if(browserProcess && browserProcess.exitCode===null && browserProcess.signalCode===null){
      browserProcess.kill('SIGTERM');await waitChild(browserProcess,5000);
      if(browserProcess.exitCode===null && browserProcess.signalCode===null){browserProcess.kill('SIGKILL');await waitChild(browserProcess,2000);}
    }
    try {
      await stopService(service);
    } catch (error) {
      result.warnings.push(`停止服务失败：${error.message}`);
    }
    result.finished = new Date().toISOString();
    result.pageErrors = pageErrors;
    result.consoleErrors = consoleErrors;
    result.passed = result.passed && !failed && result.errors.length === 0 &&
      pageErrors.length === 0 && consoleErrors.length === 0;
    try {
      if (service) {
        fs.writeFileSync(path.join(out, 'service.stdout.log'), service.logs.stdout());
        fs.writeFileSync(path.join(out, 'service.stderr.log'), service.logs.stderr());
      }
    } catch (error) {
      result.warnings.push(`保存服务日志失败：${error.message}`);
    }
    writeJson(path.join(out, 'result.json'), result);
    log(`结果：${path.join(out, 'result.json')}`);
    log(`通过：${result.passed}；步骤 ${result.steps.filter((item) => item.ok).length}/${result.steps.length}；跳过 ${result.skipped.length}`);
    if (!result.passed) {
      process.exitCode = 1;
      log(`失败详情：${result.errors[0] || '见 result.json'}`);
    }
    if (!opts.keep && result.passed) {
      try {
        fs.rmSync(temp, {recursive: true, force: true});
      } catch {
        // temp cleanup is not part of the verdict
      }
    } else {
      log(`临时目录保留：${temp}`);
    }
  }
}

module.exports = {startService, ctl, cameraDelta, assertPng, edgePath, PRIME_ENV, chromium};
if (require.main === module) main().catch((error) => {
  console.error(error && error.stack ? error.stack : error);
  process.exitCode = 1;
});
