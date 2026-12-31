import test from 'node:test';
import assert from 'node:assert/strict';
import { generateTour, validateTour, sampleTour, captureDistance, tourOverview, pickWaypoint } from '../web/tour-core.mjs';

const K = [[600, 0, 320], [0, 600, 240], [0, 0, 1]];
const calibrated = { kind: 'calibrated', K, resolution: [640, 480] };
const camera = { eye: [0, 1.6, 4], target: [0, 1.2, 0], up: [0, 1, 0], projection: calibrated };
const views = Array.from({ length: 5 }, (_, i) => ({
  eye: [0, 1.5, 4 - i],
  target: [0, 1.5, 3 - i],
  up: [0, 1, 0],
  projection: calibrated,
}));

const near = (a, b, tolerance = 1e-9, label = '') => {
  assert.ok(Math.abs(a - b) <= tolerance, `${label} ${a} 与 ${b} 相差超过 ${tolerance}`);
};
const vecNear = (a, b, tolerance = 1e-9) => {
  assert.equal(a.length, 3);
  for (let i = 0; i < 3; i++) near(a[i], b[i], tolerance, `[${i}]`);
};
const vecLength = (v) => Math.hypot(v[0], v[1], v[2]);
const subtract = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const forwardOf = (pose) => {
  const d = subtract(pose.target, pose.eye);
  return d.map((v) => v / vecLength(d));
};

test('俯视按 X、Z 等比容纳采集路线、编辑路径和镜头，点选使用相同坐标', () => {
  const base = 1e6;
  const eyes = [[base, 99, 10], [base + 10, 0, 0]];
  const current = { eye: [base + 20, 1, 0], target: [base + 20, 1, -1] };
  const map = tourOverview(eyes, [{camera:{eye:[base + 5, -100, 10]}}], current, 220, 120, 10);
  assert.deepEqual(map.captures, [[10, 110], [110, 10]]);
  assert.deepEqual(map.path, [[60, 110]]);
  assert.deepEqual(map.position, [210, 10]);
  assert.equal(map.heading, -Math.PI / 2);
  assert.equal(pickWaypoint(map.captures, 109, 13, 8), 1);
  assert.equal(pickWaypoint(map.captures, 70, 13, 8), -1);
  assert.equal(pickWaypoint([[1, 0], [2, 0]], 1.9, 0, 8), 1);
});

test('没有路线、竖直俯视、重复机位时不虚构航向或机位', () => {
  const empty = tourOverview([], [], null, 320, 164, 16);
  assert.deepEqual(empty, {captures: [], path: [], position: null, heading: null});
  const c = {eye:[4, 5, 6], target:[4, 0, 6]};
  const map = tourOverview([c.eye, c.eye], [], c, 320, 164, 16);
  assert.deepEqual(map.captures, [[160, 82], [160, 82]]);
  assert.deepEqual(map.position, [160, 82]);
  assert.equal(map.heading, null);
});

// ---------------------------------------------------------------------------
// capture：真实输入路径、弧长时序、纯旋转与单帧退化

test('capture uses the real path, equal arc-length timing and keeps the projection', () => {
  const tour = generateTour('capture', { camera, captureViews: views });
  assert.equal(tour.schema, 'viewer-tour/v1');
  assert.equal(tour.space, 'display-y-up');
  assert.equal(tour.kind, 'capture');
  assert.equal(tour.keyframes.length, 5);
  assert.equal(tour.duration, 4);
  tour.keyframes.forEach((keyframe, i) => near(keyframe.t, i, 1e-9));
  tour.keyframes.forEach((keyframe, i) => {
    assert.deepEqual(keyframe.camera.eye, views[i].eye);
    assert.deepEqual(keyframe.camera.target, views[i].target);
    assert.deepEqual(keyframe.camera.projection, { kind: 'calibrated', K, resolution: [640, 480] });
  });
  const middle = sampleTour(tour, 2.5);
  vecNear(middle.eye, [0, 1.5, 1.5]);
  vecNear(middle.target, [0, 1.5, 0.5]);
  vecNear(forwardOf(middle), [0, 0, -1]);
});

test('capture handles pure rotation and a single frame without inventing motion', () => {
  const rotation = [
    { eye: [2, 1.5, 0], target: [0, 0, 0], projection: calibrated },
    { eye: [2, 1.5, 0], target: [2, 1.5, -1], projection: calibrated },
  ];
  const tour = generateTour('capture', { camera, captureViews: rotation });
  assert.equal(tour.keyframes.length, 2);
  assert.equal(tour.duration, 6);
  tour.keyframes.forEach((keyframe) => assert.deepEqual(keyframe.camera.eye, [2, 1.5, 0]));
  const middle = sampleTour(tour, 3);
  assert.deepEqual(middle.eye, [2, 1.5, 0]);
  near(vecLength(forwardOf(middle)), 1);
  near(vecLength(middle.up), 1);

  const single = generateTour('capture', { camera, captureViews: [views[0]] });
  assert.equal(single.keyframes.length, 1);
  assert.equal(single.duration, 6);
  assert.deepEqual(single.keyframes[0].camera.eye, views[0].eye);
  assert.deepEqual(sampleTour(single, 3), single.keyframes[0].camera);
  assert.deepEqual(sampleTour(single, 999), single.keyframes[0].camera);
});

test('capture refuses to pass an automatic path off as capture', () => {
  assert.throws(() => generateTour('capture', { camera }), /captureViews/);
  assert.throws(() => generateTour('capture', { camera, captureViews: [] }), /captureViews/);
  assert.throws(() => generateTour('capture', { camera, captureViews: [{ target: [0, 0, 0] }] }), /eye/);
  assert.throws(() => generateTour('capture', { captureViews: [[0, 0, 0], [0, 0, 0]] }), /朝向/);
  assert.throws(() => generateTour('offset', { camera }), /captureViews/);
});

test('capture derives a heading from a position-only path and keeps per-view projection', () => {
  const tour = generateTour('capture', {
    camera,
    captureViews: [
      { eye: [0, 1.5, 3], projection: { kind: 'perspective', fovY: 50 } },
      { eye: [0, 1.5, 2], projection: { kind: 'perspective', fovY: 55 } },
    ],
  });
  assert.deepEqual(tour.keyframes[0].camera.projection, { kind: 'perspective', fovY: 50 });
  assert.deepEqual(tour.keyframes[1].camera.projection, { kind: 'perspective', fovY: 55 });
  vecNear(forwardOf(tour.keyframes[0].camera), [0, 0, -1]);
});

// ---------------------------------------------------------------------------
// offset：沿采集路径侧向偏离，不吸附到采集中心

test('offset moves sideways off the rail without snapping to capture centres', () => {
  const tour = generateTour('offset', { camera, captureViews: views, offset: 1 });
  tour.keyframes.forEach((keyframe, i) => {
    assert.deepEqual(keyframe.camera.eye, [1, 1.5, 4 - i]);
    assert.deepEqual(keyframe.camera.target, [1, 1.5, 3 - i]);
    near(captureDistance(keyframe.camera.eye, views), 1);
    assert.notDeepEqual(keyframe.camera.eye, views[i].eye);
  });
  const left = generateTour('offset', { camera, captureViews: views, offset: -1 });
  assert.deepEqual(left.keyframes[0].camera.eye, [-1, 1.5, 4]);

  const automatic = generateTour('offset', { camera, captureViews: views });
  const shifted = automatic.keyframes[0].camera.eye[0];
  assert.ok(shifted > 0.1 && shifted < 1, `默认侧移 ${shifted}`);
  assert.throws(() => generateTour('offset', { camera, captureViews: views, offset: 0 }), /offset/);
});

// ---------------------------------------------------------------------------
// orbit：绕当前 target，从当前 eye 起

test('orbit starts at the current eye and circles the current target', () => {
  const tour = generateTour('orbit', { camera });
  assert.equal(tour.duration, 12);
  assert.equal(tour.keyframes.length, 121);
  const first = tour.keyframes[0].camera;
  assert.deepEqual(first.eye, camera.eye);
  vecNear(first.target, camera.target);
  const last = tour.keyframes[tour.keyframes.length - 1].camera;
  vecNear(last.eye, camera.eye, 1e-9);
  for (let i = 0; i <= 60; i++) {
    const pose = sampleTour(tour, (12 * i) / 60);
    const horizontal = [pose.eye[0] - camera.target[0], 0, pose.eye[2] - camera.target[2]];
    near(vecLength(horizontal), 4, 1e-9);
    near(pose.eye[1], 1.6, 1e-9);
    assert.ok(pose.up[1] > 0.99, `环绕时世界 up 不应翻转: ${pose.up}`);
    near(vecLength(pose.up), 1);
  }
});

test('orbit accepts an explicit horizontal radius and a top-down start', () => {
  const narrowed = generateTour('orbit', { camera, radius: 2 });
  vecNear(narrowed.keyframes[0].camera.eye, [0, 1.6, 2]);
  const overhead = { eye: [0, 5, 0], target: [0, 1, 0], up: [0, 1, 0], projection: calibrated };
  assert.throws(() => generateTour('orbit', { camera: overhead }), /水平半径|俯仰/);
  const top = generateTour('orbit', { camera: overhead, radius: 2 });
  vecNear(top.keyframes[0].camera.eye, [2, 5, 0]);
  assert.throws(() => generateTour('orbit', { camera, radius: 0 }), /radius/);
  assert.throws(() => generateTour('orbit', { camera: { ...camera, eye: [...camera.target] } }), /重合/);
  assert.throws(() => generateTour('orbit', {}), /camera/);
});

// ---------------------------------------------------------------------------
// explore：确定性 seed，离开采集路径

test('explore is seeded, deterministic and leaves the capture rail', () => {
  const a = generateTour('explore', { camera, captureViews: views, seed: 7 });
  const b = generateTour('explore', { camera, captureViews: views, seed: 7 });
  const c = generateTour('explore', { camera, captureViews: views, seed: 8 });
  assert.deepEqual(a, b);
  assert.notDeepEqual(a.keyframes, c.keyframes);
  assert.equal(a.seed, 7);
  assert.ok(a.keyframes.length >= 8);
  for (const keyframe of a.keyframes) {
    assert.ok(captureDistance(keyframe.camera.eye, views) > 0.15, `新视角应离开路径: ${keyframe.camera.eye}`);
    near(vecLength(keyframe.camera.up), 1);
  }
  const bounds = { min: [-10, -10, -10], max: [10, 10, 10] };
  const bounded = generateTour('explore', { camera, captureViews: views, bounds, seed: 3 });
  for (const keyframe of bounded.keyframes) {
    keyframe.camera.eye.forEach((value) => assert.ok(value >= -10 && value <= 10));
  }
  const noViews = generateTour('explore', { camera, seed: 1 });
  assert.ok(noViews.keyframes.length >= 8);
  assert.throws(() => generateTour('explore', { camera, seed: -1 }), /seed/);
  assert.throws(() => generateTour('explore', { camera, radius: 0 }), /radius/);
});

// ---------------------------------------------------------------------------
// formula：小型严格数值表达式，绝不 eval

const circle = {
  eye: ['3*cos(2*pi*t)', '1.6', '3*sin(2*pi*t)'],
  target: ['0', '1.2', '0'],
  parameters: {},
};

test('formula samples the circle, keeps its source and exact endpoints', () => {
  const tour = generateTour('formula', { camera, duration: 10, formula: circle });
  assert.equal(tour.kind, 'formula');
  assert.equal(tour.duration, 10);
  assert.equal(tour.keyframes.length, 121);
  assert.equal(tour.keyframes[0].t, 0);
  assert.equal(tour.keyframes[120].t, 10);
  assert.deepEqual(tour.formula, {
    eye: circle.eye,
    target: circle.target,
    parameters: {},
    samples: 121,
  });
  vecNear(sampleTour(tour, 0).eye, [3, 1.6, 0]);
  vecNear(sampleTour(tour, 5).eye, [-3, 1.6, 0], 1e-9);
  vecNear(sampleTour(tour, 10).eye, [3, 1.6, 0], 1e-9);
  assert.deepEqual(sampleTour(tour, 0), tour.keyframes[0].camera);
  assert.deepEqual(sampleTour(tour, 5), tour.keyframes[60].camera);
  assert.deepEqual(sampleTour(tour, 10), tour.keyframes[120].camera);
  assert.deepEqual(tour.keyframes[0].camera.projection, {
    kind: 'calibrated',
    K,
    resolution: [640, 480],
  });
});

test('formula evaluates precedence, functions, parameters and exponents', () => {
  const tour = generateTour('formula', {
    camera,
    duration: 4,
    samples: 2,
    formula: {
      eye: ['2+3*4', '-2^2', '1e-2'],
      target: ['atan2(1,1)', 'min(1,2)', 'max(-1,-2)'],
      parameters: {},
    },
  });
  vecNear(sampleTour(tour, 0).eye, [14, -4, 0.01]);
  vecNear(sampleTour(tour, 0).target, [Math.PI / 4, 1, -1]);
  near(Math.pow(2, Math.pow(3, 2)), 512);

  const scaled = generateTour('formula', {
    camera,
    duration: 4,
    samples: 2,
    formula: { eye: ['a*t', '.5', '0'], target: ['0', '0', '-1'], parameters: { a: 2 } },
  });
  vecNear(sampleTour(scaled, 0).eye, [0, 0.5, 0]);
  vecNear(sampleTour(scaled, 4).eye, [2, 0.5, 0]);
  assert.deepEqual(scaled.formula.parameters, { a: 2 });

  const defaultTarget = generateTour('formula', {
    camera,
    samples: 2,
    formula: { eye: ['0', '1.6', '0'] },
  });
  assert.deepEqual(sampleTour(defaultTarget, 0).target, camera.target);
});

test('formula is deterministic and survives validate and JSON export', () => {
  const tour = generateTour('formula', { camera, formula: circle });
  const again = generateTour('formula', { camera, formula: circle });
  assert.deepEqual(tour, again);
  const normalized = validateTour(tour);
  assert.deepEqual(normalized.formula, tour.formula);
  const exported = JSON.parse(JSON.stringify(tour));
  for (const t of [0, 1.7, 5, 9.9]) {
    assert.deepEqual(sampleTour(exported, t), sampleTour(tour, t));
  }
});

test('formula rejects JS syntax, unknown names and bad arity instead of evaluating', () => {
  const invalid = [
    'Math.sin(t)',
    'eval("1")',
    't=>t',
    't.x',
    'window["a"]',
    '"1"',
    'sin',
    'sin()',
    'sin(1,2)',
    'foo',
    '1+',
    '(1',
    '1 2',
    '1;2',
    '',
  ];
  for (const source of invalid) {
    assert.throws(
      () => generateTour('formula', { camera, formula: { eye: [source, '0', '0'], target: ['1', '2', '3'] } }),
      Error,
      `应拒绝 ${source}`,
    );
  }
  assert.throws(
    () => generateTour('formula', { camera, formula: { eye: ['1'.repeat(2001), '0', '0'], target: ['1', '2', '3'] } }),
    /2000/,
  );
  assert.throws(
    () => generateTour('formula', { camera, duration: 0, formula: circle }),
    /duration/,
  );
  assert.throws(() => generateTour('formula', { camera }), /formula/);
  assert.throws(
    () => generateTour('formula', { camera, formula: { eye: 'cos(t)', target: ['1', '2', '3'] } }),
    /formula.eye/,
  );
});

test('formula bounds samples and reports non-finite values with time and component', () => {
  for (const samples of [1, 4002, 2.5, '10']) {
    assert.throws(
      () => generateTour('formula', { camera, samples, formula: circle }),
      /samples/,
      `samples=${samples}`,
    );
  }
  const error = (() => {
    try {
      generateTour('formula', {
        camera,
        samples: 11,
        formula: { eye: ['1/(t-0.5)', '0', '0'], target: ['1', '2', '3'] },
      });
    } catch (e) {
      return e;
    }
    return null;
  })();
  assert.ok(error instanceof Error);
  assert.match(error.message, /formula\.eye\[0\]/);
  assert.match(error.message, /t=0\.5000/);
  assert.match(error.message, /不是有限数/);
  assert.throws(
    () => generateTour('formula', { camera, formula: { eye: ['0', '0', '0'], target: ['0', '0', '0'] } }),
    /重合/,
  );
});

test('formula parameters are named, finite and not reserved', () => {
  const bad = [
    { t: 1 },
    { pi: 1 },
    { sin: 1 },
    { a: NaN },
    { a: Infinity },
    { '1a': 1 },
  ];
  for (const parameters of bad) {
    assert.throws(
      () => generateTour('formula', { camera, formula: { ...circle, parameters } }),
      Error,
      JSON.stringify(parameters),
    );
  }
  assert.throws(
    () => generateTour('formula', { camera, formula: { eye: ['a', '0', '0'], target: ['1', '2', '3'], parameters: [] } }),
    /parameters/,
  );
});

// ---------------------------------------------------------------------------
// validateTour：规范化、报错明示、不改输入

test('validateTour normalizes a hand-written tour and leaves the input untouched', () => {
  const document = {
    keyframes: [
      { t: 0, camera: { eye: [0, 2, 4], target: [0, 0, 0], up: [0, 2, 0], projection: calibrated } },
      { t: 2, camera: { eye: [2, 2, 4], target: [0, 1, 0], projection: calibrated } },
    ],
    title: '自定义检查路径',
    extra: { note: '保留' },
  };
  const snapshot = JSON.stringify(document);
  const normalized = validateTour(document);
  assert.equal(JSON.stringify(document), snapshot);
  assert.equal(normalized.schema, 'viewer-tour/v1');
  assert.equal(normalized.space, 'display-y-up');
  assert.equal(normalized.kind, 'custom');
  assert.equal(normalized.duration, 2);
  assert.equal(normalized.title, '自定义检查路径');
  assert.deepEqual(normalized.extra, { note: '保留' });
  assert.deepEqual(normalized.keyframes[1].camera.up, [0, 1, 0]);
  // up 只归一化：俯视时允许与视线不垂直，消费方按 up 的投影确定滚转。
  const first = normalized.keyframes[0].camera;
  assert.deepEqual(first.up, [0, 1, 0]);
  near(vecLength(first.up), 1);
  near(dot(first.up, forwardOf(first)), -0.4472, 1e-3);
  assert.deepEqual(validateTour(normalized), normalized);
});

test('validateTour rejects empty, duplicate, non-finite, bad projection and bad duration', () => {
  const base = () => ({
    keyframes: [
      { t: 0, camera: { eye: [0, 1, 4], target: [0, 1, 0], up: [0, 1, 0], projection: calibrated } },
      { t: 1, camera: { eye: [1, 1, 4], target: [0, 1, 0], up: [0, 1, 0], projection: calibrated } },
    ],
  });
  const rejects = [
    (d) => { d.keyframes = []; },
    (d) => { d.keyframes[1].t = 0; },
    (d) => { d.keyframes[1].t = -1; },
    (d) => { d.keyframes[0].t = 1; },
    (d) => { d.keyframes[0].camera.eye[0] = NaN; },
    (d) => { d.keyframes[0].camera.eye[1] = Infinity; },
    (d) => { d.keyframes[0].camera.eye[1] = 1e39; },
    (d) => { d.keyframes[0].camera.target = d.keyframes[0].camera.eye.slice(); },
    (d) => { d.keyframes[0].camera.up = [0, 0, 0]; },
    (d) => { delete d.keyframes[0].camera.projection; },
    (d) => { d.keyframes[0].camera.projection = { kind: 'unknown' }; },
    (d) => { d.keyframes[0].camera.projection = { kind: 'perspective', fovY: 181 }; },
    (d) => { d.keyframes[0].camera.projection = { kind: 'perspective', fovY: 0 }; },
    (d) => { d.keyframes[0].camera.projection = { kind: 'calibrated', K: [[1, 0], [0, 1], [0, 0]], resolution: [640, 480] }; },
    (d) => { d.keyframes[0].camera.projection = { kind: 'calibrated', K, resolution: [0, 480] }; },
    (d) => { d.keyframes[0].camera.projection = { kind: 'calibrated', K: [[0, 0, 0], [0, 0, 0], [0, 0, 1]], resolution: [640, 480] }; },
    (d) => { d.duration = 0.5; },
    (d) => { d.duration = -1; },
    (d) => { d.schema = 'other/v1'; },
    (d) => { d.space = 'z-up'; },
    (d) => { d.keyframes = { 0: d.keyframes[0] }; },
    (d) => { d.keyframes[0].camera = null; },
    (d) => { d.keyframes[0].t = '0'; },
  ];
  for (const mutate of rejects) {
    const document = base();
    mutate(document);
    assert.throws(() => validateTour(document), Error);
  }
  assert.throws(() => validateTour(null), /对象/);
  assert.throws(() => validateTour({ keyframes: [] }), /至少需要/);
});

test('validateTour accepts the [min,max] bounds spelling and rejects inverted bounds', () => {
  const tour = generateTour('explore', { camera, captureViews: views, bounds: [[-8, -8, -8], [8, 8, 8]] });
  for (const keyframe of tour.keyframes) {
    keyframe.camera.eye.forEach((value) => assert.ok(value >= -8 && value <= 8));
  }
  assert.throws(
    () => generateTour('explore', { camera, bounds: { min: [0, 0, 0], max: [-1, 0, 0] } }),
    /bounds/,
  );
});

// ---------------------------------------------------------------------------
// sampleTour：线性位置、四元数朝向、端点精确、确定性 seek

const twoKeyTour = (duration = 2) => ({
  schema: 'viewer-tour/v1',
  space: 'display-y-up',
  kind: 'custom',
  duration,
  keyframes: [
    { t: 0, camera: { eye: [0, 0, 0], target: [0, 0, -1], up: [0, 1, 0], projection: calibrated } },
    { t: duration, camera: { eye: [2, 4, 6], target: [2, 4, 5], up: [0, 1, 0], projection: calibrated } },
  ],
});

test('sampleTour interpolates position linearly and is exact at endpoints', () => {
  const tour = twoKeyTour();
  const middle = sampleTour(tour, 1);
  vecNear(middle.eye, [1, 2, 3]);
  vecNear(middle.target, [1, 2, 2]);
  assert.deepEqual(sampleTour(tour, 0), tour.keyframes[0].camera);
  assert.deepEqual(sampleTour(tour, 2), tour.keyframes[1].camera);
  assert.deepEqual(sampleTour(tour, -5), tour.keyframes[0].camera);
  assert.deepEqual(sampleTour(tour, 99), tour.keyframes[1].camera);
  assert.throws(() => sampleTour(tour, NaN), /有限数/);
  assert.throws(() => sampleTour(tour, Infinity), /有限数/);
});

test('sampleTour is a deterministic seek independent of call order', () => {
  const tour = generateTour('orbit', { camera });
  const first = sampleTour(tour, 4.25);
  sampleTour(tour, 0);
  sampleTour(tour, 11.9);
  sampleTour(tour, 7);
  assert.deepEqual(sampleTour(tour, 4.25), first);
  const dense = [0, 0.3, 1.1, 2.7, 3.9].map((t) => sampleTour(tour, t));
  const reversed = [3.9, 2.7, 1.1, 0.3, 0].map((t) => sampleTour(tour, t)).reverse();
  assert.deepEqual(dense, reversed);
});

test('sampleTour slerps orientation through a 180 degree turn without rolling the world up', () => {
  const tour = {
    keyframes: [
      { t: 0, camera: { eye: [0, 1, 0], target: [0, 1, -1], up: [0, 1, 0], projection: calibrated } },
      { t: 2, camera: { eye: [0, 1, 0], target: [0, 1, 1], up: [0, 1, 0], projection: calibrated } },
    ],
  };
  let previousUp = null;
  for (let i = 0; i <= 40; i++) {
    const pose = sampleTour(tour, (2 * i) / 40);
    near(vecLength(forwardOf(pose)), 1);
    near(vecLength(pose.up), 1);
    assert.ok(dot(pose.up, [0, 1, 0]) > 0.999, `up 应保持世界 up: ${pose.up}`);
    if (previousUp) assert.ok(dot(pose.up, previousUp) > 0.9);
    previousUp = pose.up;
  }
  const middle = sampleTour(tour, 1);
  near(Math.abs(forwardOf(middle)[0]), 1, 1e-9);
});

test('sampleTour interpolates roll and keeps rolled keyframes usable', () => {
  const tour = {
    keyframes: [
      { t: 0, camera: { eye: [0, 1, 0], target: [0, 1, -1], up: [0, 1, 0], projection: calibrated } },
      { t: 2, camera: { eye: [0, 1, 0], target: [0, 1, -1], up: [1, 0, 0], projection: calibrated } },
    ],
  };
  const middle = sampleTour(tour, 1);
  near(middle.up[0], Math.SQRT1_2, 1e-9);
  near(middle.up[1], Math.SQRT1_2, 1e-9);
  near(middle.up[2], 0, 1e-9);
  near(vecLength(middle.up), 1);
  vecNear(forwardOf(middle), [0, 0, -1]);
});

test('sampleTour survives a straight-down pose (gimbal pole) without NaN', () => {
  const down = { eye: [0, 5, 0], target: [0, 0, 0], up: [0, 1, 0], projection: calibrated };
  const tour = validateTour({
    keyframes: [
      { t: 0, camera: down },
      { t: 2, camera: { eye: [0, 5, 2], target: [0, 0, 0], up: [0, 1, 0], projection: calibrated } },
    ],
  });
  assert.deepEqual(tour.keyframes[0].camera.up, [0, 1, 0]);
  for (let i = 0; i <= 50; i++) {
    const pose = sampleTour(tour, (2 * i) / 50);
    assert.ok(pose.eye.every(Number.isFinite) && pose.target.every(Number.isFinite));
    assert.ok(pose.up.every(Number.isFinite));
    near(vecLength(pose.up), 1, 1e-9);
    assert.deepEqual(sampleTour(tour, 0), tour.keyframes[0].camera);
  }
});

test('sampleTour is smooth on a dense orbit (bounded step, no up flip)', () => {
  const tour = generateTour('orbit', { camera });
  let previous = sampleTour(tour, 0);
  let minStep = Infinity;
  let maxStep = 0;
  let maxAngle = 0;
  for (let i = 1; i <= 200; i++) {
    const pose = sampleTour(tour, (12 * i) / 200);
    const step = vecLength(subtract(pose.eye, previous.eye));
    minStep = Math.min(minStep, step);
    maxStep = Math.max(maxStep, step);
    const angle = Math.acos(clampNumber(dot(forwardOf(pose), forwardOf(previous)), -1, 1));
    maxAngle = Math.max(maxAngle, angle);
    assert.ok(dot(pose.up, previous.up) > 0.99);
    previous = pose;
  }
  assert.ok(maxStep / minStep < 1.001, `步长比 ${maxStep / minStep}`);
  assert.ok(maxAngle < 0.05, `相邻朝向变化 ${maxAngle} rad`);
});

function clampNumber(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
}

test('sampleTour keeps a single-keyframe tour static', () => {
  const tour = { duration: 0, keyframes: [{ t: 0, camera: { eye: [1, 2, 3], target: [0, 0, 0], up: [0, 1, 0], projection: calibrated } }] };
  const normalized = validateTour(tour);
  assert.equal(normalized.duration, 0);
  assert.deepEqual(sampleTour(normalized, 0), normalized.keyframes[0].camera);
  assert.deepEqual(sampleTour(normalized, 100), normalized.keyframes[0].camera);
});

// ---------------------------------------------------------------------------
// 密集采集：只在第一次采样做一次 O(N) 校验

test('dense capture validates once and then seeks in O(log N)', () => {
  const projection = { kind: 'perspective', fovY: 60 };
  const keyframes = Array.from({ length: 2000 }, (_, i) => ({
    t: i * 0.01,
    camera: {
      eye: [i * 0.01, 1.5, 0],
      target: [i * 0.01, 1.5, -1],
      up: [0, 1, 0],
      projection,
    },
  }));
  let numericReads = 0;
  const proxied = new Proxy(keyframes, {
    get(target, property, receiver) {
      if (typeof property === 'string' && /^\d+$/.test(property)) numericReads++;
      return Reflect.get(target, property, receiver);
    },
  });
  const lastTime = keyframes[keyframes.length - 1].t;
  const document = { schema: 'viewer-tour/v1', space: 'display-y-up', kind: 'capture', keyframes: proxied, duration: lastTime };
  const before = JSON.stringify(document);
  const pose = sampleTour(document, keyframes[1000].t);
  assert.deepEqual(pose.eye, keyframes[1000].camera.eye);
  const afterFirst = numericReads;
  for (let i = 0; i < 200; i++) sampleTour(document, i * 0.09);
  const perSample = (numericReads - afterFirst) / 200;
  assert.ok(perSample < 10, `每次采样读取关键帧 ${perSample} 次，说明缓存没生效`);
  assert.equal(JSON.stringify(document), before);
});

// ---------------------------------------------------------------------------
// captureDistance：只是距离，不是已观测性

test('captureDistance returns the nearest camera-centre distance, not observability', () => {
  assert.equal(captureDistance([0, 1.5, 2], views), 0);
  near(captureDistance([0.5, 1.5, 0.5], views), Math.SQRT1_2, 1e-9);
  assert.equal(captureDistance([0, 0, 0], []), Infinity);
  assert.equal(captureDistance([0, 0, 0], undefined), Infinity);
  assert.equal(captureDistance([0, 0, 0], [{ eye: [3, 4, 0] }, [0, 0, 10]]), 5);
  assert.throws(() => captureDistance([0, 0, 0], [{}]), /必须是|eye/);
  assert.throws(() => captureDistance([0, NaN, 0], views), /有限数/);
});

// ---------------------------------------------------------------------------
// 级联：生成 -> 校验 -> 采样 -> 再当关键帧

test('generated tours cascade through validate, sampling and custom documents', () => {
  const capture = generateTour('capture', { camera, captureViews: views });
  assert.deepEqual(validateTour(capture), capture);

  const orbit = generateTour('orbit', { camera });
  const times = [];
  for (let t = 0; t <= 12; t += 0.5) times.push(t);
  const custom = {
    schema: 'viewer-tour/v1',
    space: 'display-y-up',
    kind: 'custom',
    duration: 12,
    keyframes: times.map((t) => ({ t, camera: sampleTour(orbit, t) })),
  };
  const normalized = validateTour(custom);
  times.forEach((t, i) => assert.deepEqual(sampleTour(normalized, t), normalized.keyframes[i].camera));
  const halfway = sampleTour(normalized, 4.25);
  const horizontal = Math.hypot(halfway.eye[0] - camera.target[0], halfway.eye[2] - camera.target[2]);
  assert.ok(horizontal > 3.9 && horizontal <= 4.001, `自定义路径半径 ${horizontal}`);

  const formula = generateTour('formula', { camera, formula: circle });
  const roundTrip = validateTour(JSON.parse(JSON.stringify(formula)));
  assert.deepEqual(roundTrip, formula);
});
