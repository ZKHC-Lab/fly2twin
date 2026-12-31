// Exercise the real viewer input handlers and Three cameras without a browser,
// scene files or a GPU. Only the DOM, asset downloads and rasterizer are stubs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import * as THREE from '../vendor/three/build/three.module.js';

const moduleURL = code => 'data:text/javascript;base64,' + Buffer.from(code).toString('base64');
const three = new URL('../vendor/three/build/three.module.js', import.meta.url).href;
const source = name => readFileSync(new URL('../src/' + name, import.meta.url), 'utf8')
  .replace(/from ["']three["']/, `from "${three}"`);
const { pickCapture } = await import(moduleURL(source('capture-markers.js')));
const { calibrationMatrix } = await import(moduleURL(source('studio-port.js')));

test('pick in calibrated CSS coordinates, reject clipped points and disambiguate by depth', () => {
  const camera = new THREE.PerspectiveCamera(58, 2, .1, 100);
  const K = [[500, 0, 199.5], [0, 510, 159.5], [0, 0, 1]];
  camera.projectionMatrix.copy(calibrationMatrix(K, [800, 400], .1, 100));
  const box = { left: 10, top: 75, width: 400, height: 200 };
  const views = [5, .01, -500, -10, -2].map(z => ({p: new THREE.Vector3(0, 0, z)}));
  assert.equal(pickCapture(views, camera, box, 110, 155), 4);
  assert.equal(pickCapture(views, camera, box, 119, 155), 4);
  assert.equal(pickCapture(views, camera, box, 120, 155), -1);
  assert.equal(pickCapture(views.slice(0, 3), camera, box, 110, 155), -1);
  assert.equal(pickCapture(views, camera, box, 110, 74), -1);
});

class Element extends EventTarget {
  style = {}; classList = { add() {}, remove() {}, toggle() {} };
  dataset = {};
  append() {}
  setPointerCapture() {}
  getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; }
}
const canvas = new Element();
let overlay, renderedCamera;
class Renderer {
  domElement = canvas;
  getContext() { return { getExtension: () => null, getParameter: () => 'test', finish() {} }; }
  getPixelRatio() { return 1; }
  getDrawingBufferSize(v) { return v.set(800, 600); }
  setSize() {} setPixelRatio() {} setClearColor() {} setAnimationLoop() {}
  render(scene, camera) {
    renderedCamera = camera;
    scene.traverse(o => { if (o.hover) overlay = o; });
  }
}
const fakeSpark = moduleURL(`import { Group } from '${three}';
  export class SparkRenderer extends Group { defaultView = {display:true}; }
  export class SplatLoader { async loadAsync() { return {}; } }
  export class SplatMesh extends Group {}`);
async function boot() {
  const ids = new Map();
  const K = [[450, 0, 288], [0, 460, 175], [0, 0, 1]];
  const rotation = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const scene = {
    preferred_model: {full_sh: true, path: 'fake.ply'},
    bounds: {min: [-1, -2, -3], max: [1, 2, 3]},
    capture_corridor: {
      frame_ids: [10, 11, 12], training_frame_ids: [10, 12],
      centers: [[5, 0, 0], [1, 2, 3], [0, 0, 0]], rotations_c2w: [rotation, rotation, rotation],
    },
    capture_cameras: [
      {frame_id: 10, K, resolution: [640, 360]},
      {frame_id: 12, K: [[712, 0, 320], ...K.slice(1)], resolution: [640, 360]},
    ],
  };
  Object.assign(globalThis, {
    window: new EventTarget(), location: { href: 'http://localhost/', search: '?embed=1&guided=0' },
    innerWidth: 800, innerHeight: 600, devicePixelRatio: 1,
    document: { body: new Element(), createElement: () => new Element(), querySelectorAll: () => [],
      getElementById(id) { if (!ids.has(id)) ids.set(id, new Element()); return ids.get(id); } },
    fetch: async () => ({ok: true, json: async () => scene}),
    sessionStorage: {getItem() {}, removeItem() {}}, Renderer,
  });
  const main = source('main.js').replace('new THREE.WebGLRenderer', 'new Renderer')
    .replace('@sparkjsdev/spark', fakeSpark)
    .replace(/from ["']\.\/(.+?\.js)["']/g, (_, file) => `from "${moduleURL(file === 'drone-model.js'
      ? `import { Group } from '${three}'; export const loadDroneModel = () => ({ group:new Group(), rotors:[] });`
      : source(file))}"`);
  await import(moduleURL(main));
  assert.equal(window.studioPort.getState().ready, true);
  return window.studioPort;
}
function input(type, x = 400, extra = {}) {
  canvas.dispatchEvent(Object.assign(new Event(type), {
    pointerId: 1, isPrimary: true, clientX: x, clientY: 300, button: 0, ...extra,
  }));
}

test('studio controls, physical gestures and a capture jump share the same poses', async () => {
  const port = await boot();
  const overview = { eye:[0, 0, 600], target:[0, 0, 0], up:[0, 1, 0], projection:{kind:'perspective', fovY:58} };
  assert.deepEqual(port.getState().bounds, {min:[-1,-3,-2],max:[5,3,2]});
  assert.equal(port.getState().navigation, 'walk');
  assert.throws(() => port.control({navigation:'orbit', guided:true}));
  port.setCamera(overview);
  assert.ok(renderedCamera.far > 600);
  assert.equal(overlay.visible, false);
  input('pointerdown'); input('pointerup');
  assert.deepEqual(port.getCamera(), overview);
  // Let step() settle without waiting in wall time. A control issued from
  // the parent needs to wake the loop even without any pointer or key input.
  const now = performance.now() + 1000;
  Object.defineProperty(performance, 'now', {value: () => now, configurable: true});
  try {
    window.viewer.step(0);
    assert.equal(port.getState().renderLoopRunning, false);
    port.control({trajectoryEnabled:true});
    assert.equal(port.getState().renderLoopRunning, true);
  } finally { delete performance.now; }
  port.control({navigation:'orbit', trajectoryEnabled:true});
  await port.control({quality:'medium'});
  assert.equal(port.getState().navigation, 'orbit');
  assert.equal(overlay.visible, true);
  const points = overlay.children.find(o => o.isPoints);
  assert.equal(points.geometry.attributes.position.count, 2);
  assert.equal(points.material.depthTest, false);
  assert.ok(overlay.renderOrder > 0);
  input('pointermove');
  assert.equal(canvas.style.cursor, 'pointer');
  assert.match(canvas.title, /12/);
  input('pointerdown', 400, {shiftKey:true}); input('pointerup');
  assert.deepEqual(port.getCamera(), overview);
  input('pointerdown'); input('pointermove', 450); input('pointerup', 400);
  assert.notDeepEqual(port.getCamera().eye, overview.eye);
  assert.deepEqual(port.getCamera().target.map(Math.round), [0, 0, 0]);
  input('pointerdown', 400, {button:2}); input('pointermove', 440); input('pointerup', 440);
  assert.ok(Math.abs(port.getCamera().target[0]) > 1);
  input('wheel', 400, {deltaY:-120});
  assert.ok(port.getState().distanceToFocus < 600);
  port.setCamera(overview);
  input('pointerdown'); input('pointerup');
  const expected = port.getCaptureViews()[1];
  assert.equal(expected.projection.K[0][0], 712);
  assert.deepEqual(port.getCamera(), expected);
  assert.equal(port.getState().navigation, 'walk');
  assert.equal(canvas.style.cursor, '');
  input('wheel', 400, {deltaY:-120});
  assert.ok(port.getCamera().eye[1] > .29);
  assert.equal(port.getCamera().projection.K[0][0], 712);
  port.control({trajectoryEnabled:false, navigation:'orbit'});
  assert.equal(overlay.visible, false);
  port.control({guided:true});
  assert.equal(port.getState().navigation, 'walk');
  assert.equal(port.getState().cameraDetached, false);
});
