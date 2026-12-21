import assert from 'node:assert/strict';
import test from 'node:test';
import {createSurfaceRenderer, parseMesh, parsePatches, patchSorter, surfaceView} from '../web/surface-render.mjs';

const text = new TextEncoder();
const scene = {vertices: 3, faces: 1, patchCount: 2, mesh: '/mesh', patches: '/patches', upAxis: 'z'};
const camera = {eye: [2, 3, -4], target: [2, 3, -5], up: [0, 1, 0],
  projection: {kind: 'calibrated', resolution: [640, 480], K: [[300, 0, 233], [0, 320, 159], [0, 0, 1]]}};
const patch = [2, 6, 3, 2, 0, 0, 0, 0, 1, 0, 0.1, 0.2, 0.3, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const second = [2, 7, ...patch.slice(2)];
const approx = (a, b) => assert.ok(Math.abs(a - b) < 1e-4, `${a} != ${b}`);

function npy(rows = [patch, second], version = 1, header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${rows.length}, 22), }`) {
  const offset = version === 1 ? 10 : 12, size = Math.ceil((offset + header.length + 1) / 64) * 64;
  const bytes = new Uint8Array(size + rows.length * 88), view = new DataView(bytes.buffer);
  bytes.set([0x93, 78, 85, 77, 80, 89, version, 0]);
  if (version === 1) view.setUint16(8, size - offset, true);
  else view.setUint32(8, size - offset, true);
  bytes.set(text.encode(header.padEnd(size - offset - 1) + '\n'), offset);
  rows.flat().forEach((v, i) => view.setFloat32(size + 4 * i, v, true));
  return bytes.buffer;
}

function ply(rgb = false, index = 2, count = 3, x = 1) {
  const lines = ['ply', 'format binary_little_endian 1.0', 'comment not end_header', 'element vertex 3',
    'property float x', 'property float32 y', 'property float z'];
  if (rgb) lines.push('property uint8 red', 'property uchar green', 'property uchar blue');
  const header = text.encode([...lines, 'element face 1',
    rgb ? 'property list uint8 uint32 vertex_index' : 'property list uchar int vertex_indices', 'end_header', ''].join('\r\n'));
  const bytes = new Uint8Array(header.length + 3 * (rgb ? 15 : 12) + 13), view = new DataView(bytes.buffer);
  bytes.set(header);
  let offset = header.length;
  for (const vertex of [[x, 3, 0], [2, 3, 0], [2, 3, 2]]) {
    for (const v of vertex) { view.setFloat32(offset, v, true); offset += 4; }
    if (rgb) { bytes.set([200, 100, 255], offset); offset += 3; }
  }
  view.setUint8(offset++, count);
  for (const id of [0, 1, index]) { view.setInt32(offset, id, true); offset += 4; }
  return bytes.buffer;
}

test('PLY keeps source XYZ, colors and triangle topology; bounds use display Y-up', () => {
  for (const rgb of [false, true]) {
    const {positions, colors, indices, bounds} = parseMesh(ply(rgb), scene);
    assert.deepEqual([...positions], [1, 3, 0, 2, 3, 0, 2, 3, 2]);
    assert.deepEqual([...indices], [0, 1, 2]);
    assert.deepEqual(colors && [...colors], rgb ? [200, 100, 255, 200, 100, 255, 200, 100, 255] : null);
    assert.deepEqual(bounds.center, [1.5, 1, -3]);
    approx(bounds.radius, Math.sqrt(1.25));
  }
});

test('PLY checks header, record count, finite XYZ and every face index before drawing', () => {
  assert.throws(() => parseMesh(ply(), {...scene, vertices: 4}), /数量/);
  assert.throws(() => parseMesh(new ArrayBuffer(65537), scene), /头部/);
  assert.throws(() => parseMesh(ply().slice(0, -1), scene), /长度/);
  assert.throws(() => parseMesh(ply(false, 2, 4), scene), /三角面/);
  assert.throws(() => parseMesh(ply(false, 2, 3, Infinity), scene), /非有限/);
  for (const id of [-1, 3]) assert.throws(() => parseMesh(ply(true, id), scene), /越界/);
});

test('NPY uses version-specific header length; disk bounds account for both non-orthogonal axes', () => {
  const row = [...patch]; row[3] = 3; row[6] = 4;
  for (const version of [1, 2, 3]) {
    const {data, centers, bounds} = parsePatches(npy([row], version), 1);
    assert.deepEqual(data, new Float32Array(row));
    assert.deepEqual([...centers], [2, 6, 3]);
    assert.deepEqual(bounds.min, [-3, 2, -6]);
    assert.deepEqual(bounds.max, [7, 4, -6]);
  }
});

test('NPY rejects bad headers, object or Fortran data, wrong shape, truncation and nonfinite coefficients', () => {
  const dict = `{'descr': '<f4', 'fortran_order': False, 'shape': (1, 22), }`;
  for (const header of [dict.replace('<f4', '|O'), dict.replace('False', 'True'), dict.replace('22', '21'),
    dict.replace('(1,', '(2,'), dict.replace('False', 'eval(0)'), dict.replace('shape', 'descr'), dict.padEnd(4100)])
    assert.throws(() => parsePatches(npy([patch], 2, header), 1), /NPY/);
  assert.throws(() => parsePatches(npy([patch], 4), 1), /NPY/);
  assert.throws(() => parsePatches(npy().slice(0, -1), 2), /长度/);
  assert.throws(() => parsePatches(npy([[...patch.slice(0, 21), NaN]]), 1), /非有限/);
});

function clip(m, [x, y, z]) {
  return [0, 1, 2, 3].map(i => m[i] * x + m[4 + i] * y + m[8 + i] * z + m[12 + i]);
}

test('calibrated projection preserves the off-centre OpenCV pixel centres, aspect and 6 cm clipping plane', () => {
  const {bounds} = parsePatches(npy(), 2);
  const {matrix, viewport, eye} = surfaceView(camera, 1440, 960, bounds);
  assert.deepEqual(viewport, {x: 80, y: 0, w: 1280, h: 960});
  assert.deepEqual(eye, [2, 4, 3]);
  const [x, y, , w] = clip(matrix, [4, 4, -8]);
  approx((x / w + 1) * viewport.w / 2, (233 + 0.5 + 300 * 2 / 4) * 2);
  approx((1 - y / w) * viewport.h / 2, (159 + 0.5 - 320 * 1 / 4) * 2);
  for (const depth of [0.059, 0.061]) {
    const [, , z, d] = clip(matrix, [2, 3, -4 - depth]);
    assert.equal(z >= -d, depth > 0.06);
  }
  const pose = {...camera, projection: {kind: 'perspective', fovY: 90}};
  const free = surfaceView(pose, 1200, 600, bounds);
  assert.deepEqual(free.viewport, {x: 0, y: 0, w: 1200, h: 600});
  const [right, top, , distance] = clip(free.matrix, [6, 5, -6]);
  approx(right / distance, 1); approx(top / distance, 1);
});

test('patch order reverses the positive depth key and id, not Euclidean distance; updates on camera moves', () => {
  const centers = new Float32Array([100, 5, 3, 2, 6, 3, 2, 6.000001, 3, 2, 4.02, 3, 2, 3, 3]);
  const sort = patchSorter(centers);
  assert.deepEqual([...sort(camera)], [2, 1, 0, 4, 3]);
  assert.deepEqual([...sort({...camera, target: [2, 3, -3]})], [4, 3, 2, 1, 0]);
  assert.deepEqual([...sort({...camera, target: [3, 3, -4]})], [0, 4, 3, 2, 1]);
  assert.deepEqual([...sort(camera)], [2, 1, 0, 4, 3]);
});

// Record GL submissions, not a substitute for checking the pixels in a real browser.
function fakeCanvas(overrides = {}) {
  const calls = [];
  const gl = new Proxy({drawingBufferWidth: 640, drawingBufferHeight: 480, getParameter: () => 4096,
    getProgramParameter: () => true, getShaderParameter: () => true, getExtension: () => ({}),
    checkFramebufferStatus: () => 'FRAMEBUFFER_COMPLETE', getError: () => 'NO_ERROR', isContextLost: () => false, ...overrides}, {
    get(target, name) {
      if (name in target) return target[name];
      if (/^[A-Z]/.test(name)) return name;
      return (...args) => calls.push([name, ...args]);
    },
  });
  return {getContext: () => gl, called: name => calls.filter(c => c[0] === name).map(c => c.slice(1))};
}

test('each pass loads only its own asset, issues triangle draws and disposes its resources', async t => {
  const assets = {'/patches': npy(), '/mesh': ply()};
  const fetch = t.mock.method(globalThis, 'fetch', async url => new Response(assets[url],
    {headers: {'Content-Length': assets[url].byteLength}}));
  const canvas = fakeCanvas(), renderer = await createSurfaceRenderer(canvas, scene, 'plane');
  assert.equal(renderer.device.precision, 'RGBA32F');
  renderer.draw(camera);
  assert.deepEqual(canvas.called('drawArraysInstanced'), [['TRIANGLE_STRIP', 0, 4, 2]]);
  assert.deepEqual([...canvas.called('bufferSubData')[0][2]], [1, 0]);
  const packed = canvas.called('texSubImage2D')[0].at(-1);
  assert.deepEqual(packed.slice(0, 24), new Float32Array([2, 6, 3, 0.5, 2, 0, 0, 0.1, 0, 0, 1, 0.2,
    1, 2, 3, 0.3, 4, 5, 6, 0, 7, 8, 9, 0]));
  assert.deepEqual(canvas.called('blendFunc'), [['ONE', 'ONE_MINUS_SRC_ALPHA']]);
  renderer.dispose(); renderer.dispose();
  assert.equal(canvas.called('deleteTexture').length, 1);
  assert.throws(() => renderer.draw(camera), /释放/);
  const other = fakeCanvas(), mesh = await createSurfaceRenderer(other, scene, 'mesh');
  mesh.draw(camera);
  assert.deepEqual(other.called('uniformMatrix4fv')[0][2], canvas.called('uniformMatrix4fv')[0][2]);
  assert.deepEqual(other.called('drawElements'), [['TRIANGLES', 3, 'UNSIGNED_INT', 0]]);
  assert.deepEqual(other.called('enable'), [['DEPTH_TEST']]);
  assert.deepEqual(fetch.mock.calls.map(call => call.arguments[0]), ['/patches', '/mesh']);
  mesh.dispose();
});

test('plane reports allocation or float-blend failures instead of switching to an 8-bit approximation', async t => {
  const bytes = npy();
  t.mock.method(globalThis, 'fetch', async () => new Response(bytes, {headers: {'Content-Length': bytes.byteLength}}));
  const half = fakeCanvas({getExtension: name => name === 'EXT_color_buffer_half_float'});
  const renderer = await createSurfaceRenderer(half, scene, 'plane');
  renderer.draw(camera);
  assert.equal(renderer.device.precision, 'RGBA16F');
  renderer.dispose();
  await assert.rejects(createSurfaceRenderer(fakeCanvas({getExtension: () => null}), scene, 'plane'), /浮点/);
  const failed = fakeCanvas({getError: () => 0x505});
  await assert.rejects(createSurfaceRenderer(failed, scene, 'plane'), /纹理上传失败.*0x505/);
  assert.equal(failed.called('deleteTexture').length, 1);
});

test('download size is checked before allocation and during streaming', async t => {
  for (const length of [512 * 1024 * 1024 + 1, 0, 1, 3]) {
    const fetch = t.mock.method(globalThis, 'fetch', async () => new Response(new Uint8Array(2), {headers: {'Content-Length': length}}));
    await assert.rejects(createSurfaceRenderer(fakeCanvas(), scene, 'plane'), /表面数据/);
    fetch.mock.restore();
  }
});
