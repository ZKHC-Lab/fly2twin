import test from 'node:test';
import assert from 'node:assert/strict';
import {displayRotation, applyMatrix3, transformBounds, rotationKind, rotationKey, resolveWorldUp, resolveDisplay, toColumnMajor} from '../web/points-coords.mjs';
import {normalizePose, normalizeProjection, normalizeCalibration, poseOf, viewMatrix, projectPoint, calibratedViewport, viewProjection, rotateCamera, panCamera, zoomCamera, autoRotateCamera, fitCamera, cameraDistance, makePerspective, isStudioPointsPath} from '../web/points-camera.mjs';
import {inspectChunk, streamRecords} from '../web/ply-core.mjs';
import {prepareTrajectory, trajectoryState} from '../web/trajectory-core.mjs';

const close = (a, b, eps = 1e-9, label = '') => {
  if (Array.isArray(a)) { assert.equal(a.length, b.length, label); a.forEach((v, i) => close(v, b[i], eps, `${label}[${i}]`)); return; }
  assert.ok(Math.abs(a - b) <= eps * Math.max(1, Math.abs(a), Math.abs(b)), `${label}: ${a} != ${b}`);
};
const length = v => Math.hypot(...v);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const apply4 = (m, p) => [0, 1, 2, 3].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r] * p[3]);

test('display rotation matches scene-contract for canonical Z, other ups and bounds', () => {
  close(applyMatrix3(displayRotation([0, 0, 1]), [1, 2, 3]), [1, 3, -2]);
  close(applyMatrix3(displayRotation([0, 1, 0]), [1, 2, 3]), [1, 2, 3]);
  close(applyMatrix3(displayRotation([0, 0, -1]), [1, 2, 3]), [1, -3, 2]);
  close(applyMatrix3(displayRotation([1, 0, 0]), [1, 2, 3]), [-2, 1, 3]);
  // Opposite-vector branch of three.js Quaternion.setFromUnitVectors.
  close(applyMatrix3(displayRotation([0, -1, 0]), [1, 2, 3]), [-1, -2, 3]);
  const arbitrary = [1, 1, 1];
  const up = arbitrary.map(v => v / length(arbitrary));
  close(applyMatrix3(displayRotation(arbitrary), up), [0, 1, 0], 1e-12);
  const m = displayRotation([1, 2, 3]);
  assert.ok(Math.abs(m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]) - 1) < 1e-12);
  assert.deepEqual(transformBounds(displayRotation([0, 0, 1]), [-1, -2, -3], [3, 4, 5]), {min: [-1, -3, -4], max: [3, 5, 2]});
  assert.deepEqual(resolveWorldUp({up_axis: 'z'}), [0, 0, 1]);
  assert.deepEqual(resolveWorldUp({up_axis: 'y'}), [0, 1, 0]);
  assert.deepEqual(resolveWorldUp({world_up: [0, 0, -1], up_axis: 'y'}), [0, 0, -1]);
  assert.deepEqual(resolveDisplay({up_axis: 'z'}).rotation, displayRotation([0, 0, 1]));
  assert.throws(() => displayRotation([0, 0, 0]));
  assert.throws(() => resolveDisplay({world_up: [0, 0]}));
  assert.equal(rotationKind(false), 0);
  assert.equal(rotationKind(true), 1);
  assert.equal(rotationKind(displayRotation([0, 0, 1])), 1);
  assert.equal(rotationKind(displayRotation([1, 0, 0])), 2);
  assert.throws(() => rotationKind([1, 2, 3]));
  assert.equal(rotationKey(displayRotation([1, 0, 0])), rotationKey(displayRotation([1, 0, 0])));
  assert.equal(toColumnMajor([1, 2, 3, 4, 5, 6, 7, 8, 9]).join(','), '1,4,7,2,5,8,3,6,9');
});

test('calibrated projection uses main.js half-pixel bounds and a centred letterbox', () => {
  const K = [[500, 0, 640], [0, 500, 360], [0, 0, 1]], resolution = [1280, 720];
  const projection = normalizeProjection({kind: 'calibrated', K, resolution});
  const camera = normalizePose({eye: [0, 0, 0], target: [0, 0, -1], up: [0, 1, 0], projection});
  const n = 0.01;
  for (const [px, py] of [[0, 0], [640, 360], [1279, 719], [317, 611]]) {
    const X = (px - K[0][2]) / K[0][0] * n, Y = -(py - K[1][2]) / K[1][1] * n;
    const ndc = projectPoint(camera, [X, Y, -n], resolution[0], resolution[1]);
    close(ndc[0], 2 * (px + 0.5) / resolution[0] - 1, 1e-6, `x${px}`);
    close(ndc[1], -(2 * (py + 0.5) / resolution[1] - 1), 1e-6, `y${py}`);
  }
  const viewport = calibratedViewport(1000, 1000, resolution);
  assert.deepEqual(viewport, {x: 0, y: 219, w: 1000, h: 563});
  const center = projectPoint(camera, [(640 - K[0][2]) / K[0][0] * n, -(360 - K[1][2]) / K[1][1] * n, -n], 1000, 563);
  const screenX = (center[0] + 1) / 2 * viewport.w + viewport.x;
  const screenY = (center[1] + 1) / 2 * viewport.h + viewport.y;
  close(screenX, 640.5 / 1280 * viewport.w + viewport.x, 1e-6, 'screen x');
  close(screenY, (1 - 360.5 / 720) * viewport.h + viewport.y, 1e-6, 'screen y');
  // Same half-pixel convention as three.js makePerspective.
  const reference = makePerspective((-0.5 - K[0][2]) / K[0][0] * n, (1280 - 0.5 - K[0][2]) / K[0][0] * n,
    (K[1][2] + 0.5) / K[1][1] * n, -(720 - 0.5 - K[1][2]) / K[1][1] * n, n, 500);
  const actual = viewProjection(camera, 1000, 563);
  reference.forEach((v, i) => close(actual[i], v, 1e-6, `m${i}`));
});

test('perspective fovY maps the vertical and horizontal frame edges to NDC 1', () => {
  for (const fovY of [30, 58, 90]) {
    const projection = normalizeProjection({kind: 'perspective', fovY});
    const camera = normalizePose({eye: [0, 0, 0], target: [0, 0, -1], up: [0, 1, 0], projection});
    const aspect = 800 / 400;
    const top = Math.tan(fovY * Math.PI / 360);
    close(projectPoint(camera, [top * aspect, 0, -1], 800, 400)[0], 1, 1e-6);
    close(projectPoint(camera, [-top * aspect, 0, -1], 800, 400)[0], -1, 1e-6);
    close(projectPoint(camera, [0, top, -1], 800, 400)[1], 1, 1e-6);
    close(projectPoint(camera, [0, -top, -1], 800, 400)[1], -1, 1e-6);
  }
});

test('eye/target/up pose keeps arbitrary roll and survives orbit takeover', () => {
  const projection = normalizeProjection({kind: 'perspective', fovY: 58});
  const roll = 25 * Math.PI / 180;
  const camera = normalizePose({eye: [4, 3, 9], target: [0, 0, 0], up: [Math.sin(roll), Math.cos(roll), 0], projection});
  const pose = poseOf(camera);
  close(length(pose.up), 1);
  close(dot(pose.up, sub(pose.target, pose.eye)), 0, 1e-12);
  const distance = cameraDistance(camera);
  const view = viewMatrix(camera);
  close(apply4(view, [...camera.eye, 1]).slice(0, 3), [0, 0, 0], 1e-6, 'eye');
  assert.ok(Math.abs(apply4(view, [...camera.target, 1])[2] + distance) < 1e-6);
  // Horizontal drag orbits around the camera up, so roll must not snap back to world Y.
  const yawed = rotateCamera(camera, 140, 0);
  close(cameraDistance(yawed), distance, 1e-12);
  close(yawed.up, camera.up, 1e-12, 'yaw keeps up');
  close(yawed.target, camera.target, 1e-12);
  assert.ok(Math.abs(Math.acos(Math.max(-1, Math.min(1, yawed.up[1]))) - Math.acos(Math.max(-1, Math.min(1, camera.up[1])))) < 1e-12);
  assert.ok(Math.acos(Math.max(-1, Math.min(1, camera.up[1]))) > 0.1);
  // Vertical drag changes pitch while keeping the camera basis orthonormal.
  const pitched = rotateCamera(yawed, 0, 70);
  close(cameraDistance(pitched), distance, 1e-12);
  close(dot(pitched.up, sub(pitched.target, pitched.eye)), 0, 1e-12);
  close(length(pitched.up), 1, 1e-12);
  // Programmatic gestures share the same path.
  const auto = autoRotateCamera(camera, 1000);
  close(cameraDistance(auto), distance, 1e-12);
  close(auto.up, camera.up, 1e-12, 'auto keeps up');
});

test('pan, zoom and fit preserve the camera contract', () => {
  const projection = normalizeProjection({kind: 'perspective', fovY: 58});
  const camera = normalizePose({eye: [0, 0, 10], target: [0, 0, 0], up: [0, 1, 0], projection});
  const panned = panCamera(camera, 20, -10);
  const eyeDelta = sub(panned.eye, camera.eye), targetDelta = sub(panned.target, camera.target);
  close(eyeDelta, targetDelta, 1e-12);
  close(cameraDistance(panned), cameraDistance(camera), 1e-12);
  const zoomed = zoomCamera(camera, 120);
  close(cameraDistance(zoomed), 10 * Math.exp(0.12), 1e-9);
  close(zoomed.target, camera.target, 1e-12);
  const fitted = fitCamera(camera, [-1, -2, -3], [3, 4, 5]);
  close(fitted.target, [1, 1, 1], 1e-12);
  close(fitted.up, [0, 1, 0], 1e-12);
  assert.ok(cameraDistance(fitted) > 0);
  assert.throws(() => normalizePose({eye: [0, 0, 0], target: [0, 0, 0], up: [0, 1, 0], projection}));
  assert.throws(() => normalizeProjection({kind: 'perspective', fovY: 0}));
  assert.throws(() => normalizeProjection({kind: 'calibrated', K: [[0, 0, 0], [0, 0, 0], [0, 0, 1]], resolution: [1, 1]}));
  assert.equal(normalizeCalibration(null), null);
});

const header = n => Buffer.from(`ply\nformat binary_little_endian 1.0\nelement vertex ${n}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar window_id\nend_header\n`);
const records = Buffer.alloc(16 * 9);
for (let i = 0; i < 9; i++) {
  records.writeFloatLE(i - 4.25, i * 16); records.writeFloatLE(i === 0 ? -0 : i * .5, i * 16 + 4);
  records.writeFloatLE(100 - i, i * 16 + 8);
  records.set([i, 255 - i, 128, [12, 12, 13, 13, 13, 15, 15, 14, 14][i]], i * 16 + 12);
}
async function* fragment(data) { let i = 0; const sizes = [1, 3, 27, 5, 67]; while (i < data.length) { const n = sizes[i % sizes.length]; yield data.subarray(i, i + n); i += n; } }

test('PLY bounds use the display rotation while bytes and point order stay intact', async () => {
  const original = Buffer.from(records), bytes = new Uint8Array(records);
  const points = Array.from({length: 9}, (_, i) => [records.readFloatLE(i * 16), records.readFloatLE(i * 16 + 4), records.readFloatLE(i * 16 + 8)]);
  for (const worldUp of [[0, 0, 1], [0, 0, -1], [1, 0, 0], [1, 2, 3]]) {
    const meta = inspectChunk(bytes, displayRotation(worldUp));
    const mapped = points.map(p => applyMatrix3(displayRotation(worldUp), p));
    for (let j = 0; j < 3; j++) {
      close(meta.lo[j], Math.min(...mapped.map(p => p[j])), 1e-6);
      close(meta.hi[j], Math.max(...mapped.map(p => p[j])), 1e-6);
    }
    assert.deepEqual(Buffer.from(bytes), original, 'inspect must not rewrite bytes');
    const output = [];
    await streamRecords(fragment(Buffer.concat([header(9), records])), 9, async (stage, length) => {
      inspectChunk(stage.subarray(0, length), displayRotation(worldUp));
      output.push(Buffer.from(stage.subarray(0, length)));
      return stage.buffer;
    }, 4);
    assert.deepEqual(Buffer.concat(output), records, 'point order and bytes preserved');
  }
  // Old boolean protocol still works.
  assert.deepEqual(inspectChunk(new Uint8Array(records), true).lo, [-4.25, 92, -4]);
  assert.deepEqual(inspectChunk(new Uint8Array(records), false).hi, [3.75, 4, 100]);
  new DataView(bytes.buffer).setFloat32(0, NaN, true);
  assert.throws(() => inspectChunk(bytes, displayRotation([1, 0, 0])), /非有限/);
});

test('trajectory conversion shares the point rotation for every world_up', () => {
  const doc = {label: 'test', coordinate_system: 'ply', tracks: [{id: 'c', points: [[1, 2, 3], [4, 5, 6]], frame_ids: [1, 2]}]};
  for (const worldUp of [[0, 0, 1], [0, 0, -1], [1, 0, 0], [1, 2, 3]]) {
    const prepared = prepareTrajectory(doc, worldUp);
    const expected = doc.tracks[0].points.map(p => applyMatrix3(displayRotation(worldUp), p));
    close(prepared.tracks[0].points, expected, 1e-12);
    assert.equal(prepared.pointCount, 2);
    assert.equal(trajectoryState(prepared, true).points, 2);
    assert.deepEqual(prepared.worldUp, worldUp.map(v => v / length(worldUp)));
  }
  assert.deepEqual(prepareTrajectory(doc, 'z').tracks[0].points, [[1, 3, -2], [4, 6, -5]]);
  assert.deepEqual(prepareTrajectory(doc, 'y').tracks[0].points, doc.tracks[0].points);
  assert.throws(() => prepareTrajectory(doc, 'x'));
  assert.throws(() => prepareTrajectory(doc, [0, 0, 0]));
});


test('studio embed path is distinct from the old compare and single pages', () => {
  assert.equal(isStudioPointsPath('/points.html'), true);
  assert.equal(isStudioPointsPath('/points'), true);
  assert.equal(isStudioPointsPath('/'), false);
  assert.equal(isStudioPointsPath('/index.html'), false);
});

test('non-Z-up rotation preserves projection for points and GS camera poses', () => {
  const K = [[520, 0, 641], [0, 515, 358], [0, 0, 1]], resolution = [1280, 720];
  const projection = normalizeProjection({kind: 'calibrated', K, resolution});
  const eye = [2, -3, 5], target = [.5, 0, 0], up = [.2, .8, .3];
  const sourcePoints = [[0, 0, 0], [1, 2, 3], [-2, .5, 4], [3, -1, -2]];
  for (const worldUp of [[0, 0, 1], [0, 0, -1], [1, 0, 0], [1, 1, 1]]) {
    const R = displayRotation(worldUp);
    const sourceCamera = normalizePose({eye, target, up, projection});
    const displayCamera = normalizePose({eye: applyMatrix3(R, eye), target: applyMatrix3(R, target), up: applyMatrix3(R, up), projection});
    const sourceView = viewMatrix(sourceCamera), displayView = viewMatrix(displayCamera);
    const sourceProjection = viewProjection(sourceCamera, resolution[0], resolution[1]);
    const displayProjection = viewProjection(displayCamera, resolution[0], resolution[1]);
    for (const p of sourcePoints) {
      // GS applies the same world rotation to the scene and to eye/target/up
      // (CaptureRail: q_display = q_R * q_source). The point-cloud path applies
      // R in the shader. Both must agree in camera space and in clip space.
      const sourceEye = apply4(sourceView, [...p, 1]).slice(0, 3);
      const displayEye = apply4(displayView, [...applyMatrix3(R, p), 1]).slice(0, 3);
      close(displayEye, sourceEye, 1e-6, `view ${worldUp}:${p}`);
      const sourceClip = apply4(sourceProjection, [...p, 1]);
      const displayClip = apply4(displayProjection, [...applyMatrix3(R, p), 1]);
      close(displayClip[0] / displayClip[3], sourceClip[0] / sourceClip[3], 1e-6, `ndc x ${worldUp}:${p}`);
      close(displayClip[1] / displayClip[3], sourceClip[1] / sourceClip[3], 1e-6, `ndc y ${worldUp}:${p}`);
      close(displayClip[2] / displayClip[3], sourceClip[2] / sourceClip[3], 1e-6, `ndc z ${worldUp}:${p}`);
    }
  }
});
