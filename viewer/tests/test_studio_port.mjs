// Pure-CPU contract tests for the studio bridge and scene calibration status.
// Run: node viewer/tests/test_studio_port.mjs
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import * as THREE from "../vendor/three/build/three.module.js";

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const threeUrl = pathToFileURL(path.join(root, "vendor/three/build/three.module.js")).href;

async function loadWithThree(relative) {
  const source = fs.readFileSync(path.join(root, relative), "utf8")
    .replace('"three"', JSON.stringify(threeUrl))
    .replace("'three'", JSON.stringify(threeUrl));
  return import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));
}

const {
  calibrationMatrix,
  cloneProjection,
  installStudioPort,
  letterboxViewport,
  panOffset,
  parsePose,
  parseProjection,
  poseFromCamera,
  poseFromPositionQuaternion,
  poseQuaternion,
  rotateVectorAround,
  zoomFactor,
} = await loadWithThree("src/studio-port.js");

function almost(actual, expected, tolerance = 1e-9, message = "") {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${message} ${actual} != ${expected}`);
}
function vecAlmost(actual, expected, tolerance = 1e-9, message = "") {
  assert.equal(actual.length, expected.length, message);
  actual.forEach((value, i) => almost(value, expected[i], tolerance, `${message}[${i}]`));
}

// 1. Camera -> pose -> quaternion keeps eye, roll (up) and target distance.
{
  const camera = new THREE.PerspectiveCamera(58, 16 / 9, 0.03, 200);
  camera.position.set(1.25, 2.5, -3.75);
  camera.quaternion.setFromEuler(new THREE.Euler(0.18, 0.72, -0.24, "YXZ"));
  const projection = { kind: "calibrated", K: [[612, 0, 310], [0, 618, 170], [0, 0, 1]], resolution: [640, 360] };
  const pose = poseFromCamera(camera, projection, 7.5);
  vecAlmost(pose.eye, camera.position.toArray());
  const parsed = parsePose(pose);
  // This is exactly studioSetCamera's code path: parsePose() then
  // poseQuaternion(parsed), not poseQuaternion(raw).
  assert.doesNotThrow(() => poseQuaternion(parsed), "parsed pose path");
  const reconstructed = poseQuaternion(parsed);
  almost(1 - Math.abs(reconstructed.dot(camera.quaternion)), 0, 1e-12, "quaternion");
  almost(parsed.eye.distanceTo(parsed.target), 7.5, 1e-9, "target distance");
  assert.deepEqual(pose.projection, projection);
  assert.notEqual(pose.projection.K, projection.K, "projection must be copied");
}

// 2. Calibrated projection matrix matches the viewer formula, principal point
//    included, independently of the letterbox viewport.
{
  const K = [[500, 0, 123.5], [0, 505, 200.25], [0, 0, 1]];
  const resolution = [640, 360];
  const matrix = calibrationMatrix(K, resolution, 0.03, 200);
  almost(matrix.elements[0], 2 * K[0][0] / resolution[0], 1e-12, "m0");
  almost(matrix.elements[5], 2 * K[1][1] / resolution[1], 1e-12, "m5");
  almost(matrix.elements[8], (resolution[0] - 1 - 2 * K[0][2]) / resolution[0], 1e-12, "m8");
  almost(matrix.elements[9], (2 * K[1][2] + 1 - resolution[1]) / resolution[1], 1e-12, "m9");
  const box = letterboxViewport(resolution, 800, 600);
  assert.deepEqual(box, { width: 800, height: 450, left: 0, top: 75, fit: 1.25 });
}

// 3. getCamera -> setCamera -> getCamera is symmetric, including a long target
//    distance and a non-centred principal point.
{
  const projection = { kind: "calibrated", K: [[540, 0, 300], [0, 550, 190], [0, 0, 1]], resolution: [600, 400] };
  const pose = {
    eye: [0.5, 1.4, -2],
    target: [3.5, 0.2, 4],
    up: [0.12, 0.98, 0.15],
    projection,
  };
  const parsed = parsePose(pose);
  const quaternion = poseQuaternion(parsed);
  const camera = new THREE.PerspectiveCamera(58, 1.5, 0.03, 200);
  camera.position.copy(parsed.eye);
  camera.quaternion.copy(quaternion);
  const distance = parsed.eye.distanceTo(parsed.target);
  almost(distance, Math.hypot(3, -1.2, 6), 1e-12, "input distance");
  const read = poseFromCamera(camera, projection, distance);
  almost(parsePose(read).eye.distanceTo(parsePose(read).target), distance, 1e-9, "long target kept");
  const clone = camera.clone();
  clone.quaternion.copy(poseQuaternion(parsePose(read)));
  const again = poseFromCamera(clone, projection, parsePose(read).eye.distanceTo(parsePose(read).target));
  vecAlmost(read.eye, again.eye);
  vecAlmost(read.target, again.target, 1e-9);
  vecAlmost(read.up, again.up, 1e-9);
}

// 4. Projection validation rejects guessed/invalid calibration instead of
//    silently accepting it.
{
  assert.throws(() => parseProjection({ kind: "calibrated", K: [[0, 0, 1], [0, 1, 1], [0, 0, 1]], resolution: [10, 10] }));
  assert.throws(() => parseProjection({ kind: "calibrated", K: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] }));
  assert.throws(() => parseProjection({ kind: "perspective", fovY: 179 }));
  assert.deepEqual(parseProjection({ kind: "perspective", fovY: 58 }), { kind: "perspective", fovY: 58 });
  const a = cloneProjection({ kind: "calibrated", K: [[1, 0, 2], [0, 1, 3], [0, 0, 1]], resolution: [4, 5] });
  assert.notEqual(a.K, undefined);
}

// 5. CV optical axis -> display GL forward/up conversion.
{
  const rotation = new THREE.Matrix4().makeRotationY(Math.PI / 3);
  const cvQuaternion = new THREE.Quaternion().setFromRotationMatrix(rotation);
  // scene-contract's CV -> GL basis change: c2w columns (right, down, forward)
  // become (right, -down, -forward).
  const flip = new THREE.Quaternion(1, 0, 0, 0); // 180 deg about X
  const glQuaternion = cvQuaternion.clone().multiply(flip);
  const view = poseFromPositionQuaternion(new THREE.Vector3(1, 2, 3), glQuaternion, { kind: "perspective", fovY: 58 }, 2);
  const forward = new THREE.Vector3(...view.target).sub(new THREE.Vector3(...view.eye)).normalize();
  const expectedForward = new THREE.Vector3(0, 0, 1).applyQuaternion(cvQuaternion);
  vecAlmost(forward.toArray(), expectedForward.toArray(), 1e-9, "optical axis");
  const up = new THREE.Vector3(...view.up);
  const expectedUp = new THREE.Vector3(0, -1, 0).applyQuaternion(cvQuaternion);
  vecAlmost(up.toArray(), expectedUp.toArray(), 1e-9, "image-down to up");
}

// 6. Gesture helpers: CSS pixels, dy drives zoom, camera-relative pan.
{
  const identity = new THREE.Quaternion();
  const units = 0.01;
  const rightDrag = panOffset(identity, 10, 0, units);
  vecAlmost(rightDrag.toArray(), [-0.1, 0, 0], 1e-12, "drag right");
  const downDrag = panOffset(identity, 0, 10, units);
  vecAlmost(downDrag.toArray(), [0, 0.1, 0], 1e-12, "drag down");
  assert.ok(zoomFactor(10) > 1 && zoomFactor(-10) < 1, "zoom sign");
  almost(zoomFactor(0), 1);
  const quarter = rotateVectorAround(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), Math.PI / 2);
  vecAlmost(quarter.toArray(), [0, 0, -1], 1e-12, "rotate");
}

// 7. Bridge wiring: every port method routes to the supplied API.
{
  const calls = [];
  const api = {};
  for (const name of ["getState", "getCamera", "setCamera", "gesture", "control", "getCanvas", "getCaptureViews"])
    api[name] = (...args) => { calls.push([name, ...args]); return name; };
  const previous = globalThis.window;
  globalThis.window = {};
  try {
    const port = installStudioPort(api);
    assert.equal(globalThis.window.studioPort, port);
    assert.equal(port.getCamera(), "getCamera");
    port.setCamera({});
    port.gesture("zoom", 0, 4);
    port.control({ flight: false });
    assert.deepEqual(calls.map(([name]) => name), ["getCamera", "setCamera", "gesture", "control"]);
    assert.deepEqual(calls[2], ["gesture", "zoom", 0, 4]);
  } finally {
    globalThis.window = previous;
  }
}

// 8. Scene contract keeps old fixtures working but does not call a K-less
//    capture record "calibrated".
{
  const { loadSceneContract } = await loadWithThree("src/scene-contract.js");
  const base = {
    preferred_model: { full_sh: true, path: "model.ply" },
    capture_corridor: {
      training_frame_ids: [0], frame_ids: [0], centers: [[0.5, 1, 1.5]],
      rotations_c2w: [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]],
    },
    capture_cameras: [{ frame_id: 0 }],
    bounds: { min: [0, 0, 0], max: [1, 2, 3] },
  };
  globalThis.location = { href: "http://localhost/viewer/", search: "" };
  globalThis.fetch = async () => ({ ok: true, json: async () => scene });
  let scene = base;
  const legacy = await loadSceneContract("/scene.json");
  assert.deepEqual(legacy.navigationData.bounds, { min: [-1.5, -1.5, -3.5], max: [2.5, 4.5, 1.5] });
  assert.equal(legacy.captureCalibration, undefined);
  assert.equal(legacy.captureCalibrationStatus, "missing-K");
  assert.equal(legacy.pointUrl, undefined);

  scene = {
    ...base,
    capture_cameras: [{ frame_id: 0, K: [[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]], resolution: [2, 2] }],
  };
  const calibrated = await loadSceneContract("/scene.json");
  assert.equal(calibrated.captureCalibrationStatus, "calibrated");
  assert.deepEqual(calibrated.captureCalibration.K, scene.capture_cameras[0].K);
  assert.deepEqual(calibrated.viewFrameIds, [0]);
  assert.equal(calibrated.manifestUrl, "http://localhost/scene.json");

  scene = { ...base, capture_cameras: [] };
  assert.equal((await loadSceneContract("/scene.json")).captureCalibrationStatus, "missing-camera");
}

// 9. Idle detector regression: a held navigation key must keep the render loop
//    alive on the first tiny-dt frame after an idle wake.
{
  const { cameraIsActive, hasNavigationInput } = await import(
    pathToFileURL(path.join(root, "src/motion.js")).href
  );
  const empty = new Set();
  assert.equal(hasNavigationInput(empty), false);
  assert.equal(cameraIsActive({ keys: empty }), false);
  assert.equal(cameraIsActive({ keys: new Set(["KeyW"]) }), true, "held W");
  assert.equal(cameraIsActive({ keys: empty, velocityLengthSq: 1e-6 }), true, "residual velocity");
  for (const [flag, value] of [
    ["flight", true], ["cruise", true], ["tween", true], ["moved", true],
  ]) assert.equal(cameraIsActive({ keys: empty, [flag]: value }), true, flag);
  assert.equal(cameraIsActive({ keys: empty, openingRail: 0 }), true, "opening rail");

  // Static guard: main.js must use the predicate in renderScene and refresh the
  // idle clock in step; the old inline moving check is what froze the view.
  const main = fs.readFileSync(path.join(root, "src/main.js"), "utf8");
  assert.match(main, /cameraIsActive\(\{/);
  assert.match(main, /hasNavigationInput\(keys\) \|\| velocity\.lengthSq\(\) > 1e-8/);
  assert.match(main, /lastMotionAt = performance\.now\(\)/);
  assert.doesNotMatch(main, /const moving = flight \|\| cruise \|\| tween \|\| openingRail/);
}

console.log("studio port: all checks passed");
