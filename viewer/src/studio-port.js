// Same-origin bridge used by the reconstruction workbench when it embeds
// /viewer/index.html?manifest=...&embed=1&guided=0&capture=1.
//
// The public pose is in DISPLAY world coordinates with +Y up (the viewer rotates
// non-Z-up source worlds onto +Y). eye/target define the optical axis; up carries
// the camera roll. A calibrated projection keeps the capture K, which may have an
// off-centre principal point and a different aspect ratio than the iframe
// (the renderer letterboxes it).
import * as THREE from "three";

// Shared gesture constants with the workbench's point-cloud camera
// (viewer/studio/web/points-camera.mjs), so a gesture forwarded to
// either representation moves both by the same amount.
export const ROTATE_RADIANS_PER_PIXEL = 0.006;
export const PAN_FRACTION_PER_PIXEL = 0.0015;
export const ZOOM_RATE = 0.001;
export const MIN_DISTANCE = 0.05;
export const MAX_DISTANCE = 1000;

const isFiniteNumber = (value) => typeof value === "number" && Number.isFinite(value);

function readVec3(value, name) {
  if (!Array.isArray(value) || value.length !== 3 || !value.every(isFiniteNumber))
    throw new TypeError(`${name} must be [x, y, z] with finite numbers`);
  return new THREE.Vector3(value[0], value[1], value[2]);
}

export function cloneProjection(projection) {
  if (projection.kind === "perspective")
    return { kind: "perspective", fovY: projection.fovY };
  return {
    kind: "calibrated",
    K: projection.K.map((row) => row.slice()),
    resolution: projection.resolution.slice(),
  };
}

export function parseProjection(projection) {
  if (!projection || typeof projection !== "object")
    throw new TypeError("pose.projection must be an object");
  if (projection.kind === "perspective") {
    const fovY = Number(projection.fovY);
    if (!(fovY > 1 && fovY < 179))
      throw new RangeError("perspective fovY must be within (1, 179) degrees");
    return { kind: "perspective", fovY };
  }
  if (projection.kind === "calibrated") {
    const { K, resolution } = projection;
    if (
      !Array.isArray(K) ||
      K.length !== 3 ||
      K.some((row) => !Array.isArray(row) || row.length !== 3 || !row.every(isFiniteNumber))
    )
      throw new TypeError("calibrated K must be a 3x3 matrix of finite numbers");
    if (!(K[0][0] > 0) || !(K[1][1] > 0) || K[2][0] !== 0 || K[2][1] !== 0 || K[2][2] !== 1)
      throw new RangeError("calibrated K needs fx > 0, fy > 0 and last row [0, 0, 1]");
    if (
      !Array.isArray(resolution) ||
      resolution.length !== 2 ||
      !resolution.every((value) => isFiniteNumber(value) && value > 0)
    )
      throw new TypeError("calibrated resolution must be [width, height] > 0");
    return { kind: "calibrated", K: K.map((row) => row.slice()), resolution: resolution.slice() };
  }
  throw new TypeError("pose.projection.kind must be 'calibrated' or 'perspective'");
}

// The calibration must be authoritative: the projector never guesses a FOV.
export function parsePose(pose) {
  if (!pose || typeof pose !== "object") throw new TypeError("pose must be an object");
  const eye = readVec3(pose.eye, "pose.eye");
  const target = readVec3(pose.target, "pose.target");
  const upInput = readVec3(pose.up ?? [0, 1, 0], "pose.up");
  if (target.distanceToSquared(eye) < 1e-12)
    throw new Error("pose.target must differ from pose.eye");
  if (upInput.lengthSq() < 1e-12) throw new Error("pose.up must be non-zero");
  return { eye, target, up: upInput.normalize(), projection: parseProjection(pose.projection) };
}

export function poseQuaternion(pose) {
  // Accept both a raw wire pose and the parsed form returned by parsePose:
  // the parsed form already holds THREE.Vector3 fields.
  const p = pose?.eye?.isVector3 ? pose : parsePose(pose);
  const matrix = new THREE.Matrix4().lookAt(p.eye, p.target, p.up);
  return new THREE.Quaternion().setFromRotationMatrix(matrix);
}

// One unit along the optical axis is enough for orientation and keeps the
// returned pose independent of where the caller aimed.
export function poseFromCamera(camera, projection, targetDistance = 1) {
  const distance = Math.max(0.01, Number(targetDistance) || 1);
  const forward = camera.getWorldDirection(new THREE.Vector3());
  const target = camera.position.clone().addScaledVector(forward, distance);
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
  return {
    eye: camera.position.toArray(),
    target: target.toArray(),
    up: up.toArray(),
    projection: cloneProjection(projection),
  };
}

export function poseFromPositionQuaternion(position, quaternion, projection, targetDistance = 1) {
  const q = quaternion instanceof THREE.Quaternion ? quaternion : new THREE.Quaternion(...quaternion);
  const target = position.clone().addScaledVector(
    new THREE.Vector3(0, 0, -1).applyQuaternion(q),
    Math.max(0.01, targetDistance),
  );
  return {
    eye: position.toArray(),
    target: target.toArray(),
    up: new THREE.Vector3(0, 1, 0).applyQuaternion(q).toArray(),
    projection: cloneProjection(projection),
  };
}

// Matches main.js's calibrated branch exactly, including pixel-centre bounds
// [-0.5, size-0.5] and an off-centre principal point.
export function calibrationMatrix(K, resolution, near, far) {
  const [width, height] = resolution;
  return new THREE.Matrix4().makePerspective(
    ((-0.5 - K[0][2]) / K[0][0]) * near,
    ((width - 0.5 - K[0][2]) / K[0][0]) * near,
    ((K[1][2] + 0.5) / K[1][1]) * near,
    (-(height - 0.5 - K[1][2]) / K[1][1]) * near,
    near,
    far,
  );
}

export function letterboxViewport(resolution, width, height) {
  const fit = Math.min(width / resolution[0], height / resolution[1]);
  const boxWidth = Math.round(resolution[0] * fit);
  const boxHeight = Math.round(resolution[1] * fit);
  return {
    width: boxWidth,
    height: boxHeight,
    left: (width - boxWidth) / 2,
    top: (height - boxHeight) / 2,
    fit,
  };
}

export function verticalFovDegrees(projection) {
  if (projection.kind === "perspective") return projection.fovY;
  return (2 * Math.atan(projection.resolution[1] / (2 * projection.K[1][1])) * 180) / Math.PI;
}

// Gesture helpers are pure so the static test can exercise them without a canvas.
export function gestureUnitsPerPixel(projection, viewportHeight, distance) {
  const height = Math.max(1, viewportHeight);
  return (2 * Math.max(0.01, distance) * Math.tan((verticalFovDegrees(projection) * Math.PI) / 360)) / height;
}

export function panOffset(quaternion, dx, dy, unitsPerPixel) {
  const right = new THREE.Vector3(1, 0, 0).applyQuaternion(quaternion);
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(quaternion);
  return right.multiplyScalar(-dx * unitsPerPixel).addScaledVector(up, dy * unitsPerPixel);
}

// Rodrigues rotation, matching the workbench's orbit gesture.
export function rotateVectorAround(vector, axis, angle) {
  const k = axis.clone().normalize();
  const cross = new THREE.Vector3().crossVectors(k, vector);
  return vector.clone().multiplyScalar(Math.cos(angle))
    .addScaledVector(cross, Math.sin(angle))
    .addScaledVector(k, k.dot(vector) * (1 - Math.cos(angle)));
}

export function zoomFactor(dy, sensitivity = ZOOM_RATE) {
  return Math.exp(dy * sensitivity);
}

export function installStudioPort(api) {
  for (const name of [
    "getState",
    "getCamera",
    "setCamera",
    "gesture",
    "control",
    "getCanvas",
    "getCaptureViews",
  ]) {
    if (typeof api[name] !== "function") throw new TypeError(`studioPort.${name} must be a function`);
  }
  const port = Object.freeze({
    getState: () => api.getState(),
    getCamera: () => api.getCamera(),
    setCamera: (pose) => api.setCamera(pose),
    gesture: (kind, dx = 0, dy = 0) => api.gesture(kind, dx, dy),
    control: (options) => api.control(options),
    getCanvas: () => api.getCanvas(),
    getCaptureViews: () => api.getCaptureViews(),
  });
  if (typeof window !== "undefined") window.studioPort = port;
  return port;
}
