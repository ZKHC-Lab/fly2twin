import {applyMatrix3, displayRotation, Z_UP} from './points-coords.mjs';
import {defaultCamera, fitCamera, normalizePose, panCamera, poseOf, rotateCamera, zoomCamera} from './points-camera.mjs';

export const repLabels = {gaussian:'3DGS', points:'点云', plane:'有界平面片', mesh:'三角网格'};

// The first representation is the default; a single-asset comparison opens the second on B.
export function representations(asset) {
  const reps = [];
  if (asset.manifest) reps.push('gaussian');
  if (asset.points) reps.push('points');
  if (asset.surface?.patches) reps.push('plane');
  if (asset.surface?.mesh) reps.push('mesh');
  return reps;
}

// Both export cameras and query cameras use optical right/down/forward in the source world.
export function cvCamera(rotation, center, c2w, calibration) {
  const eye = applyMatrix3(rotation, center);
  const forward = applyMatrix3(rotation, c2w.map(row => row[2]));
  const up = applyMatrix3(rotation, c2w.map(row => -row[1]));
  const projection = calibration?.K && calibration.resolution
    ? {kind:'calibrated', K:calibration.K, resolution:calibration.resolution}
    : {kind:'perspective', fovY:58};
  return {eye, target:eye.map((v,i) => v + forward[i]), up, projection};
}

function queryCamera(surface, index) {
  if (!Number.isInteger(index) || index < 0 || index >= surface.queries.length)
    throw Error('queryIndex 需要有效的查询机位序号，从 0 开始');
  const {c2w} = surface.queries[index];
  return normalizePose(cvCamera(displayRotation(Z_UP), c2w.map(row => row[3]), c2w, surface));
}

// Queries are individual views, never captureViews. The tour host expects a display-space box.
export function createSurfacePort(canvas, asset, rep, renderer, onRenderError) {
  const {surface} = asset;
  const {min, max} = renderer.bounds;
  const bounds = {min, max};
  const home = () => surface.queries.length ? queryCamera(surface, 0)
    : normalizePose(fitCamera(defaultCamera(), bounds.min, bounds.max));
  let camera = home(), frameCount = 0;
  function draw() {
    try { renderer.draw(camera); }
    catch (error) { onRenderError?.(error); throw error; }
    frameCount++;
  }
  function getState() {
    return {
      ready:frameCount > 0, id:asset.id, representation:rep, units:asset.units,
      vertices:surface.vertices, faces:surface.faces, patchCount:surface.patchCount,
      queryCount:surface.queries.length, routeCount:surface.routeCount,
      bounds, camera:poseOf(camera), worldUp:[...Z_UP], displayUp:[0,1,0], device:renderer.device,
      render:{frameCount, width:canvas.width, height:canvas.height, projection:camera.projection.kind},
    };
  }
  function setCamera(pose) {
    camera = normalizePose(pose, camera.projection);
    draw();
    return poseOf(camera);
  }
  function gesture(kind, dx=0, dy=0) {
    if (kind === 'rotate') camera = rotateCamera(camera, dx, dy);
    else if (kind === 'pan') camera = panCamera(camera, dx, dy);
    else if (kind === 'zoom') camera = zoomCamera(camera, dy);
    else throw Error('gesture.kind 需要 rotate、pan 或 zoom');
    draw();
    return poseOf(camera);
  }
  function control(options) {
    if (Object.keys(options).some(key => !['reset','queryIndex'].includes(key)))
      throw Error('表面视口只支持重置视角或跳到查询机位');
    if ('reset' in options && typeof options.reset !== 'boolean') throw Error('reset 需要布尔值');
    if ('queryIndex' in options) setCamera(queryCamera(surface, options.queryIndex));
    else if (options.reset) setCamera(home());
    return getState();
  }
  draw();
  return {getState, getCamera:() => poseOf(camera), setCamera, gesture, control,
    getCanvas() { draw(); return canvas; }, draw};
}
