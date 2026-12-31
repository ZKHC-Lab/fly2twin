// All inputs are in the shared display frame (+Y up). The overview is a
// navigation aid, not a captured image or a measurement of visible surfaces.
export function overviewCamera(bounds, views, aspect) {
  const lo = bounds ? [...bounds.min] : [Infinity, Infinity, Infinity];
  const hi = bounds ? [...bounds.max] : [-Infinity, -Infinity, -Infinity];
  for (const {eye} of views) {
    for (let j = 0; j < 3; j++) {
      lo[j] = Math.min(lo[j], eye[j]);
      hi[j] = Math.max(hi[j], eye[j]);
    }
  }
  if (![...lo, ...hi, aspect].every(Number.isFinite) || aspect <= 0) throw Error('尚无可用的场景范围');
  const target = lo.map((x, i) => (x + hi[i]) / 2);
  const half = hi.map((x, i) => (x - lo[i]) / 2);
  // Put the longer horizontal extent along the wider screen dimension.
  const alongX = (half[0] > half[2]) === (aspect >= 1);
  const tilt = Math.PI / 5;
  const a = Math.sin(tilt), b = Math.cos(tilt);
  const [wide, deep] = alongX ? [half[0], half[2]] : [half[2], half[0]];
  const radius = Math.max(wide / aspect, deep * b + half[1] * a, .1);
  const distance = half[1] * b + deep * a + 1.12 * radius / Math.tan(29 * Math.PI / 180);
  const back = alongX ? [0, b, a] : [a, b, 0];
  return {eye: target.map((x, i) => x + back[i] * distance), target,
    up: alongX ? [0, a, -b] : [-b, a, 0], projection: {kind:'perspective', fovY:58}};
}

const dot = (u,v) => u[0]*v[0] + u[1]*v[1] + u[2]*v[2];
const unit = v => {const n = Math.hypot(...v); return v.map(x => x / n);};
const cross = (u,v) => [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]];
function axes(view) {
  const forward = unit(view.target.map((x,i) => x-view.eye[i]));
  const right = unit(cross(forward,view.up));
  return [forward, right, cross(right,forward)];
}
const basis = new WeakMap();
function angle(a, view) {
  if (!basis.has(view)) basis.set(view, axes(view));
  const b = basis.get(view);
  const cos = (dot(a[0],b[0]) + dot(a[1],b[1]) + dot(a[2],b[2]) - 1) / 2;
  return Math.acos(Math.max(-1, Math.min(1,cos))) * 180 / Math.PI;
}

// A close centre and a matching rotation must belong to the SAME camera.
export function captureStatus(camera, views, limits) {
  if (!camera || !views.length) return null;
  const a = axes(camera);
  let index = -1, distance = Infinity, within = limits ? false : null;
  for (let i = 0; i < views.length; i++) {
    const x = camera.eye, y = views[i].eye;
    const d = Math.hypot(x[0]-y[0], x[1]-y[1], x[2]-y[2]);
    if (d < distance || (d === distance && angle(a,views[i]) < angle(a,views[index]))) {
      index = i; distance = d;
    }
    if (limits && !within && d <= limits.distance + 1e-9 && angle(a,views[i]) <= limits.angle + 1e-6) within = true;
  }
  return {index, distance, angle:angle(a,views[index]), within, frame:views[index].frame_id};
}
