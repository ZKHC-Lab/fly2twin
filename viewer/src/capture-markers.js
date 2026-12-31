import * as THREE from 'three';

// Picking uses CSS pixels in the actual (possibly letterboxed) canvas, not
// drawing-buffer pixels or a world-space radius that shrinks with distance.
export function pickCapture(views, camera, rect, x, y, radius = 9) {
  x -= rect.left; y -= rect.top;
  if (!rect.width || !rect.height || x < 0 || y < 0 || x > rect.width || y > rect.height) return -1;
  camera.updateMatrixWorld();
  const clip = new THREE.Vector3();
  let best = -1, closest = radius ** 2, depth = Infinity;
  for (let i = 0; i < views.length; i++) {
    clip.copy(views[i].p).project(camera);
    if (Math.abs(clip.x) > 1 || Math.abs(clip.y) > 1 || Math.abs(clip.z) > 1) continue;
    const dx = (clip.x + 1) * rect.width / 2 - x;
    const dy = (1 - clip.y) * rect.height / 2 - y;
    const d = dx * dx + dy * dy;
    // Off-centre intrinsics can round coincident projections differently.
    if (d < closest - 1e-8 || (Math.abs(d - closest) <= 1e-8 && clip.z < depth)) {
      best = i; closest = d; depth = clip.z;
    }
  }
  return best;
}

// Render in the same WebGL canvas as the model, after Spark's transparent pass.
// A single batch shows all capture centres and the projected optical axes.
export class CaptureMarkers extends THREE.Group {
  constructor(rail) {
    super();
    this.visible = false;
    this.renderOrder = 10;
    const overlay = { transparent: true, depthTest: false, depthWrite: false };
    this.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(rail.path.map(v => v.p)),
      new THREE.LineBasicMaterial({ ...overlay, color: 0x81ffe2, opacity: .85 }),
    ));
    const geometry = new THREE.BufferGeometry().setFromPoints(rail.views.map(v => v.p));
    const axes = new Float32Array(3 * rail.views.length);
    rail.views.forEach(({ q }, i) => new THREE.Vector3(0, 0, -1).applyQuaternion(q).toArray(axes, i * 3));
    geometry.setAttribute('axis', new THREE.BufferAttribute(axes, 3));
    const uniforms = {
      pixels: { value: 1 }, size: { value: new THREE.Vector2() },
      last: { value: rail.views.length - 1 }, hover: { value: -1 },
    };
    this.hover = uniforms.hover;
    const points = new THREE.Points(geometry, new THREE.ShaderMaterial({
      ...overlay, uniforms,
      vertexShader: `
        attribute vec3 axis;
        uniform float pixels;
        uniform vec2 size;
        uniform int last, hover;
        varying vec2 heading;
        varying vec3 tint;
        void main() {
          vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.);
          vec4 d = projectionMatrix * modelViewMatrix * vec4(axis, 0.);
          // Screen derivative at the camera centre. Unlike projecting a fixed
          // tip this stays correct when the tip would cross the near plane.
          vec2 v = (d.xy * p.w - p.xy * d.w) * size;
          heading = length(v) > 0.0001 ? normalize(v) : vec2(0.);
          bool hot = gl_VertexID == hover;
          bool start = gl_VertexID == 0, end = gl_VertexID == last;
          tint = hot ? vec3(1.,.84,.25) : start ? vec3(.15,1.,.32)
               : end ? vec3(1.,.22,.25) : vec3(.5,1.,.89);
          gl_Position = p;
          gl_PointSize = (hot ? 36. : start || end ? 26. : 18.) * pixels;
        }`,
      fragmentShader: `
        varying vec2 heading;
        varying vec3 tint;
        void main() {
          vec2 p = (gl_PointCoord - .5) * vec2(2., -2.);
          float tip = dot(p, heading);
          float side = abs(dot(p, vec2(-heading.y, heading.x)));
          float edge = length(p) - .45;
          if (tip > .25) edge = min(edge, side + .55 * (tip - .97));
          if (edge > .02) discard;
          gl_FragColor = vec4(mix(tint, vec3(.03,.12,.16), smoothstep(-.14,-.04,edge)), 1.);
        }`,
    }));
    points.renderOrder = 1;
    points.onBeforeRender = renderer => {
      uniforms.pixels.value = renderer.getPixelRatio();
      renderer.getSize(uniforms.size.value);
    };
    this.add(points);
  }
}
