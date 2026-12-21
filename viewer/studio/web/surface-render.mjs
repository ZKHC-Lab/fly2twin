// Both representations stay in source coordinates. Only the display camera is Y-up.
import {applyMatrix3, displayRotation, toColumnMajor, transformBounds, Z_UP} from './points-coords.mjs';
import {calibratedViewport, farFor, normalizePose, viewMatrix, viewProjection} from './points-camera.mjs';

const ROTATION = displayRotation(Z_UP);
const TO_DISPLAY = toColumnMajor(ROTATION);
// Row-major transpose of the same orthogonal matrix.
const TO_SOURCE = Array.from(TO_DISPLAY);
const MAX_BYTES = 512 * 1024 * 1024, PATCH_SIZE = 22, SURFACE_NEAR = 0.06;

async function readAsset(url) {
  const response = await fetch(url, {mode: 'same-origin', redirect: 'error'});
  if (!response.ok) throw Error(`读取表面数据失败: HTTP ${response.status}`);
  const size = Number(response.headers.get('Content-Length'));
  if (!Number.isSafeInteger(size) || size < 1 || size > MAX_BYTES) {
    await response.body?.cancel();
    throw Error('表面数据大小未知或超过 512 MiB');
  }
  const bytes = new Uint8Array(size), reader = response.body.getReader();
  let offset = 0;
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    if (offset + value.length > size) {
      await reader.cancel();
      throw Error('表面数据超过声明长度');
    }
    bytes.set(value, offset);
    offset += value.length;
  }
  if (offset !== size) throw Error('表面数据不完整');
  return bytes.buffer;
}

function boundsOf(lo, hi) {
  const {min, max} = transformBounds(ROTATION, lo, hi);
  return {
    min, max,
    center: min.map((v, i) => (v + max[i]) / 2),
    radius: Math.hypot(...min.map((v, i) => (max[i] - v) / 2)) || 0.01,
  };
}

export function parseMesh(buffer, {vertices, faces}) {
  if (buffer.byteLength > MAX_BYTES) throw Error('PLY 超过 512 MiB');
  const prefix = new TextDecoder('latin1').decode(new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 65536)));
  const end = /^end_header[ \t]*\r?\n/m.exec(prefix);
  if (!end) throw Error('PLY 头部不完整或超过 65536 字节');
  const lines = prefix.slice(0, end.index).split(/\r?\n/).map(line => line.trim().replace(/[ \t]+/g, ' '))
    .filter(line => line && !/^(comment|obj_info)( |$)/.test(line));
  const rgb = lines.length === 11;
  if (!Number.isSafeInteger(vertices) || vertices < 3 || !Number.isSafeInteger(faces) || faces < 1 ||
      (!rgb && lines.length !== 8) || lines[0] !== 'ply' || lines[1] !== 'format binary_little_endian 1.0' ||
      lines[2] !== `element vertex ${vertices}` || lines.at(-2) !== `element face ${faces}` ||
      !['x', 'y', 'z'].every((key, i) => lines[i + 3].replace('float32 ', 'float ') === `property float ${key}`) ||
      (rgb && !['red', 'green', 'blue'].every((key, i) => lines[i + 6].replace('uint8 ', 'uchar ') === `property uchar ${key}`)) ||
      !/^property list (uchar|uint8) (u?int|u?int32) (vertex_indices|vertex_index)$/.test(lines.at(-1)))
    throw Error('PLY 需要小端 float XYZ、可选 uchar RGB 和三角面，数量须与目录一致');
  let offset = end.index + end[0].length;
  if (offset + vertices * (rgb ? 15 : 12) + faces * 13 !== buffer.byteLength) throw Error('PLY 记录长度不符');

  const view = new DataView(buffer), positions = new Float32Array(vertices * 3);
  const colors = rgb ? new Uint8Array(vertices * 3) : null, indices = new Uint32Array(faces * 3);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < vertices * 3; i += 3) {
    for (let j = 0; j < 3; j++, offset += 4) {
      const v = view.getFloat32(offset, true);
      if (!Number.isFinite(v)) throw Error('PLY 包含非有限坐标');
      positions[i + j] = v;
      lo[j] = Math.min(lo[j], v); hi[j] = Math.max(hi[j], v);
    }
    if (colors) for (let j = 0; j < 3; j++) colors[i + j] = view.getUint8(offset++);
  }
  for (let i = 0; i < indices.length; i += 3) {
    if (view.getUint8(offset++) !== 3) throw Error('PLY 只支持三角面');
    for (let j = 0; j < 3; j++, offset += 4) {
      const id = view.getUint32(offset, true); // Negative int32 indices also fail this bound.
      if (id >= vertices) throw Error('PLY 三角面顶点索引越界');
      indices[i + j] = id;
    }
  }
  return {positions, colors, indices, bounds: boundsOf(lo, hi)};
}

// Parse only the three fields of a numeric NumPy array, never Python expressions or objects.
function patchOffset(buffer, count) {
  if (buffer.byteLength < 12 || buffer.byteLength > MAX_BYTES || !Number.isSafeInteger(count) || count < 1)
    throw Error('NPY 长度或平面片数量无效');
  const view = new DataView(buffer), version = view.getUint8(6);
  if (view.getUint32(0) !== 0x934e554d || view.getUint16(4) !== 0x5059 || version < 1 || version > 3 || view.getUint8(7))
    throw Error('需要 NPY v1.0、2.0 或 3.0');
  const start = version === 1 ? 10 : 12;
  const length = version === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const offset = start + length;
  if (!length || length > 4096 || offset % 4 || offset + count * PATCH_SIZE * 4 !== buffer.byteLength ||
      view.getUint8(offset - 1) !== 10) throw Error('NPY 头或记录长度不符');
  const header = new TextDecoder('ascii').decode(new Uint8Array(buffer, start, length)).trim();
  const fields = new Map();
  const item = /\s*(['"])(descr|fortran_order|shape)\1\s*:\s*('<f4'|"<f4"|False|\(\s*\d+\s*,\s*22\s*,?\s*\))\s*(?:,|(?=\}))/y;
  let pos = 1;
  while (fields.size < 3) {
    item.lastIndex = pos;
    const match = item.exec(header);
    if (!match || fields.has(match[2])) throw Error('NPY 需要 C 顺序的 <f4 N×22 数组');
    fields.set(match[2], match[3].replace(/\s/g, ''));
    pos = item.lastIndex;
  }
  if (header[0] !== '{' || header.slice(pos).trim() !== '}' || !["'<f4'", '"<f4"'].includes(fields.get('descr')) ||
      fields.get('fortran_order') !== 'False' || ![`(${count},22)`, `(${count},22,)`].includes(fields.get('shape')))
    throw Error('NPY 格式或平面片数量不符');
  return offset;
}

export function parsePatches(buffer, count) {
  const offset = patchOffset(buffer, count);
  const data = new Float32Array(buffer, offset);
  if (!new Uint8Array(new Uint16Array([1]).buffer)[0]) {
    const view = new DataView(buffer, offset);
    for (let i = 0; i < data.length; i++) data[i] = view.getFloat32(i * 4, true);
  }
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const centers = new Float32Array(3 * count);
  for (let i = 0, p = 0; i < count; i++, p += PATCH_SIZE) {
    for (let j = 0; j < PATCH_SIZE; j++) if (!Number.isFinite(data[p + j])) throw Error('平面片包含非有限数');
    // The extrema of p + u*a + v*b on the unit disk are p_j ± hypot(a_j,b_j).
    for (let j = 0; j < 3; j++) {
      const c = data[p + j], r = Math.hypot(data[p + 3 + j], data[p + 6 + j]);
      centers[3 * i + j] = c;
      lo[j] = Math.min(lo[j], c - r); hi[j] = Math.max(hi[j], c + r);
    }
  }
  return {data, centers, bounds: boundsOf(lo, hi)};
}

// Two stable radix passes on the high 26 bits of positive FP32 centre depth.
// Reverse the entire order (including equal-depth ids) for back-to-front source-over.
export function patchSorter(centers) {
  const n = centers.length / 3, depth = new Float32Array(n), bits = new Uint32Array(depth.buffer);
  const scratch = new Uint32Array(n), ids = new Uint32Array(n);
  const low = new Uint32Array(8192), high = new Uint32Array(8192);
  return camera => {
    const view = viewMatrix(camera);
    const [x, y, z] = applyMatrix3(TO_SOURCE, [-view[2], -view[6], -view[10]]);
    low.fill(0); high.fill(0);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      depth[i] = Math.max(SURFACE_NEAR, centers[j] * x + centers[j + 1] * y + centers[j + 2] * z - view[14]);
      low[(bits[i] >>> 6) & 8191]++; high[bits[i] >>> 19]++;
    }
    for (let i = 1; i < low.length; i++) { low[i] += low[i - 1]; high[i] += high[i - 1]; }
    for (let i = n - 1; i >= 0; i--) scratch[--low[(bits[i] >>> 6) & 8191]] = i;
    for (let i = n - 1; i >= 0; i--) {
      const id = scratch[i];
      ids[n - 1 - (--high[bits[id] >>> 19])] = id;
    }
    return ids;
  };
}

export function surfaceView(camera, width, height, bounds) {
  const viewport = camera.projection.kind === 'calibrated'
    ? calibratedViewport(width, height, camera.projection.resolution) : {x: 0, y: 0, w: width, h: height};
  const far = Math.max(farFor(camera), Math.hypot(...camera.eye.map((v, i) => v - bounds.center[i])) + bounds.radius * 2);
  const matrix = viewProjection(camera, viewport.w, viewport.h, SURFACE_NEAR, far);
  return {viewport, matrix, eye: applyMatrix3(TO_SOURCE, camera.eye)};
}

const VERTEX = `#version 300 es
uniform mat3 display;
uniform mat4 viewProj;
`;
const MESH_VERTEX = VERTEX + `
layout(location=0) in vec3 position;
layout(location=1) in vec3 rgb;
out vec3 world;
out vec3 color;
void main() {
  world = display * position;
  color = rgb;
  gl_Position = viewProj * vec4(world, 1.0);
}`;
const MESH_FRAGMENT = `#version 300 es
precision highp float;
in vec3 world;
in vec3 color;
uniform bool hasRGB;
out vec4 pixel;
void main() {
  // Derivatives give a flat per-triangle normal. Both sides use the same world-space light.
  vec3 n = normalize(cross(dFdx(world), dFdy(world)));
  float light = 0.44 + 0.52 * abs(dot(n, normalize(vec3(-0.5, 0.85, 0.38))));
  pixel = vec4(hasRGB ? color : vec3(0.90, 0.94, 0.98) * light, 1.0);
}`;

const PATCH_VERTEX = VERTEX + `
layout(location=0) in vec2 corner;
layout(location=1) in uint id;
uniform highp sampler2D patches;
uniform int perRow;
uniform vec3 eye;
out vec2 uv;
flat out vec4 color;
void main() {
  ivec2 t = ivec2((int(id) % perRow) * 6, int(id) / perRow);
  vec4 p = texelFetch(patches, t, 0);
  vec4 a = texelFetchOffset(patches, t, 0, ivec2(1,0));
  vec4 b = texelFetchOffset(patches, t, 0, ivec2(2,0));
  vec4 dx = texelFetchOffset(patches, t, 0, ivec2(3,0));
  vec3 dy = texelFetchOffset(patches, t, 0, ivec2(4,0)).xyz;
  vec3 dz = texelFetchOffset(patches, t, 0, ivec2(5,0)).xyz;
  vec3 d = p.xyz - eye;
  d *= inversesqrt(max(dot(d,d), 1e-12));
  color = vec4(vec3(a.w,b.w,dx.w) + dx.xyz*d.x + dy*d.y + dz*d.z, p.w);
  // Do not divide by w or clip by the centre: GL clips the quad and interpolates
  // its local coordinates perspective-correctly, including near-plane crossings.
  uv = corner;
  gl_Position = viewProj * vec4(display * (p.xyz + uv.x*a.xyz + uv.y*b.xyz), 1.0);
}`;
const PATCH_FRAGMENT = `#version 300 es
precision highp float;
in vec2 uv;
flat in vec4 color;
out vec4 pixel;
void main() {
  float r = 1.0 - dot(uv, uv);
  if (r <= 0.0) discard;
  float alpha = color.a * r * r;
  pixel = vec4(color.rgb * alpha, alpha);
}`;

function checkGL(gl, stage) {
  const code = gl.getError();
  if (code !== gl.NO_ERROR) throw Error(`${stage}失败 (WebGL 0x${code.toString(16)})`);
}

function link(gl, vertex, fragment) {
  const program = gl.createProgram();
  try {
    for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(`着色器编译失败: ${gl.getShaderInfoLog(shader)}`);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(`着色器链接失败: ${gl.getProgramInfoLog(program)}`);
    gl.useProgram(program);
    return program;
  } catch (error) {
    gl.deleteProgram(program);
    throw error;
  }
}

function meshPass(gl, uniform, buffer, {positions, colors, indices}) {
  buffer(gl.ARRAY_BUFFER, positions);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  if (colors) {
    buffer(gl.ARRAY_BUFFER, colors);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  }
  gl.uniform1i(uniform('hasRGB'), Number(!!colors));
  buffer(gl.ELEMENT_ARRAY_BUFFER, indices);
  gl.enable(gl.DEPTH_TEST);
  const count = indices.length;
  return () => {
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_INT, 0);
  };
}

// Six RGBA texels per patch. Each xyz stores a vector (p,a,b,dx,dy,dz);
// the first four w channels store opacity and constant RGB. Stage only 64 rows.
function uploadPatches(gl, data) {
  const max = gl.getParameter(gl.MAX_TEXTURE_SIZE), count = data.length / PATCH_SIZE;
  const perRow = Math.min(count, 1024, Math.floor(max / 6)), rows = Math.ceil(count / perRow);
  if (rows > max) throw Error('平面片数量超过当前显卡的纹理容量');
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, perRow * 6, rows);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  const stage = new Float32Array(perRow * 24 * Math.min(64, rows));
  for (let y = 0; y < rows; y += 64) {
    const size = Math.min(64 * perRow, count - y * perRow);
    for (let i = 0, p = y * perRow * PATCH_SIZE; i < size; i++, p += PATCH_SIZE) {
      const q = i * 24;
      for (let k = 0; k < 3; k++) {
        stage[q + k] = data[p + k]; stage[q + 4 + k] = data[p + 3 + k]; stage[q + 8 + k] = data[p + 6 + k];
        stage[q + 12 + k] = data[p + 13 + k]; stage[q + 16 + k] = data[p + 16 + k]; stage[q + 20 + k] = data[p + 19 + k];
        stage[q + 7 + 4 * k] = data[p + 10 + k];
      }
      stage[q + 3] = Math.min(0.9995, 1 / (1 + Math.exp(-data[p + 9])));
    }
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, y, perRow * 6, Math.min(64, rows - y), gl.RGBA, gl.FLOAT, stage);
  }
  return perRow;
}

function planePass(gl, uniform, buffer, {data, centers}, cleanup, device) {
  // Directional colors may be negative or >1. Only clamp once, on the final blit.
  const float = gl.getExtension('EXT_color_buffer_float');
  if (!float && !gl.getExtension('EXT_color_buffer_half_float')) throw Error('平面片需要 WebGL2 浮点颜色缓冲扩展');
  const format = float && gl.getExtension('EXT_float_blend') ? gl.RGBA32F : gl.RGBA16F;
  device.precision = format === gl.RGBA32F ? 'RGBA32F' : 'RGBA16F';
  const texture = gl.createTexture(), fbo = gl.createFramebuffer(), target = gl.createRenderbuffer();
  cleanup.push(() => { gl.deleteTexture(texture); gl.deleteFramebuffer(fbo); gl.deleteRenderbuffer(target); });
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.uniform1i(uniform('patches'), 0);
  gl.uniform1i(uniform('perRow'), uploadPatches(gl, data));
  checkGL(gl, '平面片纹理上传');
  const eyeUniform = uniform('eye'), sort = patchSorter(centers);
  buffer(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]));
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(0);
  buffer(gl.ARRAY_BUFFER, centers.length / 3 * 4, gl.DYNAMIC_DRAW);
  gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribDivisor(1, 1);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.bindRenderbuffer(gl.RENDERBUFFER, target);
  let width = 0, height = 0;
  return (camera, eye) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const resize = width !== gl.drawingBufferWidth || height !== gl.drawingBufferHeight;
    if (resize) {
      width = gl.drawingBufferWidth; height = gl.drawingBufferHeight;
      gl.renderbufferStorage(gl.RENDERBUFFER, format, width, height);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, target);
      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      if (status !== gl.FRAMEBUFFER_COMPLETE) throw Error(`无法分配平面片颜色缓冲 (${device.precision}, 0x${status.toString(16)})`);
    }
    const ids = sort(camera);
    gl.uniform3fv(eyeUniform, eye);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, ids);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, ids.length);
    if (resize) checkGL(gl, '平面片实例化绘制');
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
    gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    if (resize) checkGL(gl, '平面片写入画布');
  };
}

export async function createSurfaceRenderer(canvas, surface, rep) {
  if (rep !== 'plane' && rep !== 'mesh') throw Error('未知的表面表示');
  const plane = rep === 'plane', url = plane ? surface.patches : surface.mesh;
  if (!url || surface.upAxis !== 'z') throw Error('缺少表面数据或坐标轴不符');
  const asset = plane ? parsePatches(await readAsset(url), surface.patchCount) : parseMesh(await readAsset(url), surface);
  const gl = canvas.getContext('webgl2', {alpha: false, antialias: false, depth: !plane, preserveDrawingBuffer: true});
  if (!gl) throw Error('表面渲染需要 WebGL2');
  const cleanup = [];
  function dispose() {
    while (cleanup.length) cleanup.pop()();
  }
  function buffer(target, data, usage = gl.STATIC_DRAW) {
    const handle = gl.createBuffer();
    cleanup.push(() => gl.deleteBuffer(handle));
    gl.bindBuffer(target, handle);
    gl.bufferData(target, data, usage);
  }
  try {
    const program = plane ? link(gl, PATCH_VERTEX, PATCH_FRAGMENT) : link(gl, MESH_VERTEX, MESH_FRAGMENT);
    cleanup.push(() => { gl.useProgram(null); gl.deleteProgram(program); });
    const uniform = name => gl.getUniformLocation(program, name);
    const viewUniform = uniform('viewProj'), bounds = asset.bounds;
    gl.uniformMatrix3fv(uniform('display'), false, TO_DISPLAY);
    gl.clearColor(0, 0, 0, 1);
    const debug = gl.getExtension('WEBGL_debug_renderer_info');
    const device = {
      webgl: gl.getParameter(gl.VERSION),
      vendor: gl.getParameter(debug ? debug.UNMASKED_VENDOR_WEBGL : gl.VENDOR),
      renderer: gl.getParameter(debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER),
      maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE),
    };
    const render = plane ? planePass(gl, uniform, buffer, asset, cleanup, device) : meshPass(gl, uniform, buffer, asset);
    checkGL(gl, '表面数据上传');
    let firstDraw = true;
    function draw(pose) {
      if (!cleanup.length || gl.isContextLost()) throw Error('表面渲染上下文已释放或丢失');
      const camera = normalizePose(pose);
      const {viewport, matrix, eye} = surfaceView(camera, gl.drawingBufferWidth, gl.drawingBufferHeight, bounds);
      gl.viewport(viewport.x, viewport.y, viewport.w, viewport.h);
      gl.uniformMatrix4fv(viewUniform, false, matrix);
      render(camera, eye);
      if (firstDraw && !plane) checkGL(gl, '三角网格绘制');
      firstDraw = false;
    }
    return {draw, bounds, device, dispose};
  } catch (error) {
    dispose();
    throw error;
  }
}
