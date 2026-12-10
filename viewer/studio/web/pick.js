// One explicit click performs one ID pass into a tiny framebuffer. No CPU point copy.
// The same display rotation matrix as the visible shader is used, so picking cannot drift
// when the source is not canonical Z-up. `viewport` is the letterboxed GL viewport in
// drawing-buffer pixels; the default is the whole canvas.
export function createPicker(gl, positionLocation) {
  const vertex = `#version 300 es
layout(location=${positionLocation}) in vec3 position;
uniform mat4 mvp;uniform float pointSize;uniform mat3 displayRotation;uniform uint pointBase;
flat out highp uint id;
void main(){vec3 p=displayRotation*position;gl_Position=mvp*vec4(p,1.0);gl_PointSize=pointSize;id=pointBase+uint(gl_VertexID)+1u;}`;
  const fragment = `#version 300 es
precision highp float;precision highp int;flat in highp uint id;out vec4 result;
void main(){if(length(gl_PointCoord-vec2(.5))>.5)discard;result=vec4(float(id&255u),float((id>>8u)&255u),float((id>>16u)&255u),float((id>>24u)&255u))/255.;}`;
  const program = gl.createProgram();
  for (const [type, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const s = gl.createShader(type); gl.shaderSource(s, code); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s)); gl.attachShader(program, s); gl.deleteShader(s);
  }
  gl.linkProgram(program); if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  const loc = Object.fromEntries(['mvp', 'pointSize', 'displayRotation', 'pointBase'].map(k => [k, gl.getUniformLocation(program, k)]));
  const size = 9, fbo = gl.createFramebuffer(), texture = gl.createTexture(), depth = gl.createRenderbuffer();
  gl.bindTexture(gl.TEXTURE_2D, texture); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.bindRenderbuffer(gl.RENDERBUFFER, depth); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, size, size);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw Error('来源点选缓冲区不可用');
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  const pixels = new Uint8Array(size * size * 4);
  return ({plan, matrix, rotation, pointSize, x, y, width, height, viewport}) => {
    const vp = viewport ?? {x: 0, y: 0, w: width, h: height};
    const originX = Math.floor(x) - 4, originY = Math.floor(y) - 4, wasDither = gl.isEnabled(gl.DITHER);
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(vp.x - originX, vp.y - originY, vp.w, vp.h);
      gl.disable(gl.DITHER); gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(program); gl.uniformMatrix4fv(loc.mvp, false, matrix); gl.uniform1f(loc.pointSize, pointSize);
      gl.uniformMatrix3fv(loc.displayRotation, false, rotation);
      let boundVao = null;
      for (const p of plan) {
        if (p.group.pointStart + p.first + p.count >= 4294967295) throw Error('当前点选支持少于 2^32 个载入点');
        // Shared per-chunk VBO: gl_VertexID already includes the chunk offset, so the
        // base is the chunk's first loaded index rather than the range's pointStart.
        if (p.group.vao !== boundVao) { gl.bindVertexArray(p.group.vao); boundVao = p.group.vao; }
        gl.uniform1ui(loc.pointBase, p.group.pointStart - (p.group.offset ?? 0));
        gl.drawArrays(gl.POINTS, (p.group.offset ?? 0) + p.first, p.count);
      }
      gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      let best = null, distance = Infinity;
      for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
        const px = originX + i, py = originY + j;
        if (px < vp.x || px >= vp.x + vp.w || py < vp.y || py >= vp.y + vp.h) continue;
        const off = (j * size + i) * 4, id = pixels[off] + pixels[off + 1] * 256 + pixels[off + 2] * 65536 + pixels[off + 3] * 16777216, d = (i - 4) ** 2 + (j - 4) ** 2;
        if (id && d < distance) { best = id - 1; distance = d; }
      }
      return best;
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.bindVertexArray(null); gl.viewport(0, 0, width, height); if (wasDither) gl.enable(gl.DITHER);
    }
  };
}
