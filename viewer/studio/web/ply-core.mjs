// Keep all packed bytes and their original order, including duplicate points.
import {rotationKind} from './points-coords.mjs';
export function readHeader(bytes) {
  const text = new TextDecoder('ascii').decode(bytes), end = text.match(/end_header\r?\n/);
  if (!end) return null;
  const lines = text.slice(0, end.index).trim().split(/\r?\n/);
  const wanted = ['property float x', 'property float y', 'property float z',
    'property uchar red', 'property uchar green', 'property uchar blue', 'property uchar window_id'];
  if (lines[0] !== 'ply' || !lines.includes('format binary_little_endian 1.0') ||
      JSON.stringify(lines.filter(s => s.startsWith('property '))) !== JSON.stringify(wanted))
    throw Error('需要二进制小端 XYZ/RGB/window_id PLY');
  const elements = lines.filter(s => s.startsWith('element ')), count = Number(elements[0]?.split(' ')[2]);
  if (elements.length !== 1 || !elements[0].startsWith('element vertex ') || !Number.isSafeInteger(count) || count < 1)
    throw Error('PLY 顶点数或元素无效');
  return {count, bytes: end.index + end[0].length};
}

export function inspectChunk(bytes, transform) {
  if (bytes.byteLength % 16) throw Error('PLY 点记录不完整');
  const count = bytes.byteLength / 16, floats = new Float32Array(bytes.buffer, bytes.byteOffset, count * 4);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], ranges = [];
  // true / false are the old mapCoordinates values. An array is the display rotation matrix
  // from points-coords.mjs; bounds are reported in the same Y-up display frame as the shader.
  const kind = rotationKind(transform), m = kind === 2 ? transform : null;
  let start = 0, window = bytes[15];
  for (let i = 0; i < count; i++) {
    const w = bytes[i * 16 + 15];
    if (w !== window) { ranges.push({start, count: i - start, w: window}); start = i; window = w; }
    let x, y, z;
    if (kind === 0) { x = floats[i * 4]; y = floats[i * 4 + 1]; z = floats[i * 4 + 2]; }
    else if (kind === 1) { x = floats[i * 4]; y = floats[i * 4 + 2]; z = -floats[i * 4 + 1]; }
    else {
      const rawX = floats[i * 4], rawY = floats[i * 4 + 1], rawZ = floats[i * 4 + 2];
      x = m[0] * rawX + m[1] * rawY + m[2] * rawZ;
      y = m[3] * rawX + m[4] * rawY + m[5] * rawZ;
      z = m[6] * rawX + m[7] * rawY + m[8] * rawZ;
    }
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) throw Error('PLY 包含非有限坐标');
    lo[0] = Math.min(lo[0], x); lo[1] = Math.min(lo[1], y); lo[2] = Math.min(lo[2], z);
    hi[0] = Math.max(hi[0], x); hi[1] = Math.max(hi[1], y); hi[2] = Math.max(hi[2], z);
  }
  if (count) ranges.push({start, count: count - start, w: window});
  return {count, lo, hi, ranges};
}

export async function streamRecords(chunks, expected, consume, chunkPoints = 1048576) {
  const capacity = chunkPoints * 16;
  let stage = new Uint8Array(capacity), used = 0, loaded = 0, header = null, head = new Uint8Array(0);
  async function flush() {
    const length = used;
    if (length % 16 || loaded + length / 16 > expected) throw Error('PLY 点记录数量超出目录');
    // A worker transfers this buffer, then receives it back after the GPU upload.
    const recycled = await consume(stage, length);
    loaded += length / 16; stage = new Uint8Array(recycled || new ArrayBuffer(capacity)); used = 0;
  }
  for await (let chunk of chunks) {
    if (!header) {
      const joined = new Uint8Array(head.length + chunk.length); joined.set(head); joined.set(chunk, head.length);
      header = readHeader(joined.subarray(0, 65536));
      if (!header) { if (joined.length >= 65536) throw Error('PLY 头部超过支持范围'); head = joined; continue; }
      if (header.count !== expected) throw Error('PLY 点数与目录不一致');
      chunk = joined.subarray(header.bytes); head = null;
    }
    for (let offset = 0; offset < chunk.length;) {
      const take = Math.min(capacity - used, chunk.length - offset);
      stage.set(chunk.subarray(offset, offset + take), used); used += take; offset += take;
      if (used === capacity) await flush();
    }
  }
  if (!header || used % 16) throw Error('PLY 文件不完整');
  if (used) await flush();
  if (loaded !== expected) throw Error(`PLY 读取点数不一致：${loaded}/${expected}`);
  return loaded;
}
