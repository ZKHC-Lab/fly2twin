import test from 'node:test';
import assert from 'node:assert/strict';
import {readHeader, inspectChunk, streamRecords} from '../web/ply-core.mjs';
import {SceneCache} from '../web/scene-cache.mjs';

const header = n => Buffer.from(`ply\nformat binary_little_endian 1.0\nelement vertex ${n}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar window_id\nend_header\n`);
const records = Buffer.alloc(16 * 9);
for (let i = 0; i < 9; i++) {
  records.writeFloatLE(i - 4.25, i * 16); records.writeFloatLE(i === 0 ? -0 : i * .5, i * 16 + 4);
  records.writeFloatLE(100 - i, i * 16 + 8);
  records.set([i, 255 - i, 128, [12,12,13,13,13,15,15,14,14][i]], i * 16 + 12);
}
async function* fragment(data) { let i = 0; const sizes = [1, 3, 27, 5, 67]; while (i < data.length) { const n = sizes[i % sizes.length]; yield data.subarray(i, i + n); i += n; } }
test('split headers and records survive transferable buffers byte for byte', async () => {
  const output = [], wins = {};
  const n = await streamRecords(fragment(Buffer.concat([header(9), records])), 9, async (stage, length) => {
    const transferred = structuredClone(stage.buffer, {transfer: [stage.buffer]});
    assert.equal(stage.byteLength, 0);
    const bytes = new Uint8Array(transferred, 0, length), copy = Buffer.from(bytes);
    output.push(copy);
    const meta = inspectChunk(bytes, true);
    for (const r of meta.ranges) wins[r.w] = (wins[r.w] || 0) + r.count;
    return structuredClone(transferred, {transfer: [transferred]});
  }, 4);
  assert.equal(n, 9); assert.deepEqual(Buffer.concat(output), records);
  assert.deepEqual(wins, {12:2,13:3,14:2,15:2});
});
test('bounds use the same axes and non-finite positions are rejected', () => {
  const bytes = new Uint8Array(records);
  assert.deepEqual(inspectChunk(bytes, true).lo, [-4.25, 92, -4]);
  assert.deepEqual(inspectChunk(bytes, true).hi, [3.75, 100, 0]);
  assert.deepEqual(inspectChunk(bytes, false).hi, [3.75, 4, 100]);
  new DataView(bytes.buffer).setFloat32(0, NaN, true);
  assert.throws(() => inspectChunk(bytes, true), /非有限/);
});
test('bad formats, truncated data and extra vertices fail explicitly', async () => {
  const consume = async stage => stage.buffer;
  assert.throws(() => readHeader(Buffer.from(header(9).toString().replace('float x','double x'))));
  await assert.rejects(streamRecords(fragment(Buffer.concat([header(9),records.subarray(0,-1)])),9,consume), /不完整/);
  await assert.rejects(streamRecords(fragment(Buffer.concat([header(9),records,records.subarray(0,16)])),9,consume), /超出/);
  await assert.rejects(streamRecords(fragment(Buffer.concat([header(9),records.subarray(0,-16)])),9,consume), /不一致/);
});
test('cache ownership, bounded eviction, revision invalidation and disabled cache', () => {
  const freed = [], cache = new SceneCache(6, scene => freed.push(scene.key));
  const a = {key:'a1',id:'a',revision:'1',bytes:5}, b = {key:'b1',id:'b',revision:'1',bytes:5};
  cache.put(a); const hit = cache.take('a1'); cache.put(b);
  assert.equal(hit,a); assert.deepEqual(freed,[]); assert.equal(cache.bytes,5);
  cache.put(a); assert.deepEqual(freed,['b1']);
  cache.invalidate('a','2'); assert.deepEqual(freed,['b1','a1']);assert.equal(cache.bytes,0);
  cache.limit=0; cache.put(b); assert.equal(cache.bytes,0); assert.equal(cache.entries.size,0);
});
