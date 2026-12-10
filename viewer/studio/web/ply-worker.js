import {inspectChunk, streamRecords} from './ply-core.mjs';
let returnBuffer;
self.onmessage = event => {
  if (event.data.type === 'ack') {
    const resolve = returnBuffer; returnBuffer = null; resolve?.(event.data.buffer);
  } else if (event.data.type === 'load') {
    load(event.data).catch(error => self.postMessage({type: 'error', message: error.message}));
  }
};
async function load({url, expected, revision, rotation, mapCoordinates}) {
  // `rotation` is the Y-up display matrix; true/false keep the old mapCoordinates protocol.
  const transform = rotation ?? (mapCoordinates === false ? false : true);
  const response = await fetch(url, {cache: 'no-store'});
  if (!response.ok) throw Error('文件读取失败 ' + response.status);
  if (response.headers.get('X-Pointcloud-Revision') !== revision) throw Error('源文件已变化，请重新选择结果');
  const reader = response.body.getReader();
  async function* chunks() {
    try { while (true) { const {done, value} = await reader.read(); if (done) break; yield value; } }
    finally { await reader.cancel().catch(() => {}); reader.releaseLock(); }
  }
  let scanMs = 0;
  const count = await streamRecords(chunks(), expected, async (stage, length) => {
    const start = performance.now(), meta = inspectChunk(stage.subarray(0, length), transform);
    scanMs += performance.now() - start;
    const ack = new Promise(resolve => { returnBuffer = resolve; });
    self.postMessage({type: 'chunk', buffer: stage.buffer, length, ...meta}, [stage.buffer]);
    return await ack;
  });
  self.postMessage({type: 'done', count, scanMs});
}
