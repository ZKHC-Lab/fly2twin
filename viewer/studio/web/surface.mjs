import {createSurfacePort, representations} from './surface-core.mjs';
import {createSurfaceRenderer} from './surface-render.mjs';

const canvas = document.getElementById('surface-canvas');
function fail(error) {
  const box = document.getElementById('error');
  // A later webglcontextlost event must not hide the failing upload or draw operation.
  if (!box.hidden) return;
  const previous = window.studioPort?.getState();
  box.textContent = String(error.message || error);
  box.hidden = false;
  window.studioPort = {getState:() => ({...previous, ready:false, error:box.textContent})};
}

function bindGestures(port) {
  // Only local input emits studio-camera: programmatic writes must not bounce between panes.
  function gesture(...args) {
    port.gesture(...args);
    window.dispatchEvent(new Event('studio-camera'));
  }
  let drag;
  canvas.onpointerdown = e => {
    drag = {x:e.clientX, y:e.clientY, id:e.pointerId, button:e.button};
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onlostpointercapture = e => { if (drag?.id === e.pointerId) drag = null; };
  canvas.oncontextmenu = e => e.preventDefault();
  canvas.onpointermove = e => {
    if (drag?.id !== e.pointerId) return;
    gesture(drag.button === 2 || e.shiftKey ? 'pan' : 'rotate', e.clientX-drag.x, e.clientY-drag.y);
    drag.x = e.clientX;
    drag.y = e.clientY;
  };
  canvas.onwheel = e => { e.preventDefault(); gesture('zoom', 0, e.deltaY); };
}

function resize() {
  const ratio = Math.min(2, devicePixelRatio);
  const w = Math.max(1, Math.round(canvas.clientWidth * ratio));
  const h = Math.max(1, Math.round(canvas.clientHeight * ratio));
  if (canvas.width === w && canvas.height === h) return false;
  canvas.width = w;
  canvas.height = h;
  return true;
}

async function start() {
  // Accept only an asset id and a representation. URLs and calibration come from the local catalog.
  const params = new URLSearchParams(location.search), rep = params.get('representation');
  const response = await fetch('/api/catalog', {cache:'no-store'});
  if (!response.ok) throw Error('无法读取本地场景目录');
  const {assets} = await response.json();
  const asset = assets.find(a => a.id === params.get('asset'));
  if (!asset?.surface || !['plane','mesh'].includes(rep) || !representations(asset).includes(rep))
    throw Error('没有登记所选表面表示');
  canvas.addEventListener('webglcontextlost', e => fail(Error('浏览器图形上下文已丢失，请刷新页面。' + (e.statusMessage || ''))));
  resize();
  const renderer = await createSurfaceRenderer(canvas, asset.surface, rep);
  resize();
  const port = createSurfacePort(canvas, asset, rep, renderer, fail);
  const observer = new ResizeObserver(() => { if (resize()) port.draw(); });
  observer.observe(canvas);
  window.addEventListener('pagehide', () => { observer.disconnect(); renderer.dispose(); }, {once:true});
  bindGestures(port);
  window.studioPort = port;
}
start().catch(fail);
