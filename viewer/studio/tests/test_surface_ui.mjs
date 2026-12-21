import assert from 'node:assert/strict';
import test from 'node:test';
import {createSurfacePort, representations} from '../web/surface-core.mjs';
import {projectPoint} from '../web/points-camera.mjs';

const K = [[920,0,650],[0,890,355],[0,0,1]], resolution = [1280,720];
const query = (frame,x) => ({frame, c2w:[[1,0,0,x],[0,0,1,2],[0,-1,0,3],[0,0,0,1]]});
const asset = {id:'sample', title:'测试表面', units:'m', frame:'local', surface:{
  mesh:'/mesh.ply', patches:'/patches.npy', vertices:9, faces:3, patchCount:17,
  K, resolution, queries:[query(6,1),query(403,5)], routeCount:1, upAxis:'z',
}};
const mesh = {id:'ply', units:'unknown', surface:{...asset.surface,
  patches:null, patchCount:0, K:null, resolution:null, queries:[], routeCount:0}};

function viewport(rep, input=asset) {
  const canvas = {width:640, height:480, getBoundingClientRect:rect};
  const renderer = {
    bounds:{center:[1,3,-2], radius:5, min:[-2,-1,-2], max:[4,7,-2]},
    draw(camera) { canvas.rendered = structuredClone(camera); },
  };
  return createSurfacePort(canvas, input, rep, renderer);
}

test('渲染失败时上报具体操作，且不把失败的画面当作可截图帧', () => {
  const errors = [];
  const renderer = {bounds:{min:[0,0,0],max:[1,1,1]},draw(){}};
  const port = createSurfacePort({}, asset, 'plane', renderer, e=>errors.push(e.message));
  renderer.draw = () => { throw Error('平面片写入画布失败'); };
  assert.throws(() => port.getCanvas(), /平面片写入画布失败/);
  assert.deepEqual(errors,['平面片写入画布失败']);
  assert.equal(port.getState().render.frameCount,1);
});

test('表示顺序决定双栏默认值；独立网格没有平面片；旧导出顺序不变', () => {
  assert.deepEqual(representations(asset), ['plane','mesh']);
  assert.deepEqual(representations(mesh), ['mesh']);
  assert.deepEqual(representations({manifest:'scene',points:'cloud'}), ['gaussian','points']);
  assert.deepEqual(representations({points:'cloud'}), ['points']);
});

test('查询机位从 OpenCV Z-up 转至显示坐标，保留主点与画幅；单独网格按范围重置', () => {
  const port = viewport('plane'), home = port.getCamera();
  assert.deepEqual(home.eye, [1,3,-2]);
  assert.deepEqual(home.target, [1,3,-3]);
  assert.deepEqual(home.projection, {kind:'calibrated', K, resolution});
  const [x,y] = projectPoint(home, home.target, ...resolution);
  assert.ok(Math.abs((x+1)*640-650.5)<1e-4);
  assert.ok(Math.abs((1-y)*360-355.5)<1e-4);
  for (const queryIndex of [-1,2,0.5,'1',null]) assert.throws(() => port.control({queryIndex}), /queryIndex/);
  assert.throws(() => port.control({trajectoryEnabled:true}));
  assert.throws(() => port.control({quality:'high'}));
  port.control({queryIndex:1});
  assert.deepEqual(port.getCamera().eye, [5,3,-2]);
  for (const kind of ['rotate','pan','zoom']) {
    const prev = port.getCamera();
    port.gesture(kind, 12, 14);
    assert.notDeepEqual(port.getCamera().eye, prev.eye);
    assert.deepEqual(port.getCamera().projection, home.projection);
  }
  port.control({reset:true});
  assert.deepEqual(port.getCamera(), home);
  const standalone = viewport('mesh', mesh);
  assert.deepEqual(standalone.getCamera().target, [1,3,-2]);
  assert.equal(standalone.getCamera().projection.kind, 'perspective');
  assert.throws(() => standalone.control({queryIndex:0}), /queryIndex/);
});

// Exercise the real studio dispatcher and tour panel. Only DOM, iframe creation and GPU are stubs.
const rect = () => ({x:0,y:0,left:0,top:0,width:640,height:480});
class Element extends EventTarget {
  children = [];
  dataset = {};
  classList = {toggle(){}, remove(){}, add(){}, contains:()=>false};
  options = [{},{}];
  fields = new Map();
  append(...children) { this.children.push(...children); }
  replaceChildren(...nodes) { this.options = this.children = nodes; }
  prepend() {} // no history DOM needed
  setAttribute(name, value) { this[name] = value; }
  getBoundingClientRect() { return rect(); }
  querySelector(key) {
    if (!this.fields.has(key)) this.fields.set(key,new Element());
    return this.fields.get(key);
  }
}

test('双栏同步、查询跳转、手动相机事件、路径导入播放与定位、截图和视图恢复', async t => {
  const doc = new Element(), panes = new Map(), images = [], labels = [];
  const byId = id => Element.prototype.querySelector.call(doc,id);
  byId('pane-template').content = {firstElementChild:{cloneNode:()=>new Element()}};
  const ctx = {scale(){}, fillRect(){}, save(){}, beginPath(){}, rect(){}, clip(){}, restore(){},
    drawImage(c){ images.push(c.rendered); }, fillText(text){ labels.push(text); }};
  Object.assign(doc, {body:new Element(), head:new Element(), hasFocus:()=>true,
    getElementById:byId, querySelectorAll:()=>[], querySelector:()=>null, createTextNode:()=>new Element(),
    createElement(tag) {
      const el = new Element();
      if (tag==='iframe') Object.defineProperty(el, 'src', {set(url) {
        const {pathname,searchParams:q} = new URL(url);
        assert.equal(pathname, '/surface.html');
        assert.equal(q.get('asset'), asset.id);
        const w = new EventTarget();
        w.document = new Element();
        w.studioPort = viewport(q.get('representation'));
        panes.set(el.id,w);
        el.contentWindow = w;
      }});
      if (tag==='canvas') Object.assign(el,{getContext:()=>ctx,toDataURL:()=>'data:image/png;base64,'});
      return el;
    },
  });
  const win = new EventTarget();
  Object.assign(globalThis,{document:doc, window:win, Option:Element, Node:Element, devicePixelRatio:1,
    location:new URL('http://localhost/?layout=compare'),
    fetch:async () => ({ok:true, json:async () => ({assets:[asset]})}),
    requestAnimationFrame:fn=>setImmediate(()=>fn(performance.now())), cancelAnimationFrame:clearImmediate,
  });
  // Skip only the AI notice delay and timer, not the tour's animation frames.
  const timer = globalThis.setTimeout;
  t.mock.method(globalThis,'setTimeout',(fn,ms)=>ms===200?setImmediate(fn):timer(fn,ms).unref());
  await import('../web/studio.mjs');
  const {action,getState} = win.studio;
  for(let i=0; i<10 && !getState().ready && !getState().error; i++) await new Promise(setImmediate);
  const initial = getState();
  assert.equal(initial.error,null);
  assert.equal(initial.ready,true);
  assert.deepEqual(Object.values(initial.sides).map(s=>s.representation), ['plane','mesh']);
  assert.deepEqual(initial.sides.left.camera,initial.sides.right.camera);
  assert.equal(initial.sides.left.renderer.queryCount,2);
  assert.equal(initial.tour.distance,null);
  await assert.rejects(action('tour-generate',{kind:'capture'}),/采集相机/);
  await action('display',{side:'right',queryIndex:1});
  assert.deepEqual(getState().sides.left.camera.eye,[5,3,-2]);
  await action('sync',{camera:false});
  await action('gesture',{kind:'pan',dx:120,duration:0});
  assert.notDeepEqual(getState().sides.left.camera,getState().sides.right.camera);
  await action('sync',{camera:true});
  const right = panes.get('right-frame');
  right.studioPort.gesture('zoom',0,120);
  right.dispatchEvent(new Event('studio-camera'));
  assert.deepEqual(getState().sides.left.camera,getState().sides.right.camera);
  const home = initial.sides.left.camera;
  await action('tour-set',{schema:'viewer-tour/v1',space:'display-y-up',kind:'keyframes',duration:2,
    keyframes:[{t:0,camera:home},{t:2,camera:{...home,eye:[5,3,-2],target:[5,3,-3]}}]});
  await action('tour-play');
  assert.equal(getState().tour.playing,true);
  await action('tour-pause');
  await action('tour-seek',{t:1});
  const snap = await action('snapshot');
  assert.deepEqual(snap.state.view.sides.left.settings,{});
  assert.equal(images.length,2);
  assert.deepEqual(images[0],images[1]);
  assert.deepEqual(images[0].eye,[3,3,-2]);
  assert.deepEqual(images[0].projection,home.projection);
  assert.match(labels[0],/平面片/);
  assert.match(labels[1],/网格/);
  await action('select',{side:'left',representation:'mesh'});
  await action('display',{reset:true});
  await action('camera',{view:snap.state.view});
  assert.equal(getState().sides.left.representation,'plane');
  assert.deepEqual(getState().sides.right.camera,images[1]);
  await action('tour-generate',{kind:'orbit',duration:4});
  assert.equal(getState().tour.kind,'orbit');
});
