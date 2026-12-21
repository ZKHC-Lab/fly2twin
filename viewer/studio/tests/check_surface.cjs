// Headed integration check. Supply a local scene directory, a matching viewer tour and a fresh output directory.
'use strict';
const {startService, ctl, cameraDelta, assertPng, edgePath, PRIME_ENV, chromium} = require('./check_studio.cjs');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

async function check() {
  if (process.argv.length !== 5) throw Error('Usage: node check_surface.cjs SCENE TOUR.json OUT');
  const [scene, tour, out] = process.argv.slice(2).map(v => path.resolve(v));
  const doc = JSON.parse(fs.readFileSync(tour, 'utf8'));
  assert.equal(doc.schema, 'viewer-tour/v1');
  fs.mkdirSync(out, {mode:0o700});
  const service = await startService([scene], out, 30000, 'compare');
  const issues = [];
  let browser, page;
  try {
    browser = await chromium.launch({headless:false, executablePath:edgePath(),
      args:['--use-angle=gl-egl','--disable-software-rasterizer','--no-first-run','--no-default-browser-check'],
      ignoreDefaultArgs:['--enable-unsafe-swiftshader'],env:{...process.env, ...PRIME_ENV}});
    page = await browser.newPage({viewport:{width:1680,height:900}, deviceScaleFactor:1});
    page.on('pageerror', e => issues.push(String(e)));
    page.on('crash',()=>issues.push('page crash'));
    page.on('console', m => { if (['warning','error'].includes(m.type())) console.log(m.type(),m.text().replace(/#token=[^ ]+/g,'[redacted]').slice(0,300)); });
    await page.goto(service.details.url,{waitUntil:'domcontentloaded'});
    await page.waitForFunction(() => {
      const s=window.studio?.getState(); return s && (s.ready || s.error || Object.values(s.sides).some(q=>q.error));
    }, null, {timeout:90000});
    const state=async()=>ctl(service,'state');
    const initial=await state();
    if (!initial.ready) console.log('init errors:',issues,initial.sides?.left?.renderer?.device,initial.sides?.right?.renderer?.device);
    const checkSync=s=>{
      assert.equal(s.pageId,initial.pageId);
      assert.ok(s.ready && s.visible && s.sync.camera, JSON.stringify([s.error,s.sides.left?.error,s.sides.right?.error]));
      const {left,right}=s.sides;
      assert.ok(cameraDelta(left.camera,right.camera)<1e-6);
      assert.deepEqual(left.camera.projection,right.camera.projection);
      assert.equal(left.camera.projection.kind,'calibrated');
    };
    checkSync(initial);
    const {left,right}=initial.sides;
    assert.equal(left.representation,'plane');assert.equal(right.representation,'mesh');
    assert.ok(left.renderer.patchCount>0 && right.renderer.faces>0 && left.renderer.queryCount>0);
    const gl=await page.frames().find(f=>f.url().includes('representation=plane')).evaluate(()=>{
      const gl=document.querySelector('canvas').getContext('webgl2');
      const ext=gl.getExtension('WEBGL_debug_renderer_info');
      return {name:gl.getParameter(ext?ext.UNMASKED_RENDERER_WEBGL:gl.RENDERER),error:gl.getError()};
    });
    assert.equal(gl.error,0);assert.doesNotMatch(gl.name,/swiftshader|llvmpipe/i);
    console.log('Ready:',gl, left.renderer.patchCount,right.renderer.faces);
    const capture=async name=>{
      const dest=path.join(out,`${name}.png`);await ctl(service,'snapshot',{},{out:dest});assertPng(dest);
      const {state:receipt}=JSON.parse(fs.readFileSync(dest+'.json','utf8'));checkSync(receipt);
      return receipt;
    };
    const queryIndex=Math.min(72,left.renderer.queryCount-1);
    await ctl(service,'display',{side:'left',queryIndex});const q=await capture('query');
    // Compare the unlabelled, unscaled renderer canvas to an offline reference outside this test.
    const pixels=await page.frames().find(f=>f.url().includes('representation=plane')).evaluate(()=>{
      const c=window.studioPort.getCanvas(), [w,h]=window.studioPort.getCamera().projection.resolution;
      const old=[c.width,c.height];c.width=w;c.height=h;
      try {return window.studioPort.getCanvas().toDataURL('image/png').split(',')[1];}
      finally { [c.width,c.height]=old;window.studioPort.draw(); }
    });
    fs.writeFileSync(path.join(out,'plane.png'),Buffer.from(pixels,'base64'),{flag:'wx'});
    await ctl(service,'tour-set',{},{argsFile:tour});
    const key=doc.keyframes[Math.floor(doc.keyframes.length/3)];
    await ctl(service,'tour-seek',{t:key.t});const v=await capture('roam');
    assert.ok(cameraDelta(v.sides.left.camera,key.camera)<1e-5);
    assert.ok(cameraDelta(v.sides.left.camera,q.sides.left.camera)>1e-3);
    await ctl(service,'tour-play');
    await page.waitForFunction(t=>window.studio.getState().tour.time>t+.1,key.t,{timeout:5000});
    await ctl(service,'tour-pause');const after=await state();checkSync(after);
    assert.ok(cameraDelta(v.sides.left.camera,after.sides.left.camera)>1e-5);
    await ctl(service,'gesture',{side:'right',kind:'rotate',duration:120,dx:21,dy:6});
    const moved=await state();checkSync(moved);assert.ok(cameraDelta(after.sides.right.camera,moved.sides.right.camera)>1e-4);
    await ctl(service,'select',{side:'right',representation:'plane'});checkSync(await state());
    await ctl(service,'select',{side:'right',representation:'mesh'});checkSync(await state());
    assert.deepEqual(issues,[]);
    fs.writeFileSync(path.join(out,'passed.json'),JSON.stringify({gl,queryIndex,queryCount:left.renderer.queryCount,
      patchCount:left.renderer.patchCount,faces:right.renderer.faces,seek:key.t,after:after.tour.time,issues},null,2),{flag:'wx'});
    console.log('PASS: one headed page, query, calibrated tour, seek, play, pause, sync, gesture, switching, snapshots');
  } catch(e) {
    if (page) await page.screenshot({path:path.join(out,'failure.png')}).catch(()=>{});
    throw e;
  } finally {
    try {if (browser) await browser.close();} finally {await service.stop();}
  }
}
check().catch(e=>{ console.error(String(e.stack||e).replace(/#token=[^ ]+/g,'[redacted]').slice(0,1600));process.exitCode=1; });
