import test from 'node:test';
import assert from 'node:assert/strict';
import {pickCapture,prepareCaptureTrajectory,prepareTrajectory,trajectoryState} from '../web/trajectory-core.mjs';
import {viewProjection} from '../web/points-camera.mjs';
const doc={label:'test',coordinate_system:'ply',tracks:[
 {id:'component_343',label:'first',color:'#00e5ff',points:[[1,2,3],[4,5,6]],frame_ids:[342,343]},
 {id:'component_999',points:[[7,8,9]],frame_ids:[999]}]};
test('same axis conversion as PLY, disconnected tracks, unrestricted IDs',()=>{
 const mapped=prepareTrajectory(doc,'z');
 assert.deepEqual(mapped.tracks[0].points,[[1,3,-2],[4,6,-5]]);
 assert.deepEqual([...mapped.tracks[1].positions],[7,9,-8]);
 assert.deepEqual(mapped.tracks[0].frame_ids,[342,343]);
 assert.equal(mapped.pointCount,3);assert.equal(mapped.segmentCount,1);
 const state=trajectoryState(mapped,true);assert.equal(state.tracks,2);assert.equal(state.segments,1);assert.equal(state.enabled,true);
 assert.deepEqual(prepareTrajectory(doc,'y').tracks[0].points,doc.tracks[0].points);
 assert.deepEqual(doc.tracks[0].points,[[1,2,3],[4,5,6]]);
});
test('toggle and missing trajectory backward compatibility',()=>{
 assert.equal(trajectoryState(null,true).available,false);
 assert.equal(trajectoryState(null,true).enabled,false);
 const prepared=prepareTrajectory(doc);assert.equal(trajectoryState(prepared,false).enabled,false);
 assert.equal(trajectoryState(prepared,false).points,3);
 assert.equal(trajectoryState(prepareTrajectory({coordinate_system:'ply',tracks:[]}),true).segments,0);
});
test('reject malformed input rather than silently joining or misplacing tracks',()=>{
 for(const mutate of [d=>d.coordinate_system='world',d=>d.tracks[1].id=d.tracks[0].id,d=>d.tracks[0].points[0][0]=NaN,d=>d.tracks[0].points[0][1]=Infinity,d=>d.tracks[0].points[0][1]=1e39,d=>d.tracks[0].color='red',d=>d.tracks[0].frame_ids.pop(),d=>d.tracks[0].points=[],d=>d.tracks[0].frame_ids=[true,1]]){
  const malformed=structuredClone(doc);mutate(malformed);assert.throws(()=>prepareTrajectory(malformed));
 }
  assert.throws(()=>prepareTrajectory(doc,'x'));
});

const calibration={kind:'calibrated',K:[[500,0,199.5],[0,510,159.5],[0,0,1]],resolution:[800,400]};
const capture=z=>({eye:[0,0,z],target:[1,0,z],up:[0,0,1],projection:calibration,frame_id:312});
const overview={eye:[0,0,0],target:[0,0,-1],up:[0,1,0],projection:calibration};
test('display-space camera centres, headings, calibrated letterbox and depth ties',()=>{
  const track=prepareCaptureTrajectory([2,-.001,-700,-10,-2].map(capture));
  assert.deepEqual([...track.tracks[0].vertices.slice(-6)],[0,0,-2,1,0,0]);
  assert.deepEqual(track.captureViews[4],capture(-2));
  assert.equal(trajectoryState(track,true).coordinateSystem,'display');
  const matrix=viewProjection(overview,800,400),box={left:10,top:75,width:400,height:200};
  assert.equal(pickCapture(track,matrix,box,110,155),4);
  assert.equal(pickCapture(track,matrix,box,120,155),-1);
  assert.equal(pickCapture(prepareCaptureTrajectory([2,-.001,-700].map(capture)),matrix,box,110,155),-1);
  assert.equal(pickCapture(prepareTrajectory(doc),matrix,box,110,155),-1);
  assert.equal(prepareCaptureTrajectory([]),null);
  assert.throws(()=>prepareCaptureTrajectory([{eye:[1,2,3]}]));
});

// Real point-viewer input, reload and camera handlers; no GPU or real PLY.
test('marker jumps preserve calibration; source picking, dragging, density and explicit tracks',async()=>{
  class Element extends EventTarget {
    style={};dataset={};classList={add(){},toggle(){}};childNodes=[];value='full';
    append(){} replaceChildren(){} querySelectorAll(){return [];} setPointerCapture(){}
  }
  const elements=new Map(),byId=id=>{
    if(!elements.has(id))elements.set(id,new Element());return elements.get(id);
  };
  let picks=0,draw;
  const draws=[];
  const gl=new Proxy({POINTS:0,LINE_STRIP:3,FRAMEBUFFER_COMPLETE:1,
    checkFramebufferStatus:()=>1,getProgramParameter:()=>true,getShaderParameter:()=>true,
    getParameter:()=>[1,1],readPixels:()=>picks++,drawArrays:(...args)=>draws.push(args),
  },{get:(o,k)=>o[k]??(()=>{})});
  const canvas=Object.assign(byId('canvas'),{width:800,height:600,clientWidth:400,clientHeight:300,
    getContext:()=>gl,getBoundingClientRect:()=>({left:10,top:25,width:400,height:300})});
  const methods=[{id:'scene'},{id:'plain'},{id:'tracks',trajectory:'/trajectory'}]
    .map(m=>({...m,full_points:0,preview_points:0,preview_stride:2}));
  Object.assign(globalThis,{
    window:Object.assign(new EventTarget(),{devicePixelRatio:1.5}),location:new URL('http://localhost/'),
    document:{body:new Element(),getElementById:byId,createElement:()=>new Element(),addEventListener(){}},
    Option:Element,ResizeObserver:class{observe(){}},requestAnimationFrame:fn=>{draw=fn;return 1;},
    fetch:async url=>({ok:true,headers:{get:()=>'rev'},json:async()=>url==='/trajectory'?doc:{methods}}),
    Worker:class{terminate(){} postMessage(){this.onmessage({data:{type:'done',count:0}});}},
  });
  await import('../web/viewer.js');
  await new Promise(setImmediate);
  const port=window.studioPort;
  assert.equal(port.getState().ready,true,byId('error').textContent);
  assert.equal(port.getState().trajectory.available,false);
  port.setCamera(overview);
  const views=[capture(-10),capture(-5),capture(-2)];
  port.setCaptureViews(views);draw(0);
  assert.ok(draws.some(([type,first,n])=>type===gl.POINTS&&first===0&&n===3));
  const e={pointerId:1,clientX:110,clientY:155,button:0};
  const click=event=>{canvas.onpointerdown(event);canvas.onpointerup(event);};
  canvas.onpointermove(e);assert.equal(canvas.style.cursor,'pointer');assert.match(canvas.title,/312/);
  await port.control({pickMode:true});click(e);
  await port.control({pickMode:false,trajectoryEnabled:false});click({...e,altKey:true});click(e);
  assert.equal(picks,2);assert.deepEqual(port.getCamera(),overview);
  await port.control({trajectoryEnabled:true});
  canvas.onpointerdown(e);canvas.onpointermove({...e,clientX:130});canvas.onpointerup(e);
  assert.notDeepEqual(port.getCamera().eye,capture(-2).eye);
  port.setCamera(overview);click(e);
  const {frame_id,...expected}=capture(-2);
  assert.deepEqual(port.getCamera(),expected);
  await port.control({trajectoryEnabled:false,density:'preview'});
  assert.equal(port.getState().captureViewCount,3);assert.equal(port.getState().trajectory.enabled,false);
  assert.deepEqual(port.getCamera(),expected);
  await port.control({method:'plain'});assert.equal(port.getState().trajectory.available,false);
  await port.control({method:'tracks'});port.setCaptureViews(views);
  assert.equal(port.getState().trajectory.tracks,2);assert.equal(port.getState().captureViewCount,0);
});
