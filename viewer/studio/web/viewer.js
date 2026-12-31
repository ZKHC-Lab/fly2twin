import {prepareTrajectory,prepareCaptureTrajectory,pickCapture,trajectoryState} from './trajectory-core.mjs';
import {SceneCache} from './scene-cache.mjs';
import {defaultFilters,filtersForLabels,effectiveColorMode,buildPlan,sourceAt} from './source-core.mjs';
import {createPicker} from './pick.js';
import {displayRotation,rotationKey,toColumnMajor,resolveDisplay,Z_UP,Y_UP,isCanonicalZUp} from './points-coords.mjs';
import {DEFAULT_FOV_Y,defaultCamera,isStudioPointsPath,normalizeCalibration,normalizePose,poseOf,legacyCamera,poseFromLegacy,rotateCamera,panCamera,zoomCamera,autoRotateCamera,fitCamera,viewProjection,calibratedViewport} from './points-camera.mjs';
// Full-density display reads every input point. Preview sampling is explicit.
// Packed GPU buffers retain float32 XYZ + uint8 RGB + window_id (16 bytes/point).
'use strict';
const $=s=>document.getElementById(s),canvas=$('canvas');
const embedded=new URLSearchParams(location.search).get('embed')==='1';
if(embedded)document.body.classList.add('embedded');
// Only the studio embed owns result selection in its unified header. The old compare page also
// uses embed=1 at '/', and must keep its local method switcher and keyboard shortcuts.
const studioEmbedded=embedded&&isStudioPointsPath(location.pathname);
if(studioEmbedded)for(const id of ['method','prev','next'])if($(id)){$(id).hidden=true;$(id).disabled=true;}
const gl=canvas.getContext('webgl2',{antialias:false,alpha:false,preserveDrawingBuffer:true});
if(!gl){$('error').textContent='此浏览器无法创建 WebGL2 上下文。请在支持 WebGL2 的浏览器打开。';throw Error('WebGL2 unavailable');}
let manifest,items=[],current=0,groups=[],colorMode=0,pointSize=1.5,auto=false,loading=false,last=0;
let fullMin,fullMax,commonBounds,selectionVersion=0,controller=null,dirty=false;
let hasView=false,activeScene=null;
let trajectory=null,hoveredCapture=-1,trajectoryEnabled=new URLSearchParams(location.search).get('trajectory')!=='0';
let provenance=null,sampleStride=1,filters=defaultFilters(),renderPlan=[],pickMode=false,picker=null;
let visiblePoints=0,frameCatalog=new Map(),nativeWindowIds=true;
let sourceWorldUp=[...Z_UP],displayMatrix=displayRotation(sourceWorldUp),lastPicked=null,lastError=null;
let camera=defaultCamera();
const windowLabelsAvailable=()=>nativeWindowIds||!!provenance;
let requestId=0,wakeTimer=0,lastLoadPaint=-Infinity,frameCount=0;
let metrics={uploadMs:0,scanMs:0,loadingDraws:0,loadingVertices:0};
const cache=new SceneCache(0,disposeScene);
const visibility=new Map(),palette={12:[.75,.51,.98],13:[.30,.79,.94],14:[1,.62,.26],15:[.35,.87,.65]};
let deviceInfo=null;
function shader(type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;}
const prog=gl.createProgram();
gl.attachShader(prog,shader(gl.VERTEX_SHADER,`#version 300 es
in vec3 position;in vec3 color;uniform mat4 mvp;uniform float pointSize;uniform mat3 displayRotation;out vec3 c;
void main(){vec3 p=displayRotation*position;gl_Position=mvp*vec4(p,1.0);gl_PointSize=pointSize;c=color;}`));
gl.attachShader(prog,shader(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float;in vec3 c;uniform vec3 windowColor;uniform int mode;uniform bool linearColors;out vec4 outColor;
void main(){if(length(gl_PointCoord-vec2(.5))>.5)discard;vec3 rgb=linearColors?mix(12.92*c,1.055*pow(max(c,vec3(0.)),vec3(1./2.4))-.055,step(vec3(.0031308),c)):c;outColor=vec4(mode!=0?windowColor:rgb,1.);}`));
gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));
const loc={p:gl.getAttribLocation(prog,'position'),c:gl.getAttribLocation(prog,'color'),m:gl.getUniformLocation(prog,'mvp'),s:gl.getUniformLocation(prog,'pointSize'),w:gl.getUniformLocation(prog,'windowColor'),mode:gl.getUniformLocation(prog,'mode'),rot:gl.getUniformLocation(prog,'displayRotation'),linear:gl.getUniformLocation(prog,'linearColors')};
// A separate shader keeps line rasterization independent of point sprites.
const trajectoryProgram=gl.createProgram();
gl.attachShader(trajectoryProgram,shader(gl.VERTEX_SHADER,`#version 300 es
in vec3 position,axis;uniform mat4 mvp;uniform float markerSize;uniform vec2 viewportSize;out vec2 heading;
void main(){
  vec4 p=mvp*vec4(position,1.),d=mvp*vec4(axis,0.);
  vec2 v=(d.xy*p.w-p.xy*d.w)*viewportSize;
  heading=length(v)>.0001?normalize(v):vec2(0.);
  gl_Position=p;gl_PointSize=markerSize;
}`));
gl.attachShader(trajectoryProgram,shader(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float;uniform vec3 color;uniform int marker;in vec2 heading;out vec4 outColor;
void main(){
  outColor=vec4(color,1.);
  if(marker==0)return;
  vec2 p=(gl_PointCoord-.5)*vec2(2.,-2.);
  if(marker==1){if(length(p)>1.)discard;return;}
  float tip=dot(p,heading),side=abs(dot(p,vec2(-heading.y,heading.x)));
  float edge=length(p)-.45;
  if(tip>.25)edge=min(edge,side+.55*(tip-.97));
  if(edge>.02)discard;
  outColor.rgb=mix(color,vec3(.03,.12,.16),smoothstep(-.14,-.04,edge));
}`));
gl.linkProgram(trajectoryProgram);if(!gl.getProgramParameter(trajectoryProgram,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(trajectoryProgram));
const trajectoryLoc={p:gl.getAttribLocation(trajectoryProgram,'position'),m:gl.getUniformLocation(trajectoryProgram,'mvp'),color:gl.getUniformLocation(trajectoryProgram,'color'),marker:gl.getUniformLocation(trajectoryProgram,'marker'),size:gl.getUniformLocation(trajectoryProgram,'markerSize')};
trajectoryLoc.axis=gl.getAttribLocation(trajectoryProgram,'axis');
trajectoryLoc.viewport=gl.getUniformLocation(trajectoryProgram,'viewportSize');
function clearTrajectory(){
  hoverCapture(-1);
  for(const track of trajectory?.tracks??[]){gl.deleteVertexArray(track.vao);gl.deleteBuffer(track.buffer);}
  trajectory=null;updateTrajectoryControls();
}
function installTrajectory(prepared){
  clearTrajectory();trajectory=prepared;
  for(const track of trajectory?.tracks??[]){
    track.buffer=gl.createBuffer();track.vao=gl.createVertexArray();gl.bindVertexArray(track.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER,track.buffer);gl.bufferData(gl.ARRAY_BUFFER,track.vertices??track.positions,gl.STATIC_DRAW);
    gl.enableVertexAttribArray(trajectoryLoc.p);gl.vertexAttribPointer(trajectoryLoc.p,3,gl.FLOAT,false,track.vertices?24:12,0);
    if(track.vertices){gl.enableVertexAttribArray(trajectoryLoc.axis);gl.vertexAttribPointer(trajectoryLoc.axis,3,gl.FLOAT,false,24,12);}
  }
  gl.bindVertexArray(null);updateTrajectoryControls();invalidate();
}
function setCaptureViews(views){
  // Explicit PLY tracks may represent distinct components. Never replace them
  // with a single joined path or assign their points unrelated camera poses.
  if(!items[current]?.trajectory){
    installTrajectory(prepareCaptureTrajectory(views));
    if(window.viewerState)setViewerState({...window.viewerState});
  }
  return trajectoryState(trajectory,trajectoryEnabled);
}
function updateTrajectoryControls(){
  const state=trajectoryState(trajectory,trajectoryEnabled);
  $('trajectoryEnabled').checked=trajectoryEnabled;$('trajectoryEnabled').disabled=!trajectory;
  $('trajectoryInfo').textContent=trajectory?.captureViews?`${state.points.toLocaleString()} 个采集机位 · 绿色起点、红色终点。单击机位跳转，点选来源优先。`
    :trajectory?`${trajectory.label} · ${state.tracks} 段轨迹 · ${state.points.toLocaleString()} 点 · ${state.segments.toLocaleString()} 连线段。每段绿色起点、红色终点。`:'本结果未提供轨迹。';
  $('trajectoryInfo').dataset.trajectoryState=JSON.stringify(state);
}
function setTrajectoryEnabled(value){trajectoryEnabled=value;hoverCapture(-1);updateTrajectoryControls();invalidate();if(window.viewerState)setViewerState({...window.viewerState});notifyChange('display',{trajectoryEnabled:value});}
function drawTrajectory(mvp,ratio,viewport){
  if(!trajectory||!trajectoryEnabled)return;
  // Explicit overlay: see the path even inside dense surfaces. This is not a depth/visibility test.
  gl.disable(gl.DEPTH_TEST);gl.depthMask(false);gl.useProgram(trajectoryProgram);
  gl.uniformMatrix4fv(trajectoryLoc.m,false,mvp);gl.uniform1f(trajectoryLoc.size,9*ratio);
  gl.uniform2f(trajectoryLoc.viewport,viewport.w,viewport.h);
  gl.lineWidth(Math.min(3*ratio,gl.getParameter(gl.ALIASED_LINE_WIDTH_RANGE)[1]));
  for(const track of trajectory.tracks){
    gl.bindVertexArray(track.vao);gl.uniform1i(trajectoryLoc.marker,0);gl.uniform3fv(trajectoryLoc.color,track.rgb);
    gl.drawArrays(gl.LINE_STRIP,0,track.points.length);
    gl.uniform1i(trajectoryLoc.marker,trajectory.captureViews?2:1);
    if(trajectory.captureViews){
      gl.uniform1f(trajectoryLoc.size,18*ratio);
      gl.drawArrays(gl.POINTS,0,track.points.length);
      gl.uniform1f(trajectoryLoc.size,26*ratio);
    }
    gl.uniform3fv(trajectoryLoc.color,[.15,1,.32]);gl.drawArrays(gl.POINTS,0,1);
    if(track.points.length>1||!trajectory.captureViews){
      gl.uniform3fv(trajectoryLoc.color,[1,.22,.25]);gl.drawArrays(gl.POINTS,track.points.length-1,1);
    }
    if(hoveredCapture>=0){
      gl.uniform1f(trajectoryLoc.size,36*ratio);gl.uniform3fv(trajectoryLoc.color,[1,.84,.25]);
      gl.drawArrays(gl.POINTS,hoveredCapture,1);
    }
  }
  gl.lineWidth(1);gl.depthMask(true);gl.enable(gl.DEPTH_TEST);gl.bindVertexArray(null);
}
function viewportFor(width,height){
  return camera.projection.kind==='calibrated'
    ?calibratedViewport(width,height,camera.projection.resolution)
    :{x:0,y:0,w:width,h:height};
}
function updateCameraDataset(){hoverCapture(-1);canvas.dataset.camera=JSON.stringify(legacyCamera(camera));}
function notifyCamera(){window.dispatchEvent(new Event('studio-camera'));}
function notifyChange(kind='interaction',detail={}){
  if(window.viewerState)setViewerState({...window.viewerState});
  window.dispatchEvent(new CustomEvent('studio-change',{detail:{kind,...detail}}));
}
function fitBounds(lo,hi,{notify=false,publish=false}={}){
  if(!lo||!hi||!lo.concat(hi).every(Number.isFinite))return false;
  camera=fitCamera(camera,lo,hi);hasView=true;invalidate();updateCameraDataset();
  if(publish)publishView(true);if(notify)notifyCamera();return true;
}
function reset({notify=false,publish=false}={}){
  const fitted=commonBounds?fitBounds(commonBounds[0],commonBounds[1],{notify,publish}):fullMin?fitBounds(fullMin,fullMax,{notify,publish}):false;
  if(fitted)clearPicked();return fitted;
}
function clearPicked(){lastPicked=null;if($('picked'))$('picked').hidden=true;notifyChange('interaction',{picked:null});}
function disposeScene(scene){
  const vaos=new Set(),buffers=new Set();
  for(const g of scene.groups){if(g.vao)vaos.add(g.vao);if(g.pb)buffers.add(g.pb);if(g.cb)buffers.add(g.cb);}
  for(const vao of vaos)gl.deleteVertexArray(vao);for(const buffer of buffers)gl.deleteBuffer(buffer);
}
function detachActive(){
  if(activeScene)cache.put(activeScene);else if(groups.length)disposeScene({groups});
  groups=[];activeScene=null;fullMin=[Infinity,Infinity,Infinity];fullMax=[-Infinity,-Infinity,-Infinity];
  $('windows').replaceChildren();rebuildPlan();invalidate();
}
function updateCacheNote(){
  if($('cacheInfo'))$('cacheInfo').textContent=`已缓存 ${(cache.bytes/1048576).toFixed(0)} MiB / ${(cache.limit/1048576).toFixed(0)} MiB。当前结果另计。`;
}
function windowControls(){if(!windowLabelsAvailable()){$('windows').textContent='PLY 未提供窗口编号。';return;}const wins=[...new Set(groups.map(g=>g.w))];$('windows').innerHTML=wins.map(w=>`<label><input type="checkbox" ${visibility.get(w)!==false?'checked':''} data-w="${w}"> W${w}</label>`).join('');$('windows').querySelectorAll('input').forEach(i=>i.onchange=()=>{visibility.set(+i.dataset.w,i.checked);filters.hiddenWindows=[...visibility].filter(([,v])=>!v).map(([w])=>w);applyFilters(filters,true);});}
function counts(){const per={};for(const g of groups)per[g.w]=(per[g.w]||0)+g.count;return per;}
function uploadChunk(meta){
  const started=performance.now(),bytes=new Uint8Array(meta.buffer,0,meta.length);
  const previous=new Set(groups.map(g=>g.w)),base=groups.reduce((s,g)=>s+g.count,0);
  if(!meta.ranges.length)return;
  // One VBO/VAO per background chunk. Window/frame runs only carry an offset into it.
  // This keeps original point order, provenance runs and the scene cache contract intact.
  const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,bytes,gl.STATIC_DRAW);
  let error=gl.getError();
  if(error===gl.OUT_OF_MEMORY&&cache.bytes){cache.clear();updateCacheNote();gl.bufferData(gl.ARRAY_BUFFER,bytes,gl.STATIC_DRAW);error=gl.getError();}
  if(error!==gl.NO_ERROR){gl.deleteBuffer(buffer);throw Error(`显存上传失败（WebGL ${error}）。可释放缓存或切换快速预览。`);}
  const vao=gl.createVertexArray();gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
  gl.enableVertexAttribArray(loc.p);gl.vertexAttribPointer(loc.p,3,gl.FLOAT,false,16,0);
  gl.enableVertexAttribArray(loc.c);gl.vertexAttribPointer(loc.c,3,gl.UNSIGNED_BYTE,true,16,12);gl.bindVertexArray(null);
  for(const range of meta.ranges)groups.push({w:range.w,pointStart:base+range.start,count:range.count,vao,pb:buffer,cb:buffer,offset:range.start,linear:false});
  for(let j=0;j<3;j++){fullMin[j]=Math.min(fullMin[j],meta.lo[j]);fullMax[j]=Math.max(fullMax[j],meta.hi[j]);}
  if(groups.some(g=>!previous.has(g.w)))windowControls();
  metrics.uploadMs+=performance.now()-started;rebuildPlan();invalidate(true);
}
function workerLoad(url,it,version,signal,expected,full,revision){
  return new Promise((resolve,reject)=>{
    const worker=new Worker('/ply-worker.js',{type:'module'});let loaded=0,settled=false;
    function finish(error,result){if(settled)return;settled=true;worker.terminate();signal.removeEventListener('abort',abort);error?reject(error):resolve(result);}
    function abort(){finish(new DOMException('已切换结果','AbortError'));}
    signal.addEventListener('abort',abort,{once:true});if(signal.aborted){abort();return;}
    worker.onerror=e=>finish(Error(e.message||'后台读取失败'));
    worker.onmessage=event=>{
      if(version!==selectionVersion){abort();return;}
      const msg=event.data;
      try{
        if(msg.type==='chunk'){
          uploadChunk(msg);loaded+=msg.count;
          $('status').textContent=`${full?'完整密度':'预览'}加载 ${(loaded/expected*100).toFixed(1)}% · ${loaded.toLocaleString()} / ${expected.toLocaleString()} 点`;
          setViewerState({id:it.id,mode:full?'full':'preview',points:loaded,expectedPoints:expected,ready:false,windowCounts:counts(),gpuBytes:loaded*16});
          worker.postMessage({type:'ack',buffer:msg.buffer},[msg.buffer]);
        }else if(msg.type==='done'){metrics.scanMs=msg.scanMs;finish(null,msg.count);}
        else if(msg.type==='error')finish(Error(msg.message));
      }catch(error){finish(error);}
    };
    worker.postMessage({type:'load',url,expected,revision,rotation:displayMatrix});
  });
}
async function load(index){
  if(!manifest)return {ok:false,error:'目录尚未载入'};
  controller?.abort();controller=new AbortController();
  const signal=controller.signal,version=++selectionVersion;
  const keepCapture=index===current&&!!trajectory?.captureViews;
  loading=true;lastError=null;current=index;$('method').value=index;
  const it=items[index],full=$('density').value==='full',expected=full?it.full_points:it.preview_points,started=performance.now();
  const url=full?it.ply:it.preview;
  nativeWindowIds=it.native_window_ids!==false;
  metrics={uploadMs:0,scanMs:0,loadingDraws:0,loadingVertices:0};
  $('title').textContent=it.title+(full?' · 完整密度':' · 快速预览');$('description').textContent=it.description;
  $('source').textContent='来源：'+it.source;$('status').textContent='检查源文件版本…';$('error').textContent='';
  $('downloads').replaceChildren();
  for(const [label,link] of [['完整 PLY',it.ply],['预览 PLY',it.preview]]){
    const a=document.createElement('a');a.href=link;a.download=it.id+(link===it.ply?'_full.ply':'_preview.ply');a.textContent=label;
    if($('downloads').childNodes.length)$('downloads').append(' · ');$('downloads').append(a);
  }
  drag=null;hoverCapture(-1);if(!keepCapture)clearTrajectory();lastPicked=null;$('picked').hidden=true;
  setViewerState({id:it.id,mode:full?'full':'preview',ready:false,points:0});
  try{
    const display=resolveDisplay(it);sourceWorldUp=display.worldUp;displayMatrix=display.rotation;
    const calibration=normalizeCalibration(it.captureCalibration);
    if(!keepCapture)camera=normalizePose({eye:camera.eye,target:camera.target,up:camera.up,projection:calibration?{kind:'calibrated',...calibration}:{kind:'perspective',fovY:DEFAULT_FOV_Y}},camera.projection);
    $('axes').textContent=isCanonicalZUp(sourceWorldUp)?'Z-up 输入 → 显示 (X, Z, −Y)':sourceWorldUp[0]===0&&sourceWorldUp[1]===1&&sourceWorldUp[2]===0?'Y-up 输入 → 保持坐标':`世界 up (${sourceWorldUp.map(v=>v.toFixed(3)).join(', ')}) → 显示 Y-up`;
    const response=await fetch(url,{method:'HEAD',cache:'no-store',signal});
    if(!response.ok)throw Error(response.status===409?'点云或来源标签已变化且检查失败，请核查后重启查看服务':'源文件检查失败 '+response.status);
    const revision=response.headers.get('X-Pointcloud-Revision');if(!revision)throw Error('请重启 serve.py 以启用新版查看器');
    if(version!==selectionVersion)return {ok:false,aborted:true};
    cache.invalidate(it.id,revision);
    const key=it.id+'|'+(full?'full':'preview')+'|'+revision+'|'+rotationKey(displayMatrix);
    let scene=activeScene?.key===key?activeScene:cache.take(key);
    const cacheHit=!!scene;
    if(scene!==activeScene||!scene)detachActive();
    sampleStride=full?1:it.preview_stride;
    provenance=scene?.provenance||null;
    if(it.trajectory){
      const trajectoryResponse=await fetch(it.trajectory,{cache:'no-store',signal});
      if(!trajectoryResponse.ok)throw Error('轨迹检查失败 '+trajectoryResponse.status+'，文件变化后请重启服务');
      const document=await trajectoryResponse.json();if(version!==selectionVersion)return {ok:false,aborted:true};
      installTrajectory(prepareTrajectory(document,sourceWorldUp));
    }
    if(!scene&&it.provenance){
      const sourceResponse=await fetch(it.provenance,{cache:'no-store',signal});
      if(!sourceResponse.ok)throw Error('来源标签检查失败 '+sourceResponse.status);
      if(sourceResponse.headers.get('X-Pointcloud-Revision')!==revision)throw Error('来源文件版本已变化，请重新选择结果');
      provenance=await sourceResponse.json();
      if(version!==selectionVersion)return {ok:false,aborted:true};
    }
    frameCatalog=new Map((provenance?.frames||[]).map(f=>[`${f.window_id}:${f.frame_id}`,f]));
    // Normalize inherited/synchronized filters after the new label availability is known.
    applyFilters(filters,false,false);
    let count;
    if(scene){groups=scene.groups;fullMin=[...scene.lo];fullMax=[...scene.hi];activeScene=scene;count=scene.count;windowControls();rebuildPlan();}
    else{
      $('status').textContent=`后台载入 ${expected.toLocaleString()} 点…`;
      count=await workerLoad(url,it,version,signal,expected,full,revision);
      if(version!==selectionVersion)return {ok:false,aborted:true};
      scene={key,id:it.id,revision,bytes:count*16,count,groups,provenance,lo:[...fullMin],hi:[...fullMax]};activeScene=scene;
    }
    loading=false;const per=counts();if(!hasView)fitBounds(fullMin,fullMax);updateCacheNote();
    $('status').textContent=`${count.toLocaleString()} 点已载入 · ${windowLabelsAvailable()?Object.keys(per).length+' 个窗口':'窗口编号未提供'} · ${full?'完整 PLY，无额外抽样':`预览：每 ${it.preview_stride} 点取 1 点`} · ${cacheHit?'缓存命中':'后台读取完成'} · ${it.filter_note}`;
    setViewerState({id:it.id,mode:full?'full':'preview',points:count,expectedPoints:expected,sourcePoints:it.full_points,
      windows:Object.keys(per).map(Number),windowCounts:per,ready:true,gpuBytes:count*16,cacheHit,
      loadSeconds:(performance.now()-started)/1000,metrics:{...metrics}});invalidate();
    return {ok:true};
  }catch(e){
    if(e.name==='AbortError'||version!==selectionVersion)return {ok:false,aborted:true};
    lastError=e.message;$('error').textContent=e.message;$('status').textContent='加载中断 · 当前画面可能保留上一结果或已载入部分';
    setViewerState({id:it.id,ready:false,error:e.message,points:groups.reduce((s,g)=>s+g.count,0)});
    return {ok:false,error:e.message};
  }finally{if(version===selectionVersion){loading=false;updateCacheNote();invalidate();}}
}
function invalidate(dataOnly=false){
  dirty=true;if(requestId)return;clearTimeout(wakeTimer);wakeTimer=0;
  const delay=dataOnly&&loading?Math.max(0,500-(performance.now()-lastLoadPaint)):0;
  if(delay)wakeTimer=setTimeout(()=>{wakeTimer=0;requestId=requestAnimationFrame(draw);},delay);
  else requestId=requestAnimationFrame(draw);
}
function draw(t){
  requestId=0;
  const ratio=Math.min(window.devicePixelRatio||1,1.5),w=Math.round(canvas.clientWidth*ratio),h=Math.round(canvas.clientHeight*ratio);
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;dirty=true;}
  if(w<2||h<2){if(auto&&!loading)requestId=requestAnimationFrame(draw);return;}
  if(auto&&!loading){const dt=last?Math.max(0,Math.min(100,t-last)):0;camera=autoRotateCamera(camera,dt);dirty=true;updateCameraDataset();publishView();notifyCamera();}last=t;
  if(dirty){
    dirty=false;let vertices=0;
    gl.viewport(0,0,w,h);gl.clearColor(.025,.038,.060,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const viewport=viewportFor(w,h);gl.viewport(viewport.x,viewport.y,viewport.w,viewport.h);
    const mvp=viewProjection(camera,viewport.w,viewport.h),rotation=toColumnMajor(displayMatrix);
    gl.enable(gl.DEPTH_TEST);gl.useProgram(prog);gl.uniformMatrix4fv(loc.m,false,mvp);gl.uniformMatrix3fv(loc.rot,false,rotation);
    gl.uniform1f(loc.s,pointSize*ratio);gl.uniform1i(loc.mode,effectiveColorMode(colorMode,windowLabelsAvailable(),!!provenance));
    let boundVao=null;
    for(const p of renderPlan){
      const g=p.group;
      if(g.vao!==boundVao){gl.bindVertexArray(g.vao);boundVao=g.vao;}
      gl.uniform3fv(loc.w,colorMode===2&&provenance?timeTint(p.tint):windowTint(g.w));gl.uniform1i(loc.linear,g.linear?1:0);
      gl.drawArrays(gl.POINTS,g.offset+p.first,p.count);vertices+=p.count;
    }
    drawTrajectory(mvp,ratio,viewport);gl.bindVertexArray(null);frameCount++;
    if(loading){lastLoadPaint=t;metrics.loadingDraws++;metrics.loadingVertices+=vertices;}
    canvas.dataset.renderState=JSON.stringify({frameCount,vertices,loading,width:w,height:h,viewport,colorMode,effectiveColorMode:effectiveColorMode(colorMode,windowLabelsAvailable(),!!provenance),pointSize,drawCalls:renderPlan.length,projection:camera.projection.kind,trajectory:trajectoryState(trajectory,trajectoryEnabled)});
  }
  if(auto&&!loading)requestId=requestAnimationFrame(draw);
}
let drag;
function applyGesture(kind,dx=0,dy=0){
  if(!['rotate','pan','zoom'].includes(kind))throw Error("gesture.kind 需要 'rotate'、'pan' 或 'zoom'");
  if(!Number.isFinite(dx)||!Number.isFinite(dy))throw Error('gesture 位移需要有限数');
  if(kind==='rotate')camera=rotateCamera(camera,dx,dy);
  else if(kind==='pan')camera=panCamera(camera,dx,dy);
  else camera=zoomCamera(camera,dy);
  hasView=true;invalidate();updateCameraDataset();
  return getCamera();
}
function hoverCapture(index){
  if(index===hoveredCapture)return;
  hoveredCapture=index;
  canvas.style.cursor=pickMode?'crosshair':index>=0?'pointer':'';
  const frame=trajectory?.captureViews?.[index]?.frame_id;
  canvas.title=index<0?'':`${frame==null?`采集机位 ${index+1}`:`采集帧 ${frame}`} · 点击跳到此机位`;
  invalidate();
}
function captureAt(e){
  if(!trajectoryEnabled||!trajectory?.captureViews||loading||pickMode||e.altKey||e.shiftKey||e.ctrlKey||e.metaKey||!canvas.width||!canvas.height)return -1;
  const rect=canvas.getBoundingClientRect(),v=viewportFor(canvas.width,canvas.height);
  const sx=rect.width/canvas.width,sy=rect.height/canvas.height;
  return pickCapture(trajectory,viewProjection(camera,v.w,v.h),{
    left:rect.left+v.x*sx,top:rect.top+(canvas.height-v.y-v.h)*sy,width:v.w*sx,height:v.h*sy,
  },e.clientX,e.clientY);
}
canvas.onpointerdown=e=>{
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,startX:e.clientX,startY:e.clientY,moved:false,button:e.button,capture:e.button===0?captureAt(e):-1};
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointerup=e=>{
  if(drag?.id!==e.pointerId)return;
  const d=drag;drag=null;
  if(!d.moved&&d.button===0&&Math.hypot(e.clientX-d.startX,e.clientY-d.startY)<=4){
    if(pickMode||e.altKey)pickSource(e);
    else if(d.capture>=0&&d.capture===captureAt(e)){
      const view=trajectory.captureViews[d.capture];
      auto=false;$('rotate').textContent='自动旋转：关';
      setCamera(view);notifyCamera();notifyChange('capture',{index:d.capture,frameId:view.frame_id});
    }
  }
  publishView(true);
};
canvas.onpointerleave=()=>hoverCapture(-1);
canvas.onpointercancel=()=>{drag=null;publishView(true);};canvas.oncontextmenu=e=>e.preventDefault();
canvas.onpointermove=e=>{
  if(!drag){hoverCapture(captureAt(e));return;}
  if(drag.id!==e.pointerId)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if(Math.hypot(e.clientX-drag.startX,e.clientY-drag.startY)>4)drag.moved=true;
  if((pickMode||e.altKey||drag.capture>=0)&&!drag.moved)return;
  camera=drag.button===2||e.shiftKey?panCamera(camera,dx,dy):rotateCamera(camera,dx,dy);
  hasView=true;drag.x=e.clientX;drag.y=e.clientY;invalidate();publishView();notifyCamera();
};
canvas.onwheel=e=>{e.preventDefault();camera=zoomCamera(camera,e.deltaY);hasView=true;invalidate();publishView();notifyCamera();};
$('method').onchange=e=>load(+e.target.value);$('density').onchange=()=>load(current);$('prev').onclick=()=>load((current+items.length-1)%items.length);$('next').onclick=()=>load((current+1)%items.length);
$('rgb').onclick=()=>setColor(0);$('windowColor').onclick=()=>setColor(1);$('timeColor').onclick=()=>setColor(2);$('size').oninput=e=>{pointSize=+e.target.value;$('sizeval').textContent=pointSize.toFixed(1);invalidate();notifyChange('display',{pointSize});};$('home').onclick=()=>reset({notify:true,publish:true});$('fit').onclick=()=>fitBounds(fullMin,fullMax,{notify:true,publish:true});$('rotate').onclick=()=>{auto=!auto;$('rotate').textContent='自动旋转：'+(auto?'开':'关');last=performance.now();invalidate();};$('dense').onclick=()=>{$('density').value='full';load(current);};
window.onkeydown=e=>{if(e.target.tagName==='SELECT'||e.target.tagName==='INPUT')return;if(studioEmbedded&&(e.key==='ArrowRight'||e.key==='ArrowLeft'||e.key===','||e.code==='Comma'))return;if(e.key==='ArrowRight')$('next').click();if(e.key==='ArrowLeft')$('prev').click();if(e.code==='Space'){e.preventDefault();$('rotate').click();}};
canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();controller?.abort();cache.clear();activeScene=null;lastError='WebGL context lost';$('error').textContent='浏览器图形上下文已丢失。刷新后可选择快速预览。';setViewerState({ready:false,error:'WebGL context lost'});notifyChange('interaction',{error:'WebGL context lost'});});
function setViewerState(state){
  state.effectiveColorMode=effectiveColorMode(colorMode,windowLabelsAvailable(),!!provenance);
  state.nativeWindowIds=nativeWindowIds;state.windowLabelsAvailable=windowLabelsAvailable();
  if(!state.windowLabelsAvailable){state.windows=null;state.windowCounts=null;}
  state.trajectory=trajectoryState(trajectory,trajectoryEnabled);
  state.loadedPoints=state.points;state.visiblePoints=visiblePoints;state.filters=structuredClone(filters);
  state.provenanceAvailable=!!provenance;state.sampleStride=sampleStride;
  state.frameIndexMeaning=provenance?.frame_index_meaning||'原始帧来源未知';
  state.cachedGpuBytes=cache.bytes;state.cacheLimitBytes=cache.limit;state.pointSize=pointSize;state.pickMode=pickMode;
  state.projection=poseOf(camera).projection;state.worldUp=[...sourceWorldUp];
  if(fullMin&&fullMin.every(Number.isFinite)){state.bounds={min:[...fullMin],max:[...fullMax]};state.availableBounds=state.bounds;}
  state.lastPicked=lastPicked?structuredClone(lastPicked):null;
  window.viewerState=state;$('status').dataset.viewerState=JSON.stringify(state);
  if(embedded)parent.postMessage({type:'pointcloud-state',state},location.origin);
}
function publishView(final=false){
  const legacy=legacyCamera(camera);
  updateCameraDataset();
  if(embedded)parent.postMessage({type:'pointcloud-camera',camera:legacy,final},location.origin);
}
window.addEventListener('message',event=>{
  if(!embedded||event.origin!==location.origin||event.source!==parent)return;
  const msg=event.data;
  if(msg?.type==='pointcloud-camera'){
    const c=msg.camera;
    try{
      if(c&&Array.isArray(c.eye)&&Array.isArray(c.target)&&Array.isArray(c.up)){
        camera=normalizePose(c,camera.projection);hasView=true;invalidate();updateCameraDataset();
      }else{
        camera=poseFromLegacy(c,camera.projection);hasView=true;invalidate();updateCameraDataset();
      }
    }catch{}
  }else if(msg?.type==='pointcloud-control'){
    if(msg.clearCache){cache.clear();updateCacheNote();if(window.viewerState)setViewerState({...window.viewerState});notifyChange('display',{cacheCleared:true});}
    if(msg.toggleControls){document.body.classList.toggle('show-controls');notifyChange('display',{toggleControls:true});}
    if(msg.reset){reset({publish:true});}
    if(typeof msg.trajectoryEnabled==='boolean')setTrajectoryEnabled(msg.trajectoryEnabled);
    if([0,1,2].includes(msg.colorMode))setColor(msg.colorMode);
    if(msg.filters)applyFilters(msg.filters,false);
    if(typeof msg.pickMode==='boolean')setPickMode(msg.pickMode);
    if(Number.isFinite(msg.pointSize)){pointSize=Math.max(.6,Math.min(4,msg.pointSize));$('size').value=pointSize;$('sizeval').textContent=pointSize.toFixed(1);invalidate();notifyChange('display',{pointSize});}
    if(msg.method&&items.length){const i=items.findIndex(m=>m.id===msg.method);if(i>=0){if(msg.density==='full'||msg.density==='preview')$('density').value=msg.density;load(i);}}
  }
});
function windowTint(w){
  if(palette[w])return palette[w];
  const h=(w*.61803398875)%1;
  return [0,1,2].map(i=>.35+.60*(.5+.5*Math.cos(2*Math.PI*(h+i/3))));
}
function timeTint(n){const h=(n*.61803398875+.08)%1;return [0,1,2].map(i=>.3+.65*(.5+.5*Math.cos(2*Math.PI*(h+i/3))));}
function rebuildPlan(){
  renderPlan=buildPlan(groups,provenance,sampleStride,filters,colorMode,windowLabelsAvailable());
  visiblePoints=renderPlan.reduce((sum,p)=>sum+p.count,0);
  const loaded=groups.reduce((sum,g)=>sum+g.count,0);
  $('pointCounts').textContent=`载入 ${loaded.toLocaleString()} 点 · 筛选可见 ${visiblePoints.toLocaleString()} 点${sampleStride>1?` · 抽样预览 1/${sampleStride}`:' · 完整密度'}${!provenance?' · 帧来源未知':''}`;
}
function sourceControls(){
  $('fromFrame').value=filters.from;$('toFrame').value=filters.to??'';$('groupSize').value=filters.groupSize;
  const max=provenance?Math.max(...Object.values(provenance.windows).map(w=>w.original_frames-1)):null;
  $('sourceNote').textContent=provenance?`原始帧 0—${max}。帧范围含两端。时间组在每个窗口内从帧 0 划分。${provenance.frame_index_meaning}`:`此 PLY 没有帧来源标签。${windowLabelsAvailable()?'窗口筛选可用。':'窗口编号未提供。'}帧范围与时间组筛选不生效。时间组着色显示 RGB。`;
  for(const id of ['fromFrame','toFrame','groupSize','allGroups','noGroups'])$(id).disabled=!provenance;
  $('timeColor').disabled=!provenance;$('windowColor').disabled=!windowLabelsAvailable();updateColorButtons();
  const root=$('timeGroups');root.replaceChildren();
  if(provenance)for(let n=0;n<=Math.floor(max/filters.groupSize);n++){
    const label=document.createElement('label'),input=document.createElement('input');input.type='checkbox';input.checked=filters.groups===null||filters.groups.includes(n);input.dataset.group=n;
    input.onchange=()=>{const selected=[...root.querySelectorAll('input:checked')].map(e=>+e.dataset.group);applyFilters({...filters,groups:selected},true);};
    label.append(input,` ${n*filters.groupSize}–${Math.min(max,(n+1)*filters.groupSize-1)}`);label.style.borderLeft=`3px solid rgb(${timeTint(n).map(x=>Math.round(x*255)).join(',')})`;root.append(label);
  }
}
function applyFilters(value,publish=false,announce=true){
  if(publish)value={...value,...pendingFilters};
  pendingFilters={};clearTimeout(filterTimer);
  filters=filtersForLabels(value,windowLabelsAvailable());visibility.clear();for(const w of filters.hiddenWindows)visibility.set(w,false);
  sourceControls();windowControls();rebuildPlan();lastPicked=null;$('picked').hidden=true;invalidate();
  if(window.viewerState)setViewerState({...window.viewerState});
  if(publish&&embedded)parent.postMessage({type:'pointcloud-filters',filters},location.origin);
  if(announce)notifyChange('filters',{filters:structuredClone(filters)});
}
function updateColorButtons(){
  const mode=effectiveColorMode(colorMode,windowLabelsAvailable(),!!provenance);
  for(const [i,id] of ['rgb','windowColor','timeColor'].entries())$(id).classList.toggle('active',mode===i);
}
function setColor(mode){
  colorMode=mode;updateColorButtons();rebuildPlan();invalidate();
  if(window.viewerState)setViewerState({...window.viewerState});
  notifyChange('display',{colorMode:effectiveColorMode(colorMode,windowLabelsAvailable(),!!provenance)});
}
function setPickMode(value){pickMode=value;hoverCapture(-1);$('pickMode').checked=value;canvas.style.cursor=value?'crosshair':'';notifyChange('display',{pickMode:value});}
function pickSource(event){
  if(loading)return;
  $('picked').hidden=false;$('pickedBody').replaceChildren();
  try{
    picker??=createPicker(gl,loc.p);
    const rect=canvas.getBoundingClientRect(),ratio=canvas.width/rect.width,viewport=viewportFor(canvas.width,canvas.height);
    const index=picker({plan:renderPlan,matrix:viewProjection(camera,viewport.w,viewport.h),rotation:toColumnMajor(displayMatrix),pointSize:pointSize*ratio,
      x:(event.clientX-rect.left)*ratio,y:canvas.height-1-(event.clientY-rect.top)*ratio,width:canvas.width,height:canvas.height,viewport});
    if(index===null){lastPicked=null;$('pickedBody').textContent='点击附近没有可见点。';$('picked').dataset.source='null';notifyChange('interaction',{picked:null});return;}
    const source=sourceAt(provenance,index,sampleStride),g=groups.find(g=>index>=g.pointStart&&index<g.pointStart+g.count);
    const info=source?frameCatalog.get(`${source.window_id}:${source.frame_id}`):null;
    const data={loadedIndex:index,sourceIndex:index*sampleStride,window_id:source?.window_id??g?.w,frame_id:source?.frame_id??null,...info};
    lastPicked={...data,method:items[current]?.id??null,pickedAt:Date.now()};
    $('picked').dataset.source=JSON.stringify(data);
    const line=text=>{const p=document.createElement('div');p.textContent=text;$('pickedBody').append(p);};
    line(`${windowLabelsAvailable()?'窗口 W'+data.window_id:'窗口编号未提供'} · 原始帧 ${data.frame_id??'未知'}`);
    if(info){
      line(`模型输入帧 ${info.model_input_index??data.frame_id} · 共享前缀 ${provenance.windows[data.window_id].excluded_prefix||0} 帧`);
      if(info.timestamp_ns)line(`时间戳（ns）：${info.timestamp_ns}`);
      if(info.rgb_url){const a=document.createElement('a');a.href=info.rgb_url;a.target='_blank';a.rel='noopener';a.textContent='打开原始 RGB · '+info.rgb_name;$('pickedBody').append(a);}
    }else line('此点缺少原始帧标签。');
    line(`原文件点序 ${data.sourceIndex.toLocaleString()}（从 0 开始）`);
    notifyChange('interaction',{picked:lastPicked});
  }catch(e){lastPicked=null;$('pickedBody').textContent='点选失败：'+e.message;notifyChange('interaction',{picked:null});}
}
$('fromFrame').onchange=()=>applyFilters({...filters,from:Number($('fromFrame').value)},true);
$('toFrame').onchange=()=>applyFilters({...filters,to:$('toFrame').value===''?null:Number($('toFrame').value)},true);
$('groupSize').onchange=()=>applyFilters({...filters,groupSize:Number($('groupSize').value),groups:null},true);
let filterTimer=0,pendingFilters={};
for(const [id,key] of [['fromFrame','from'],['toFrame','to'],['groupSize','groupSize']])$(id).oninput=()=>{
  pendingFilters[key]=key==='to'&&$(id).value===''?null:Number($(id).value);
  if(key==='groupSize')pendingFilters.groups=null;
  clearTimeout(filterTimer);filterTimer=setTimeout(()=>applyFilters(filters,true),250);
};
$('allGroups').onclick=()=>applyFilters({...filters,groups:null},true);
$('noGroups').onclick=()=>applyFilters({...filters,groups:[]},true);
$('resetFilters').onclick=()=>applyFilters(defaultFilters(),true);
$('trajectoryEnabled').onchange=e=>setTrajectoryEnabled(e.target.checked);
$('pickMode').onchange=e=>setPickMode(e.target.checked);$('closePick').onclick=()=>{$('picked').hidden=true;clearPicked();};
async function init(){
  invalidate();
  try{
    const r=await fetch('/api/catalog',{cache:'no-store'});if(!r.ok)throw Error('目录读取失败 '+r.status);
    manifest=await r.json();items=manifest.methods;cache.limit=Math.max(0,manifest.cache_mib||0)*1048576;updateCacheNote();
    $('appTitle').textContent=manifest.title;document.title=manifest.title;
    $('method').replaceChildren(...items.map((m,i)=>new Option(m.title,i)));
    const bounds=items.map(m=>m.bounds_yup).filter(b=>Array.isArray(b)&&b.length===2&&b.every(v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite)));
    if(bounds.length===items.length){commonBounds=[[0,1,2].map(i=>Math.min(...bounds.map(b=>b[0][i]))),[0,1,2].map(i=>Math.max(...bounds.map(b=>b[1][i])))];reset();}
    const params=new URLSearchParams(location.search);
    if(params.get('density')==='preview')$('density').value='preview';
    const desired=params.get('method')||manifest.default;
    const index=items.findIndex(m=>m.id===desired);
    await load(index<0?0:index);
  }catch(e){lastError=e.message;$('error').textContent='请通过 serve.py 启动本地工具。'+e.message;$('status').textContent='目录加载失败';}
}
function getDeviceInfo(){
  if(deviceInfo)return deviceInfo;
  const debug=gl.getExtension('WEBGL_debug_renderer_info');
  deviceInfo={webgl:gl.getParameter(gl.VERSION),vendor:debug?gl.getParameter(debug.UNMASKED_VENDOR_WEBGL):gl.getParameter(gl.VENDOR),
    renderer:debug?gl.getParameter(debug.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER),
    maxTextureSize:gl.getParameter(gl.MAX_TEXTURE_SIZE),devicePixelRatio:window.devicePixelRatio||1,
    hardwareConcurrency:navigator.hardwareConcurrency||null};
  return deviceInfo;
}
function renderInfo(){
  const width=canvas.width,height=canvas.height;
  return {frameCount,drawCalls:renderPlan.length,vertices:visiblePoints,loading,autoRotate:auto,width,height,
    viewport:viewportFor(width,height),pointSize,colorMode:effectiveColorMode(colorMode,windowLabelsAvailable(),!!provenance)};
}
function getState(){
  const loaded=groups.reduce((sum,g)=>sum+g.count,0),per=counts(),state=window.viewerState||{};
  return {
    ready:state.ready===true&&!loading,error:lastError,points:loaded,expectedPoints:state.expectedPoints??null,
    id:items[current]?.id??null,mode:state.mode??($('density')?.value??null),method:items[current]?.id??null,sourcePoints:state.sourcePoints??null,
    studioEmbedded,methodSwitchLocked:studioEmbedded,
    visiblePoints,filters:structuredClone(filters),sampleStride,pointSize,pickMode,
    windowLabelsAvailable:windowLabelsAvailable(),
    colorMode:effectiveColorMode(colorMode,windowLabelsAvailable(),!!provenance),
    effectiveColorMode:effectiveColorMode(colorMode,windowLabelsAvailable(),!!provenance),
    windows:windowLabelsAvailable()?Object.keys(per).map(Number):null,windowCounts:windowLabelsAvailable()?per:null,
    bounds:fullMin&&fullMin.every(Number.isFinite)?{min:[...fullMin],max:[...fullMax]}:null,
    availableBounds:fullMin&&fullMin.every(Number.isFinite)?{min:[...fullMin],max:[...fullMax]}:null,
    displayBounds:fullMin&&fullMin.every(Number.isFinite)?{min:[...fullMin],max:[...fullMax]}:null,
    worldUp:[...sourceWorldUp],displayUp:[...Y_UP],projection:poseOf(camera).projection,camera:poseOf(camera),
    render:renderInfo(),device:getDeviceInfo(),lastPicked:lastPicked?structuredClone(lastPicked):null,
    trajectory:trajectoryState(trajectory,trajectoryEnabled),captureViewCount:trajectory?.captureViews?.length??0,provenanceAvailable:!!provenance,
    cache:{bytes:cache.bytes,limit:cache.limit},loading,errorMessage:lastError,
  };
}
function getCamera(){return poseOf(camera);}
function setCamera(pose){
  camera=normalizePose(pose,camera.projection);hasView=true;invalidate();updateCameraDataset();
  return getCamera();
}
function gesture(kind,dx=0,dy=0){
  const pose=applyGesture(kind,dx,dy);notifyCamera();return pose;
}
async function control(options){
  if(!options||typeof options!=='object'||Array.isArray(options))throw Error('control 需要对象');
  if('clearCache' in options){
    if(typeof options.clearCache!=='boolean')throw Error('clearCache 需要布尔值');
    if(options.clearCache){cache.clear();updateCacheNote();if(window.viewerState)setViewerState({...window.viewerState});notifyChange('display',{cacheCleared:true});}
  }
  if('toggleControls' in options){
    if(typeof options.toggleControls!=='boolean')throw Error('toggleControls 需要布尔值');
    if(options.toggleControls){document.body.classList.toggle('show-controls');notifyChange('display',{toggleControls:true});}
  }
  if('reset' in options){
    if(typeof options.reset!=='boolean')throw Error('reset 需要布尔值');
    if(options.reset)reset({publish:true});
  }
  if('trajectoryEnabled' in options){
    if(typeof options.trajectoryEnabled!=='boolean')throw Error('trajectoryEnabled 需要布尔值');
    setTrajectoryEnabled(options.trajectoryEnabled);
  }
  if('colorMode' in options){
    if(!Number.isInteger(options.colorMode)||![0,1,2].includes(options.colorMode))throw Error('colorMode 需要 0、1 或 2');
    setColor(options.colorMode);
  }
  if('pointSize' in options){
    if(!Number.isFinite(options.pointSize)||options.pointSize<=0||options.pointSize>64)throw Error('pointSize 需要 (0, 64] 的有限数');
    pointSize=options.pointSize;$('size').value=Math.max(.6,Math.min(4,pointSize));$('sizeval').textContent=pointSize.toFixed(1);invalidate();notifyChange('display',{pointSize});
  }
  if('pickMode' in options){
    if(typeof options.pickMode!=='boolean')throw Error('pickMode 需要布尔值');
    setPickMode(options.pickMode);
  }
  if('clearPick' in options){
    if(typeof options.clearPick!=='boolean')throw Error('clearPick 需要布尔值');
    if(options.clearPick)clearPicked();
  }
  if('filters' in options){
    if(!options.filters||typeof options.filters!=='object'||Array.isArray(options.filters))throw Error('filters 需要对象');
    applyFilters(options.filters,false);
  }
  let mustLoad=false;
  if('density' in options){
    if(!['full','preview'].includes(options.density))throw Error("density 需要 'full' 或 'preview'");
    $('density').value=options.density;mustLoad=true;
  }
  if('method' in options){
    if(typeof options.method!=='string')throw Error('method 需要字符串');
    if(!manifest)throw Error('目录尚未载入');
    mustLoad=true;
  }
  if(mustLoad){
    if(!manifest||!items.length)throw Error('目录尚未载入');
    let index=current;
    if(options.method!==undefined){index=items.findIndex(m=>m.id===options.method);if(index<0)throw Error('未知 method：'+options.method);}
    const result=await load(index);
    if(!result.ok)throw Error(result.aborted?'载入被新的命令取代':result.error||'载入失败');
  }
  return getState();
}
window.studioPort={getState,getCamera,setCamera,setCaptureViews,gesture,control,getCanvas:()=>canvas};
new ResizeObserver(()=>invalidate()).observe(canvas);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)invalidate();});
if($('clearCache'))$('clearCache').onclick=()=>{cache.clear();updateCacheNote();if(window.viewerState)setViewerState({...window.viewerState});notifyChange('display',{cacheCleared:true});};
init();
