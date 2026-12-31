import {createTourPanel} from './studio-tour.mjs';
import {displayRotation} from './points-coords.mjs';
import {cvCamera, repLabels, representations} from './surface-core.mjs';
import {overviewCamera, captureStatus} from './scene-navigation.mjs';

// The document showing the scene owns all state. The local control service only passes messages.
const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const token = new URLSearchParams(location.hash.slice(1)).get('token');
const pageId = crypto.randomUUID();
const sides = new Map();
const frame = () => new Promise(requestAnimationFrame);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const events = [];
const manifests = new Map();
let catalog, layout = 'single', active = 'left', tour, sequence = 0, humanVersion = 0;
let cameraSync = true, filterSync = true, drawer = null, startupError = null, initialized = false;
const labels = {gesture:'移动相机',camera:'设置视角',select:'切换结果',layout:'改变布局',sync:'联动设置',filters:'来源筛选',display:'显示设置',snapshot:'保存画面','tour-play':'播放路径','tour-pause':'暂停路径','tour-seek':'定位路径','tour-set':'载入路径','tour-generate':'生成路径',interaction:'手动操作',focus:'选择视口'};
const report = e => { const box=$('error'); box.textContent=String(e?.message || e); box.hidden=false; };
Object.assign(labels, {'tour-capture':'定位采集机位','tour-keyframe':'编辑路径点','tour-reset':'清空路径','capture':'跳到采集点'});
$('error').onclick=()=>$('error').hidden=true;
const safely = fn => (...args) => Promise.resolve().then(()=>fn(...args)).catch(report);
let apiTourDepth=0, sessionClosing=false, sourceImage=null;
const sideName = key => key === 'left' ? 'A' : 'B';
let notice=null, noticeTimer=0;
const actionText=(action,args={})=>{
  if(action==='display'&&'queryIndex' in args)return `跳至查询机位 #${args.queryIndex}`;
  if(action==='gesture')return {rotate:'旋转镜头',pan:'平移镜头',zoom:'缩放镜头'}[args.kind]||'移动镜头';
  return labels[action]||action;
};
function signal(actor,what,p){
  const box=$('operator-notice'), now=Date.now();
  const text=`${actor==='ai'?'AI':'你'}正在${what}${p?' · '+sideName(p.id)+' 栏':''}`;
  const repeat=notice?.text===text&&notice?.actor===actor&&now-notice.at<700;
  notice={actor,text,at:now,side:p?.id??null};
  box.dataset.actor=actor;if(box.textContent!==text)box.textContent=text;box.hidden=false;
  clearTimeout(noticeTimer);noticeTimer=setTimeout(()=>{box.hidden=true;},2400);
  if(!repeat)record(actor,'operation-start',p,{text,what});
}
function isObservation(action,args){return ['state','events','tour-get'].includes(action)||(action==='camera'&&!args.view&&!args.camera&&!args.pose);}
function record(actor, action, pane, detail={}) {
  const item={seq:++sequence, at:new Date().toISOString(),actor,action,side:pane?.id||null,asset:pane?.asset?.id||null,detail};
  events.push(item); if(events.length>256)events.shift();
  const text=`${actor==='ai'?'AI':actor==='human'?'人工':'工作台'} · ${action==='operation-start'?detail.what:(labels[action]||action)}${pane?' · '+sideName(pane.id):''}`;
  $('activity').textContent=text;
  const li=document.createElement('li'); li.textContent=`${item.at.slice(11,19)}Z　${text}`;
  $('history').prepend(li); while($('history').children.length>7)$('history').lastChild.remove();
  return item;
}
function eventSlice(args) {
  const since=args.since??0;
  if(!Number.isSafeInteger(since)||since<0)throw Error('since 需要非负整型序号');
  const rows=events.filter(row=>row.seq>since).slice(0,48);
  return {pageId,events:rows,since:rows.at(-1)?.seq??sequence,truncated:since>sequence||Boolean(events.length&&since<events[0].seq-1)};
}
function setActive(id) {
  if(!sides.has(id))throw Error('这个视口没有打开');
  active=id;const p=sides.get(id);
  for(const side of sides.values())side.el.classList.toggle('selected',side.id===id);
  $('active-side').value=id;refreshPanel();
  tour?.refresh();
}
function port(p){return p?.iframe?.contentWindow?.studioPort;}
function actual(p){try{return port(p)?.getState()??{};}catch{return {};}}
function camera(p){try{return port(p)?.getCamera()??null;}catch{return null;}}
function required(id=active){const p=sides.get(id);if(!p)throw Error(`未打开视口 ${id}`);if(!p.ready||!port(p)||!actual(p).ready)throw Error(p.error||'画面尚未就绪');return p;}
const options = (el,rows)=>el.replaceChildren(...rows.map(([v,s])=>new Option(s,v)));
const others = p => [...sides.values()].filter(o=>o!==p&&o.ready&&port(o));
function propagate(p,c){if(cameraSync&&c)for(const o of others(p))port(o).setCamera(c);}
function manual(p){
  humanVersion++;
  if(p&&active!==p.id){setActive(p.id);record('human','focus',p,{active:p.id});}
  tour?.manualInteraction();
}
function trackCamera(p){
  if(!p.ready||p.suppress||!sides.has(p.id)||sides.get(p.id)!==p)return;
  const pose=camera(p); if(!pose)return;
  // Never feed externally applied poses back. Renderers emit only locally initiated camera changes.
  propagate(p,pose);
  refreshLocation(p,pose);
  const now=performance.now();
  if(now-(p.lastCameraEvent??-1000)>250){p.lastCameraEvent=now;record('human','camera',p,{camera:pose});}
  clearTimeout(p.finalTimer); p.finalTimer=setTimeout(()=>{if(sides.get(p.id)===p&&p.ready&&!p.suppress)record('human','camera',p,{camera:camera(p),final:true});},160);
}
function newPane(id){
  const el=$('pane-template').content.firstElementChild.cloneNode(true);
  const p={id,el,seq:0,ready:false,asset:null,rep:null,iframe:null,error:null,suppress:0,settings:{},capture:[]};
  p.pick=el.querySelector('.asset');p.type=el.querySelector('.representation');p.wait=el.querySelector('.waiting');p.meta=el.querySelector('.meta');
  const letter=el.querySelector('.letter');letter.textContent=sideName(id);letter.onclick=()=>{manual(p);record('human','focus',p);};
  options(p.pick,catalog.assets.map(a=>[a.id,a.title]));
  p.pick.onchange=safely(()=>{manual(p);return perform('select',{side:id,asset:p.pick.value},'human');});
  p.type.onchange=safely(()=>{manual(p);return perform('select',{side:id,asset:p.asset.id,representation:p.type.value},'human');});
  sides.set(id,p);$('viewports').append(el);return p;
}
function unmount(p){if(sourceImage?.side===p.id)void showSource(p,false);p.seq++;p.ready=false;clearTimeout(p.finalTimer);p.iframe?.remove();p.el.remove();sides.delete(p.id);}
function defaultRep(a){return representations(a)[0];}
function stats(p){const s=actual(p), render=s.render||s.renderState||{};return {scene:p.asset?.title,asset:p.asset?.id,representation:p.rep,ready:!!p.ready&&s.ready===true,error:p.error||s.error||null,camera:p.ready?camera(p):null,renderer:s,...(p.rep==='points'?{drawn:render.vertices}:{}),settings:{...p.settings}};}
function getState(){const entries=[...sides.values()].map(p=>[p.id,stats(p)]);return {schema:'viewer-state/v1',pageId,seq:sequence,lastNotice:notice?{...notice}:null,visible:!document.hidden,focused:document.hasFocus(),sourceImage,layout,active,sync:{camera:cameraSync,filters:filterSync},drawer,clean:document.body.classList.contains('clean'),ready:initialized&&!startupError&&entries.length>0&&entries.every(([,s])=>s.ready),error:startupError,sides:Object.fromEntries(entries),tour:tour?.state()??null};}
function mutatePort(p,op){p.suppress++;try{return op(port(p));}finally{p.suppress--;}}
function hook(p){
  const w=p.iframe.contentWindow;if(p.bound===w.document)return;p.bound=w.document;
  const input=e=>{if(!e.isTrusted)return;signal('human',e.type==='wheel'?'使用滚轮':e.type==='keydown'?'使用键盘':'操作视口',p);manual(p);};
  w.document.addEventListener('pointermove',e=>{if(e.isTrusted&&e.buttons)signal('human','操作视口',p);},{capture:true,passive:true});
  for(const type of ['pointerdown','wheel','keydown'])w.document.addEventListener(type,input,{capture:true,passive:true});
  w.document.addEventListener('pointerup',()=>{if(p.ready&&!p.suppress)record('human','interaction',p,{camera:camera(p),final:true});},{passive:true});
  w.document.addEventListener('keydown',e=>{if(e.key==='Escape')closeClean();});
  w.document.addEventListener('click',e=>{
    if(!e.target.closest?.('#picked a'))return;
    e.preventDefault(); if(e.isTrusted)perform('display',{side:p.id,sourceImage:true},'human').catch(report);
  });
  w.addEventListener('studio-camera',()=>trackCamera(p));
  w.addEventListener('studio-change',e=>{if(!p.ready||p.suppress||p!==sides.get(p.id))return;
    const s=actual(p);
    if(e.detail?.kind==='capture'&&active===p.id){
      tour?.selectCapture(e.detail.index);
      void leaveOverview(p).catch(report);
    }
    if(p.rep==='points'&&s.id&&p.asset.points!==s.id){const a=catalog.assets.find(a=>a.points===s.id);if(a){p.asset=a;chooseRep(p,a,'points');tour?.onSceneChange();}}
    refreshPanel();record('human',String(e.detail?.kind||'interaction'),p,{...e.detail,picked:s.lastPicked??null,mode:s.mode??s.quality,filters:s.filters??null});});
}
function chooseRep(p,a,rep){p.pick.value=a.id;options(p.type,representations(a).map(r=>[r,repLabels[r]]));p.type.value=rep;p.type.disabled=p.type.options.length<2;}
async function waitForPane(p,gen){
  const until=performance.now()+180000;
  while(performance.now()<until){
    if(gen!==p.seq||sides.get(p.id)!==p)throw Error('视口加载已取消');
    const w=p.iframe.contentWindow, api=port(p),s=actual(p);
    if(s.error||w?.viewerBlocked)throw Error(s.error||'浏览器没有硬件图形加速');
    if(api&&s.ready&&(p.rep!=='points'||s.id===p.asset.points))return;
    const err=w?.document?.getElementById('error');
    if(err&&!err.hidden&&err.textContent.trim()&&w.document.defaultView.getComputedStyle(err).display!=='none')throw Error(err.textContent.trim());
    await sleep(40);
  }throw Error('等待视口超时：数据尚未绘制');
}
async function select(p,assetId,rep,opts={}){
  const a=catalog.assets.find(a=>a.id===assetId);if(!a)throw Error(`没有登记结果 ${assetId}`);
  rep=rep??(a===p.asset?p.rep:defaultRep(a));
  if(!representations(a).includes(rep))throw Error('此输入没有所选表示');
  const before=p.asset?.id, previous=p.rep, saved=p.ready&&(before===a.id||p.asset?.frame===a.frame&&previous==='points'&&rep==='points')?camera(p):null;
  if(opts.keep!==false&&p.ready&&p.asset===a&&p.rep===rep)return;
  if(sourceImage?.side===p.id)await showSource(p,false);
  if(p.asset&&p.asset.id!==a.id)tour?.manualInteraction();
  const gen=++p.seq;p.ready=false;p.error=null;clearTimeout(p.finalTimer);p.wait.hidden=false;p.wait.classList.remove('bad');p.wait.textContent='正在打开 '+a.title;p.meta.textContent='载入中';
  const reuse=previous==='points'&&rep==='points'&&port(p)&&actual(p).ready;
  const savedNavigation = before===a.id && p.previousView;
  const savedMarkers = saved && before===a.id && previous!==rep && a.manifest &&
    (previous==='gaussian'?actual(p).trajectoryEnabled:actual(p).captureViewCount?actual(p).trajectory.enabled:null);
  p.asset=a;p.rep=rep;p.settings=a.surface?{}:{density:'full',pointSize:1.5,colorMode:0,quality:opts.quality||'high'};chooseRep(p,a,rep);
  p.previousView=savedNavigation||null;
  if(before!==a.id){p.capture=[];p.captureFor=null;}
  try{
    if(reuse){await port(p).control({method:a.points,density:'full'});}
    else{
      const url=new URL(a.surface?'/surface.html':rep==='points'?'/points.html':'/viewer/index.html',location.origin);
      const q=a.surface?{asset:a.id,representation:rep}:rep==='points'?{embed:1,method:a.points}:{embed:1,manifest:a.manifest,guided:0,capture:1,quality:opts.quality||'high',fixedResolution:1};
      for(const [k,v] of Object.entries(q))url.searchParams.set(k,v);
      const f=document.createElement('iframe');f.id=p.id+'-frame';f.title=`${sideName(p.id)} · ${a.title} · ${repLabels[rep]}`;f.src=url.href;
      p.el.querySelector('.holder').replaceChildren(f);p.iframe=f;p.bound=null;
    }
    await waitForPane(p,gen);if(gen!==p.seq)throw Error('选择已替换');hook(p);
    await loadCapture(p);if(gen!==p.seq)throw Error('选择已替换');
    if(rep==='points')port(p).setCaptureViews?.(p.capture);
    const other=others(p)[0];if(other&&other.asset.frame!==a.frame&&a!==other.asset&&before!==a.id){cameraSync=false;setSyncWidgets();$('footnote').textContent='不同场景坐标 · 可手动开启相机联动';}
    const ref=opts.follow===false?null:cameraSync?camera(other):null;
    if(ref||saved)port(p).setCamera(ref||saved);
    if(saved&&before===a.id&&previous!==rep&&a.manifest){
      if(rep==='gaussian'&&p.previousView?.active)await port(p).control({navigation:'orbit'});
      if(typeof savedMarkers==='boolean'&&(rep==='gaussian'||actual(p).captureViewCount))
        await port(p).control({trajectoryEnabled:savedMarkers});
    }
    if(rep==='points'&&filterSync){const f=others(p).find(o=>o.rep==='points');if(f&&actual(f).filters)await port(p).control({filters:actual(f).filters});}
    await frame();p.ready=true;p.wait.hidden=true;refreshStatus(p);refreshPanel();tour?.onSceneChange();
    if(active===p.id&&before!==a.id)tour?.selectCapture(captureStatus(camera(p),p.capture,p.limits)?.index);
  }catch(e){if(gen===p.seq&&sides.get(p.id)===p){p.error=String(e.message||e);p.ready=false;p.wait.textContent=p.error;p.wait.classList.add('bad');p.wait.hidden=false;p.meta.textContent='未就绪';}throw e;}
}
function refreshStatus(p){
  if(!p.ready)return;
  const s=actual(p);
  const [count,unit]={points:[s.points,'点'],gaussian:[s.gaussianCount,'高斯'],plane:[s.patchCount,'片'],mesh:[s.faces,'三角面']}[p.rep];
  p.meta.textContent=Number.isFinite(count)?`${count.toLocaleString()} ${unit}`:'就绪';
}
async function setLayout(next){if(!['single','compare'].includes(next))throw Error('layout 仅接受 single / compare');layout=next;const dual=next==='compare';$('viewports').classList.toggle('dual',dual);$('single').setAttribute('aria-pressed',!dual);$('compare').setAttribute('aria-pressed',dual);$('active-side').options[1].disabled=!dual;for(const el of document.querySelectorAll('.sync'))el.hidden=!dual;
  if(!dual&&sides.has('right')){if(tour?.state().side==='right')tour.pause();unmount(sides.get('right'));setActive('left');tour?.onSceneChange();}
  if(dual&&!sides.has('right')){
    const p=newPane('right'),second=catalog.assets[1]||catalog.assets[0];
    const alternate=catalog.assets.length===1?representations(second).find(r=>r!==sides.get('left').rep):null;
    await select(p,second.id,alternate??defaultRep(second));
  }
  refreshPanel();
}
function refreshSurfacePanel(p){
  const {queries}=p.asset.surface, menu=$('query-view');
  $('query-field').hidden=!queries.length;
  if(menu.dataset.asset!==p.asset.id){
    options(menu,[['','跳至机位…'],...queries.map(({frame},i)=>[i,`#${i} · 帧 ${frame}`])]);
    menu.dataset.asset=p.asset.id;
  }
  $('surface-hint').textContent=queries.length?`${queries.length} 个独立查询机位，不作为采集轨迹。`:'网格未附机位，重置后显示整体。';
}
function refreshPanel(){const p=sides.get(active);if(!p)return;const s=actual(p),pts=p.rep==='points';
  $('navigation').hidden=p.rep!=='gaussian';$('navigation').value=s.navigation||'walk';
  $('previous-view').hidden=!p.previousView;$('nearest').disabled=!p.ready||!p.capture.length;
  $('overview').disabled=!p.ready||(!s.bounds&&!p.capture.length);
  $('track').textContent=pts&&!s.captureViewCount?'显示轨迹':'显示采集点';
  $('track').title=pts&&!s.captureViewCount?'仅显示已提供的轨迹线':'显示采集机位；悬停查看帧号，点击恢复原机位';
  $('source').textContent='点云详细设置';$('pick').disabled=!s.provenanceAvailable;
  refreshLocation(p,camera(p));
  $('points-options').hidden=!pts;$('gs-options').hidden=p.rep!=='gaussian';$('active-side').value=active;
  $('surface-options').hidden=!p.asset?.surface;$('track').hidden=!!p.asset?.surface;
  $('sync-filters').disabled=[...sides.values()].some(side=>side.asset?.surface);
  if(p.asset?.surface){refreshSurfacePanel(p);return;}
  if(pts){$('density').value=s.mode||p.settings.density||'full';$('color').value=s.effectiveColorMode??0;$('color').options[1].disabled=!s.windowLabelsAvailable;$('color').options[2].disabled=!s.provenanceAvailable;$('point-size').value=s.pointSize??p.settings.pointSize??1.5;$('source-hint').textContent=s.provenanceAvailable?'可按窗口、原始帧和时间组选点，点击点可回查原图。':s.windowLabelsAvailable?'有窗口编号，未提供逐帧来源。':'未提供逐点来源；不会推测原始帧。';$('pick').setAttribute('aria-pressed',s.pickMode??p.settings.pickMode??false);$('track').disabled=!s.trajectory?.available;$('track').setAttribute('aria-pressed',s.trajectory?.enabled??false);}
  else{$('quality').value=s.quality||p.settings.quality||'high';$('guide').setAttribute('aria-pressed',!!(s.guided??s.guard));$('flight').setAttribute('aria-pressed',!!s.flight);$('track').disabled=!p.capture.length;$('track').setAttribute('aria-pressed',s.trajectoryEnabled??p.settings.trajectoryEnabled??false);}}
function setDrawer(name){drawer=name;$('drawer').hidden=!name;$('inspect-panel').hidden=name!=='inspect';$('tour-panel').hidden=name!=='tour';$('drawer-heading').textContent=name==='tour'?'轨迹工作台':'检查面板';$('inspect-toggle').setAttribute('aria-expanded',name==='inspect');$('tour-toggle').setAttribute('aria-expanded',name==='tour');refreshPanel();}
function closeClean(){if(document.body.classList.contains('clean'))void perform('display',{clean:false},'human').catch(report);}
async function showSource(p,on){
  const dialog=$('photo'),img=$('photo-img');
  if(!on){sourceImage=null;if(dialog.open)dialog.close();return;}
  const picked=actual(p).lastPicked;
  if(!picked?.rgb_url)throw Error('当前选点没有登记原图');
  const url=new URL(picked.rgb_url,location.origin);
  if(url.origin!==location.origin||!url.pathname.startsWith('/image/'))throw Error('原图不是本地登记的资源');
  img.src=url.href;await img.decode();
  sourceImage={side:p.id,asset:p.asset.id,url:url.pathname,window:picked.window_id,frame:picked.frame_id};
  $('photo-title').textContent=`${sideName(p.id)} · 窗口 ${picked.window_id} · 原始帧 ${picked.frame_id}`;
  if(!dialog.open)dialog.showModal();
}
function setClean(on){document.body.classList.toggle('clean',on);$('restore').hidden=!on;}

// Camera poses supplied by manifests use CV optical right/down/forward. Browsable poses use display Y-up.
async function captureOf(asset) {
  if (!asset.manifest) return {views:[],limits:null};
  if (manifests.has(asset.id)) return manifests.get(asset.id);
  const r = await fetch(asset.manifest);
  if (!r.ok) throw Error('采集轨迹不可读');
  const doc = await r.json(), c = doc.capture_corridor;
  if (!Array.isArray(c?.frame_ids)) return {views:[],limits:null};
  const R = displayRotation(doc.world_up ?? doc.coordinates?.world_up ?? [0,0,1]);
  const trained = new Set(c.training_frame_ids);
  const cams = new Map((doc.capture_cameras ?? []).map(row => [row.frame_id,row]));
  const views = [];
  for (const [i,id] of c.frame_ids.entries()) {
    if (!trained.has(id)) continue;
    views.push({...cvCamera(R,c.centers[i],c.rotations_c2w[i],cams.get(id)),frame_id:id});
  }
  const distance=c.recommended_max_distance,angle=c.recommended_max_angle_deg;
  const result={views,limits:Number.isFinite(distance)&&distance>=0&&Number.isFinite(angle)&&angle>=0?{distance,angle}:null};
  manifests.set(asset.id,result);
  return result;
}
function refreshLocation(p,pose){
  if(p.id!==active)return;
  const hint=$('footnote'), status=p.ready&&captureStatus(pose,p.capture,p.limits);
  hint.dataset.outside=String(status?.within===false);
  if(status){
    const text=`最近采集帧 ${status.frame} · ${status.distance.toFixed(2)} 场景单位 · 方向差 ${Math.round(status.angle)}°`;
    hint.textContent=(status.within===false?'偏离采集范围 · ':'')+text;
    hint.title=text+'。方向差含横滚；位置与姿态需同时满足同一采集相机的建议范围，不是画质或通行保证。';
  }else{hint.textContent='本地运行 · 原数据只读';hint.title='';}
  if(drawer==='tour'&&!apiTourDepth)tour?.refresh();
}
function setPose(p,pose){required(p.id);mutatePort(p,api=>api.setCamera(pose));propagate(p,pose);refreshLocation(p,pose);}
async function leaveOverview(p){
  if(!p.previousView?.active)return;
  p.previousView.active=false;
  const opts={};
  if(p.rep==='gaussian')opts.navigation='walk';
  if(p.previousView.track===false&&(p.rep==='gaussian'?p.capture.length:actual(p).trajectory?.available))opts.trajectoryEnabled=false;
  if(Object.keys(opts).length)await control(p,opts);
}
async function navigate(p,action){
  required(p.id);tour?.pause();
  const s=actual(p),original=camera(p),isGS=p.rep==='gaussian';
  const track=isGS?s.trajectoryEnabled:s.trajectory?.enabled;
  let pose,options={};
  if(action==='overview'){
    pose=overviewCamera(s.bounds,p.capture,p.iframe.clientWidth/p.iframe.clientHeight);
    if(!p.previousView?.active)p.previousView={pose:original,mode:s.navigation,track,active:true};
    if(isGS)options.navigation='orbit';
    if(isGS?p.capture.length:s.trajectory?.available)options.trajectoryEnabled=true;
  }else if(action==='previous'){
    if(!p.previousView)throw Error('没有保存的全览前视角');
    pose=p.previousView.pose;
    if(isGS)options.navigation=p.previousView.mode||'walk';
    if(typeof p.previousView.track==='boolean'&&(isGS?p.capture.length:s.trajectory?.available))options.trajectoryEnabled=p.previousView.track;
    p.previousView=null;
  }else if(action==='nearest'){
    const nearest=captureStatus(original,p.capture,p.limits);
    if(!nearest)throw Error('此场景没有采集机位');
    pose=p.capture[nearest.index];
    if(p.id===active)tour?.selectCapture(nearest.index);
    if(isGS)options.navigation='walk';
    if(p.previousView?.active){
      if(p.previousView.track===false)options.trajectoryEnabled=false;
      p.previousView.active=false;
    }
  }else throw Error('无效的视角操作');
  setPose(p,pose);
  if(Object.keys(options).length)await control(p,options);
  refreshPanel();
}
function viewDoc(){
  const st=getState();
  return {schema:'viewer-view/v1',layout,active,sync:st.sync,sides:Object.fromEntries(Object.entries(st.sides).map(([id,s])=>{
    const settings={...s.settings};
    if(s.representation==='points')Object.assign(settings,{density:s.renderer.mode,filters:s.renderer.filters,colorMode:s.renderer.effectiveColorMode,pointSize:s.renderer.pointSize??s.settings.pointSize});
    if(s.representation==='gaussian')Object.assign(settings,{quality:s.renderer.quality,navigation:s.renderer.navigation,trajectoryEnabled:s.renderer.trajectoryEnabled});
    return [id,{asset:s.asset,representation:s.representation,camera:s.camera,settings}];
  }))};
}
const save=(blob,name)=>{const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);};
async function restoreView(doc){
  if(doc.schema!=='viewer-view/v1'||!doc.sides?.left)throw Error('需要 viewer-view/v1 的视图档案');
  const old=cameraSync;cameraSync=false;
  try{
    await setLayout(doc.layout);
    for(const [id,v] of Object.entries(doc.sides)){
      const p=sides.get(id);if(!p)throw Error('视图档案的布局与视口不匹配');
      await select(p,v.asset,v.representation,{quality:v.settings?.quality,follow:false});
      const keys=p.rep==='points'?['density','pointSize','colorMode','filters','pickMode','trajectoryEnabled']:
        p.rep==='gaussian'?['navigation','trajectoryEnabled']:[];
      const opts=Object.fromEntries(Object.entries(v.settings||{}).filter(([k,val])=>val!=null&&keys.includes(k)));
      if(Object.keys(opts).length)await control(p,opts);
      if(v.camera)setPose(p,v.camera);
      p.previousView=null;
    }
    setActive(doc.active||'left');
  }finally{cameraSync=doc.sync?.camera??old;filterSync=doc.sync?.filters??true;setSyncWidgets();}
}
function setSyncWidgets(){$('sync-camera').checked=cameraSync;$('sync-filters').checked=filterSync;}
async function control(p,opts){required(p.id);p.suppress++;try{await port(p).control(opts);if(!p.asset.surface)Object.assign(p.settings,opts);if(opts.quality&&p.bound!==p.iframe.contentDocument){await waitForPane(p,p.seq);hook(p);}refreshStatus(p);refreshPanel();}finally{p.suppress--;}}
async function snapshot(){if(!getState().ready)throw Error('需要等所有可见画面加载完成再截图');await frame();await frame();const areas=[...sides.values()];const rect=$('viewports').getBoundingClientRect();const canvas=document.createElement('canvas');const scale=Math.min(2,devicePixelRatio,4096/Math.max(rect.width,rect.height));canvas.width=Math.max(1,Math.round(rect.width*scale));canvas.height=Math.max(1,Math.round(rect.height*scale));const ctx=canvas.getContext('2d');ctx.scale(scale,scale);ctx.fillStyle='#0b151b';ctx.fillRect(0,0,rect.width,rect.height);
  for(const p of areas){const c=port(p).getCanvas(),cr=c.getBoundingClientRect(),ir=p.iframe.getBoundingClientRect(),pr=p.el.getBoundingClientRect();if(!c.width||!c.height||!cr.width)throw Error('画面像素尚不可用');ctx.drawImage(c,ir.left-rect.left+cr.x,ir.top-rect.top+cr.y,cr.width,cr.height);if(!document.body.classList.contains('clean')){ctx.save();ctx.beginPath();ctx.rect(pr.x-rect.x,pr.y-rect.y,pr.width,p.el.querySelector('header').offsetHeight);ctx.clip();ctx.fillStyle='#14232b';ctx.fillRect(pr.x-rect.x,pr.y-rect.y,pr.width,44);ctx.fillStyle='#a4ead7';ctx.font='15px system-ui';ctx.fillText(`${sideName(p.id)}　${p.asset.title}　·　${repLabels[p.rep]}`,pr.x-rect.x+12,pr.y-rect.y+26);ctx.restore();}}
  if(sourceImage){
    const img=$('photo-img'),r=img.getBoundingClientRect(),d=$('photo').getBoundingClientRect();
    ctx.fillStyle='#080c13bb';ctx.fillRect(0,0,rect.width,rect.height);
    ctx.fillStyle='#101b23';ctx.fillRect(d.left-rect.left,d.top-rect.top,d.width,d.height);
    ctx.fillStyle='#dce8e9';ctx.font='14px system-ui';ctx.fillText($('photo-title').textContent,d.left-rect.left+12,d.top-rect.top+22);
    ctx.drawImage(img,r.left-rect.left,r.top-rect.top,r.width,r.height);
  }
  const state=getState();state.snapshot={width:canvas.width,height:canvas.height,content:'显示区画布，不含浏览器或操作面板'};state.view=viewDoc();return {png:canvas.toDataURL('image/png'),state};}
async function perform(name,args={},actor='ai'){
  if(!args||typeof args!=='object'||Array.isArray(args))throw Error('参数需要 JSON 对象');if(name==='state')return getState();if(name==='events')return eventSlice(args);
  let p=sides.get(args.side||active);if(!p)throw Error('指定的视口不存在');
  if(!isObservation(name,args)){
    const v=humanVersion;signal(actor,actionText(name,args),p);
    // Let the operator see an AI command before the scene changes, even for an instant reset.
    if(actor==='ai'){await sleep(200);if(document.hidden||v!==humanVersion)throw Error('人工已接管或标签页隐藏，动作未开始');}
  }
  let result;
  if(name==='layout'){await setLayout(args.layout??args.mode);}
  else if(name==='select'){await select(p,args.asset??args.id??p.asset.id,args.representation);setActive(p.id);}
  else if(name==='sync'){if(typeof args.camera==='boolean'){cameraSync=args.camera;if(cameraSync&&p.ready)propagate(p,camera(p));}if(typeof args.filters==='boolean'){filterSync=args.filters;if(filterSync&&p.rep==='points'&&p.ready){for(const o of others(p).filter(o=>o.rep==='points'))await control(o,{filters:actual(p).filters});}}setSyncWidgets();}
  else if(name==='gesture'){required(p.id);tour?.pause();const {kind,dx=0,dy=0,duration=320}=args;if(!['rotate','pan','zoom'].includes(kind)||![dx,dy,duration].every(Number.isFinite)||duration<0||duration>5000)throw Error('gesture 需要 rotate/pan/zoom，有限的 dx、dy、duration（0–5000 毫秒）');const ver=humanVersion;const steps=Math.max(1,Math.round(duration/24)),start=performance.now();for(let i=1;i<=steps;i++){if(ver!==humanVersion||document.hidden)throw Error('人工已接管或标签页隐藏，手势已中止');mutatePort(p,api=>api.gesture(kind,dx/steps,dy/steps));propagate(p,camera(p));if(i<steps)await sleep(Math.max(0,start+i*duration/steps-performance.now()));}await frame();}
  else if(name==='camera'){
    if(!args.view&&!args.camera&&!args.pose)return camera(required(p.id));
    tour?.pause(); // An explicit camera write takes precedence over the next playback frame.
    if(args.view)await restoreView(args.view);else setPose(p,args.camera||args.pose);
  }
  else if(name==='filters'){const opts={filters:args.filters??Object.fromEntries(Object.entries(args).filter(([k])=>k!=='side'))};if(p.rep!=='points')throw Error('来源筛选只适用于点云');await control(p,opts);if(filterSync)for(const o of others(p).filter(o=>o.rep==='points'))await control(o,opts);}
  else if(name==='display'){
    const {side,...opts}=args;
    if('viewpoint' in opts){await navigate(p,opts.viewpoint);delete opts.viewpoint;}
    if('queryIndex' in opts&&!p.asset.surface)throw Error('查询机位只适用于表面视口');
    if('sourceImage' in opts){await showSource(p,opts.sourceImage);delete opts.sourceImage;}
    if('drawer' in opts){if(![null,'tour','inspect'].includes(opts.drawer))throw Error('无效面板');if(opts.drawer==='tour')await Promise.all([...sides.values()].filter(v=>v.ready).map(loadCapture));setDrawer(opts.drawer);delete opts.drawer;}
    if('clean' in opts){setClean(!!opts.clean);delete opts.clean;}
    if(Object.keys(opts).length){
      const move=opts.reset||opts.guided||'queryIndex' in opts;
      if(move)tour?.pause();
      await control(p,opts);
      if(move)propagate(p,camera(p));
      if(opts.reset){await leaveOverview(p);p.previousView=null;refreshPanel();}
    }
  }
  else if(name.startsWith('tour-')){required(p.id);await loadCapture(p);apiTourDepth++;try{result=await tour.action(name,args);if(result?.ok===false)throw Error(result.error?.message||String(result.error));}finally{apiTourDepth--;}}
  else if(name==='snapshot'){result=await snapshot();}
  else throw Error(`不支持的动作：${name}`);
  if(!['tour-get'].includes(name))record(actor,name,p,{...(name==='camera'||name==='gesture'?{camera:camera(p)}:{}),...(name==='filters'?{filters:actual(p).filters}:{}),...(name.startsWith('tour-')?{tour:tour.state()}:{}),...(name==='select'||name==='layout'||name==='sync'?{layout,representation:p.rep,active,sync:{camera:cameraSync,filters:filterSync}}:{}),...(name==='display'?{drawer,sourceImage,clean:document.body.classList.contains('clean'),settings:{...p.settings}}:{})});
  return result??getState();}
async function loadCapture(p){
  if(p.captureFor===p.asset.id)return;
  const id=p.asset.id,{views,limits}=await captureOf(p.asset);
  if(p.asset.id!==id)throw Error('生成期间场景已切换');
  p.capture=views;p.captureFor=id;p.limits=limits;
}
function currentInfo(side=active){const p=sides.get(side);if(!p?.ready||!port(p))return null;const s=actual(p);return {side:p.id,asset:p.asset.id,camera:camera(p),captureViews:p.captureFor===p.asset.id?p.capture:[],bounds:s.bounds??s.collisionBounds??null};}
function bindUI(){
  const apply=(id,fn)=>$(id).onclick=safely(fn);const run=(n,a)=>{humanVersion++;$('error').hidden=true;return perform(n,a,'human');};
  apply('single',()=>run('layout',{layout:'single'}));apply('compare',()=>run('layout',{layout:'compare'}));$('sync-camera').onchange=safely(()=>run('sync',{camera:$('sync-camera').checked}));$('sync-filters').onchange=safely(()=>run('sync',{filters:$('sync-filters').checked}));
  apply('inspect-toggle',()=>run('display',{drawer:drawer==='inspect'?null:'inspect'}));
  apply('tour-toggle',()=>run('display',{drawer:drawer==='tour'?null:'tour'}));
  for(const [id,viewpoint] of [['overview','overview'],['nearest','nearest'],['previous-view','previous']])
    apply(id,()=>run('display',{viewpoint}));
  $('navigation').onchange=safely(()=>run('display',{navigation:$('navigation').value}));
  apply('drawer-close',()=>run('display',{drawer:null}));
  $('active-side').onchange=safely(()=>manual(sides.get($('active-side').value)));
  $('query-view').onchange=safely(e=>{
    const value=e.target.value;e.target.value='';
    if(value!=='')return run('display',{queryIndex:Number(value)});
  });
  apply('clean',()=>run('display',{clean:true}));apply('restore',closeClean);
  window.addEventListener('keydown',e=>{if(e.key==='Escape')closeClean();});
  for(const [id,key,parse] of [['density','density',String],['color','colorMode',Number],['point-size','pointSize',Number],['quality','quality',String]])$(id).onchange=safely(()=>run('display',{[key]:parse($(id).value)}));
  apply('home',()=>run('display',{reset:true}));apply('source',()=>run('display',{toggleControls:true}));apply('pick',()=>run('display',{pickMode:$('pick').getAttribute('aria-pressed')!=='true'}));apply('track',()=>run('display',{trajectoryEnabled:$('track').getAttribute('aria-pressed')!=='true'}));apply('flight',()=>run('display',{flight:$('flight').getAttribute('aria-pressed')!=='true'}));apply('guide',()=>run('display',{guided:$('guide').getAttribute('aria-pressed')!=='true'}));
  apply('photo-close',()=>run('display',{side:sourceImage?.side,sourceImage:false}));
  $('photo').addEventListener('cancel',e=>{e.preventDefault();run('display',{side:sourceImage?.side,sourceImage:false}).catch(report);});
  apply('save-view',()=>save(new Blob([JSON.stringify(viewDoc(),null,2)],{type:'application/json'}),'view.json'));apply('open-view',()=>$('view-file').click());$('view-file').onchange=safely(async e=>{const f=e.target.files[0];e.target.value='';if(f){if(f.size>2e6)throw Error('视图 JSON 文件过大');await run('camera',{view:JSON.parse(await f.text())});}});
  apply('snapshot',async()=>{const {png,state}=await run('snapshot',{});const a=document.createElement('a');a.href=png;a.download='scene-view.png';a.click();save(new Blob([JSON.stringify(state,null,2)],{type:'application/json'}),'scene-view.json');});
  window.addEventListener('message',e=>{if(e.origin!==location.origin)return;const p=[...sides.values()].find(p=>p.iframe?.contentWindow===e.source);if(!p||p.rep!=='points'||!p.ready)return;if(e.data?.type==='pointcloud-filters'&&filterSync){for(const o of others(p).filter(o=>o.rep==='points'))control(o,{filters:e.data.filters}).catch(report);}});
}
async function sharedControl(){if(!token)return;const path='/api/control/',query='?token='+encodeURIComponent(token),headers={'X-Viewer-Client':pageId};let lastError='', claimed=false;
  window.addEventListener('pagehide',()=>{sessionClosing=true;void fetch(path+'release'+query,{method:'POST',headers:{...headers,'Content-Type':'application/json'},body:'{}',keepalive:true}).catch(()=>{});},{once:true});
  while(!sessionClosing){try{if(document.hidden&&!claimed){await sleep(300);continue;}const next=await fetch(path+'next'+query+(claimed?'':'&wait=0'),{headers,cache:'no-store'});if(!next.ok){claimed=false;const e=await next.json().catch(()=>({}));throw Error(e.error||`会话 HTTP ${next.status}`);}lastError='';claimed=true;$('connection').textContent='● 同屏协作 · '+pageId.slice(0,4);$('connection').title='当前页面 '+pageId.slice(0,8);if(next.status===204)continue;const cmd=await next.json();let response;
    try{if(document.hidden)throw Error('当前共享页面不可见，请切回此标签页后重试');if(!['state','events','tour-get'].includes(cmd.action)){$('error').hidden=true;$('activity').textContent=`AI 正在${labels[cmd.action]||cmd.action}…`;}const result=await perform(cmd.action,cmd.args||{},'ai');response={id:cmd.id,ok:true,result};}catch(e){response={id:cmd.id,ok:false,error:String(e.message||e)};if(!['state','events'].includes(cmd.action))report(e);}
    const ack=await fetch(path+'result'+query,{method:'POST',headers:{...headers,'Content-Type':'application/json'},body:JSON.stringify(response)});if(!ack.ok)throw Error('会话回执未被接受');
  }catch(e){const msg=String(e.message||e);$('connection').textContent='协作未连接';$('connection').title=msg;if(lastError!==msg){$('activity').textContent=msg;lastError=msg;}await sleep(1200);}}}
window.studio={getState,action:(name,args)=>perform(name,args,'ai'),view:viewDoc};
async function start(){const r=await fetch('/api/catalog',{cache:'no-store'});if(!r.ok)throw Error('无法读取本地场景目录');catalog=await r.json();if(!catalog.assets?.length)throw Error('没有登记场景');
  bindUI();const p=newPane('left');setActive('left');const first=catalog.assets.find(a=>a.id===catalog.default)||catalog.assets[0];
  await select(p,first.id,defaultRep(first));
  tour=createTourPanel($('tour-panel'),{current:currentInfo,apply:(pose,side)=>setPose(required(side||active),pose),notify:(kind,detail)=>{
    const pane=sides.get(detail?.side||active);
    if(kind==='tour-capture'&&pane)void leaveOverview(pane).catch(report);
    if(!apiTourDepth){const actor=detail?.origin==='user'?'human':'system';if(actor==='human'&&kind!=='tour-manual')signal(actor,actionText(kind),pane);record(actor,kind,pane,detail||{});}
  },reportError:report});
  tour.selectCapture(captureStatus(camera(p),p.capture,p.limits)?.index);
  await setLayout(params.get('layout')==='compare'?'compare':'single');initialized=true;$('activity').textContent='已就绪 · 拖动视口或打开「路径点与播放」';
}
document.addEventListener('visibilitychange',()=>{if(document.hidden){humanVersion++;tour?.manualInteraction();}record('system','visibility',null,{visible:!document.hidden});});
void sharedControl();
start().catch(e=>{startupError=String(e.message||e);report(e);});
