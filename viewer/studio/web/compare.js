'use strict';
const $=id=>document.getElementById(id), sides=['left','right'];
const cameras={},ready={},states={},pendingCameras=new Map();let catalog,cameraFrame=0;
function send(side,body){$(side+'Frame').contentWindow?.postMessage(body,location.origin);}
function control(body){for(const side of sides)send(side,{type:'pointcloud-control',...body});}
function queueCamera(side,camera){
  pendingCameras.set(side,camera);
  if(!cameraFrame)cameraFrame=requestAnimationFrame(()=>{
    cameraFrame=0;for(const [target,view] of pendingCameras)send(target,{type:'pointcloud-camera',camera:view});pendingCameras.clear();
  });
}
function align(){const camera=cameras.left||cameras.right;if(camera)for(const side of sides)queueCamera(side,camera);}
function link(side){$(side+'Open').href='/?method='+encodeURIComponent($(side).value)+'&density='+$('density').value+'&trajectory='+($('trajectoryEnabled').checked?'1':'0');}
function selection(side){ready[side]=false;link(side);send(side,{type:'pointcloud-control',method:$(side).value,density:$('density').value});}
window.addEventListener('message',event=>{
  if(event.origin!==location.origin)return;
  const side=sides.find(s=>$(s+'Frame').contentWindow===event.source);if(!side)return;
  const msg=event.data;
  if(msg?.type==='pointcloud-camera'){
    cameras[side]=msg.camera;
    if($('sync').checked){const other=side==='left'?'right':'left';cameras[other]=msg.camera;if(msg.final){pendingCameras.delete(other);send(other,msg);}else queueCamera(other,msg.camera);}
  }else if(msg?.type==='pointcloud-filters'){
    if($('syncFilters').checked)send(side==='left'?'right':'left',{type:'pointcloud-control',filters:msg.filters});
  }else if(msg?.type==='pointcloud-state'){
    states[side]=msg.state;ready[side]=msg.state.ready===true;
    document.body.dataset.viewerState=JSON.stringify(states);
    if(ready.left&&ready.right&&$('sync').checked)align();
  }
});
$('syncFilters').onchange=()=>{if($('syncFilters').checked&&states.left?.filters)send('right',{type:'pointcloud-control',filters:states.left.filters});};
$('trajectoryEnabled').onchange=()=>{control({trajectoryEnabled:$('trajectoryEnabled').checked});for(const side of sides)link(side);};
$('pickMode').onchange=()=>control({pickMode:$('pickMode').checked});
$('resetFilters').onclick=()=>control({filters:{from:0,to:null,groupSize:10,groups:null,hiddenWindows:[]}});
$('sync').onchange=()=>{pendingCameras.clear();if($('sync').checked)align();};
$('clearCache').onclick=()=>control({clearCache:true});
$('density').onchange=()=>{for(const side of sides)selection(side);};
$('color').onchange=()=>control({colorMode:+$('color').value});
$('size').oninput=()=>{$('sizeval').textContent=(+$('size').value).toFixed(1);control({pointSize:+$('size').value});};
$('reset').onclick=()=>{send('left',{type:'pointcloud-control',reset:true});if(!$('sync').checked)send('right',{type:'pointcloud-control',reset:true});};
for(const side of sides){
  $(side).onchange=()=>selection(side);
  $(side+'Controls').onclick=()=>send(side,{type:'pointcloud-control',toggleControls:true});
}
async function init(){
  try{
    const r=await fetch('/api/catalog',{cache:'no-store'});if(!r.ok)throw Error('目录读取失败');catalog=await r.json();
    $('title').textContent=catalog.title+' · 并排对比';document.title=$('title').textContent;
    const params=new URLSearchParams(location.search);
    $('trajectoryEnabled').checked=params.get('trajectory')!=='0';
    if(params.get('density')==='preview')$('density').value='preview';
    let index=catalog.methods.findIndex(m=>m.id===catalog.default);if(index<0)index=0;
    for(const [i,side] of sides.entries()){
      $(side).replaceChildren(...catalog.methods.map(m=>new Option(m.title,m.id)));
      const desired=params.get(side)||catalog.methods[(index+i)%catalog.methods.length].id;
      $(side).value=catalog.methods.some(m=>m.id===desired)?desired:catalog.methods[index].id;
      link(side);
      $(side+'Frame').src='/?embed=1&method='+encodeURIComponent($(side).value)+'&density='+$('density').value+'&trajectory='+($('trajectoryEnabled').checked?'1':'0');
      $(side+'Frame').onload=()=>send(side,{type:'pointcloud-control',colorMode:+$('color').value,pointSize:+$('size').value,pickMode:$('pickMode').checked,trajectoryEnabled:$('trajectoryEnabled').checked,...($('syncFilters').checked&&states.left?.filters?{filters:states.left.filters}:{})});
    }
  }catch(error){$('error').textContent=error.message;}
}
init();
