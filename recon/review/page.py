# SPDX-License-Identifier: Apache-2.0
"""Template bundled with the Python module, including wheel installs."""

TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>飞境 · 路线复核</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1680px;padding:24px;background:#0d171e;color:#edf4f6;font:15px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,nav,.row,figcaption,#intervals,#directions{display:flex;flex-wrap:wrap;align-items:center;gap:9px}header,figcaption{justify-content:space-between}h1{font-size:24px;margin:0}a,b{color:#72e1cb}small,footer{color:#abc2cc;font-size:14px}
button,select{font:inherit;cursor:pointer;padding:6px 12px;background:#1c3240;border:1px solid #3a5565;color:inherit;border-radius:6px}button:hover,button[aria-pressed=true]{border-color:#6dddc9;color:#86f6dd;background:#193f44}button:disabled{opacity:.45;cursor:default}
nav{margin:16px 0;padding:12px;background:#142631;border-radius:8px}#layer{margin-left:auto}#stamp{flex:1;min-width:240px}#weak,#attention,.alert{color:#ffca72}#unknown{color:#c6d3df}#notice{border-left:3px solid #efb66d;background:#182933;padding:9px 13px;margin:12px 0}
main{display:grid;grid-template-columns:1fr 1fr;gap:18px}figure{margin:0;min-width:0}figcaption{margin:0 0 8px}.box{position:relative;background:#071017;display:grid;place-items:center;aspect-ratio:16/9}.box>*{position:absolute;max-width:100%;max-height:100%}.box span{padding:16px;text-align:center}canvas,img{width:100%;height:100%;object-fit:contain}#photoLink{inset:0}#photoLink img{display:block}
#controls{margin:15px 0 8px}input{accent-color:#72e1cb;min-width:90px;flex:1}#line{display:flex;gap:1px;margin:8px 0 15px}#line button{flex:1;min-width:0;padding:0;border:0;border-radius:1px;height:25px}#line .here{outline:2px solid white;outline-offset:2px;z-index:1}#intervals{margin:8px 0 20px}#intervals button{font-size:14px}footer{border-top:1px solid #28404b;padding:12px 0}
@media(max-width:900px){body{padding:12px}main{grid-template-columns:1fr}#layer{margin:0}button,select{font-size:14px;padding:5px 8px}#line{gap:0}#stamp{min-width:100%}}
select{max-width:100%}#route{max-width:min(100%,24em)}
</style>
<header><h1>飞境　/　路线复核</h1><div><a href="retake.csv">补拍清单</a>　<a href="summary.csv">各方向统计</a></div></header>
<nav><select id="route" aria-label="路线"></select><div id="directions"></div>
<select id="layer" aria-label="显示方式"><option value="graded">三级显示</option><option value="strict">仅看可靠</option><option value="raw">查看未遮罩渲染</option></select></nav>
<div class="row"><span id="stamp"></span><b id="strong"></b><span id="weak"></span><span id="unknown"></span></div>
<div id="notice" role="status"></div>
<main>
<figure><figcaption><b id="title">高斯渲染</b><small id="attention">橙色需复核，斜线是未知，不是空地</small></figcaption><div class="box"><span id="message"></span><canvas hidden id="view"></canvas></div></figure>
<figure><figcaption><b id="refTitle"></b><a id="video" hidden target="_blank" rel="noopener">回看原视频 ↗</a><small id="refHint"></small></figcaption><div class="box"><span id="missing"></span><a id="photoLink" target="_blank" rel="noopener" hidden><img id="photo" alt="该机位原方向的输入图"></a></div></figure>
</main>
<div class="row" id="controls"><button id="prev">上一张渲染</button><input id="slider" aria-label="采样位置" type="range" min="0" value="0"><button id="next">下一张渲染</button></div>
<small id="count"></small><div id="line"></div>
<div class="row"><b>建议补拍</b><small>可看面积低于 80% 的相邻采样点合并。单点单列，点击定位。未采样处不作判断。</small></div><div id="intervals"></div>
<footer>“可靠”指邻域通过严格的多视角深度、方向、置信掩码和颜色检查，仍可能有错。弱观测可作参考。未知也可能是深度冲突或遮挡，不能据此判断可通行。比例按画面网格计算，不是正确率。<br>
<span id="scope"></span>　切换机位或方向后，未遮罩模式会自动退出。图像仅供授权复核。</footer>
<script>
const routes=@@ROUTES@@;
const $=id=>document.getElementById(id), pct=v=>(100*v).toFixed(1)+'%';
const labels={forward:'原方向',side:'右移 0.5 场景单位',turn:'右转 60°',back:'反看 180°'};
const advice={forward:'从相邻位置补拍，先排查位姿异常。',side:'补拍平行路线，注意近处遮挡。',turn:'从斜侧补拍转角。',back:'面向来路补拍，保持相邻画面重叠。'};
let route,mode,rows,index,serial=0;
const stamp=r=>route.simulation?'机位 '+r.frame:r.seconds.toFixed(2)+' 秒';
const btn=(text,fn)=>{const b=document.createElement('button');b.textContent=text;b.onclick=fn;return b};
function draw(image,mask,layer){
  // Complete the overlay offscreen before showing ANY unmasked pixels.
  const c=$('view'), ctx=c.getContext('2d');
  const overlay=document.createElement('canvas');overlay.width=mask.width;overlay.height=mask.height;
  if(image.width!==4*mask.width || image.height!==4*mask.height) throw Error('渲染与证据网格尺寸不符');
  const g=overlay.getContext('2d');g.drawImage(mask,0,0);
  const map=g.getImageData(0,0,mask.width,mask.height), a=map.data;
  for(let i=0;i<a.length;i+=4){
    if(layer==='raw'||a[i]===255){a[i+3]=0;continue}
    if(layer==='graded'&&a[i]===127){a.set([255,156,14,98],i);continue}
    const stripe=(i/4%mask.width+Math.floor(i/4/mask.width))%6===0;
    a.set(stripe?[52,74,88,255]:[15,30,41,255],i);
  }
  g.putImageData(map,0,0);c.width=image.width;c.height=image.height;
  ctx.drawImage(image,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(overlay,0,0,c.width,c.height);c.hidden=false;
}
function adjacent(delta){let i=index+delta;while(rows[i]&&!rows[i].raw)i+=delta;return rows[i]?i:-1}
async function show(i,reset=true){
  const token=++serial,r=rows[i];index=i;$('slider').value=i;
  if(reset&&$('layer').value==='raw')$('layer').value='graded';
  const layer=$('layer').value; $('layer').disabled=!r.raw;
  $('prev').disabled=adjacent(-1)<0;$('next').disabled=adjacent(1)<0;
  [...$('line').children].forEach((b,j)=>b.className=i===j?'here':'');
  $('stamp').textContent=`${stamp(r)}${route.simulation?'':' · 帧 '+r.frame}　${i+1}/${rows.length}`;
  $('strong').textContent='可靠 '+pct(r.strict);$('weak').textContent='弱观测 '+pct(r.graded-r.strict);$('unknown').textContent='未知 '+pct(1-r.graded);
  $('attention').textContent={graded:'橙色需复核，斜线是未知，不是空地',strict:'斜线同时遮住弱观测和未知',raw:'未遮罩，含无可靠依据的内容'}[layer];
  $('title').textContent=layer==='raw'?'原始高斯渲染':'高斯渲染 · '+labels[mode];
  $('notice').textContent=(r.graded<.5?'大部分区域未知，建议暂停该方向漫游。':r.graded<.8?'覆盖不足，建议补拍。':'仍需核对弱观测和未知区域。')+(r.graded<.8?advice[mode]:'')+(mode==='forward'?'':' 右图仅为原方向参考，不是该虚拟视角的对照。');
  $('refTitle').textContent=route.simulation?'原方向 · 仿真参考图':'原方向 · 采集图';
  $('video').hidden=!route.video;
  if(route.video)$('video').href=route.video+'#t='+r.seconds;else $('video').removeAttribute('href');
  $('refHint').textContent=r.ref?'点击打开来源图':'';
  const link=$('photoLink');link.hidden=true;link.removeAttribute('href');$('missing').textContent=r.ref?'载入中…':'该机位未附参考图';
  if(r.ref){
    const photo=$('photo');photo.src=r.ref;
    photo.decode().then(()=>{if(token===serial){link.href=r.ref;link.hidden=false;$('missing').textContent=''}})
      .catch(()=>{if(token===serial)$('missing').textContent='无法打开原方向图，请检查源文件'});
  }
  const c=$('view');c.hidden=true;delete c.dataset.ready;
  $('message').textContent=r.raw?'载入中…':'这里只存了面积统计，没有该机位的渲染和分区图。';
  if(!r.raw)return;
  const image=new Image(),mask=new Image();image.src=r.raw;mask.src=r.mask;
  try{
    await Promise.all([image.decode(),mask.decode()]);if(token!==serial)return;
    draw(image,mask,layer);$('message').textContent='';c.dataset.ready=`${route.name}/${r.n}/${mode}/${layer}`;
  }catch(e){if(token===serial)$('message').textContent='渲染或分区图无法载入：'+e.message}
}
function select(next,anchor){
  mode=next;const view=route.views[mode];rows=view.rows;
  $('slider').max=rows.length-1;$('line').replaceChildren();$('intervals').replaceChildren();
  [...$('directions').children].forEach(b=>b.setAttribute('aria-pressed',b.id===mode));
  rows.forEach((r,i)=>{
    const b=btn('',()=>show(i));b.title=stamp(r)+' · 可看 '+pct(r.graded)+(r.raw?' · 有渲染':' · 仅统计');
    b.setAttribute('aria-label',b.title);b.style.background=r.graded<.5?'#de7666':r.graded<.8?'#e7b15b':'#4bc3ab';$('line').append(b);
  });
  $('count').textContent=`${rows.length} 处采样，${rows.filter(r=>r.raw).length} 处有渲染。点击色条定位。可看面积（可靠＋弱观测）：青 ≥80%，橙 50–80%，红 <50%。`;
  for(const {start,end} of view.alerts){
    const first=rows.slice(start,end+1).findIndex(r=>r.raw);
    const text=stamp(rows[start])+(end===start?' · 单点':' – '+stamp(rows[end])+' · '+(end-start+1)+' 处')+(first<0?' · 仅统计':'');
    $('intervals').append(btn(text,()=>show(start+Math.max(0,first))));
  }
  if(!view.alerts.length)$('intervals').textContent='本方向没有触发补拍提示的采样点。';
  let i=rows.findIndex(r=>r.n===anchor);
  const shifted=i<0&&anchor!=null;
  if(i<0)i=anchor==null?Math.max(0,rows.findIndex(r=>r.raw)):rows.reduce((best,r,j)=>Math.abs(r.n-anchor)<Math.abs(rows[best].n-anchor)?j:best,0);
  show(i);
  if(shifted)$('notice').textContent='该处未采样此方向，已移到最近的采样机位。'+$('notice').textContent;
}
function changeRoute(){
  route=routes[+$('route').value];$('directions').replaceChildren();
  for(const key of Object.keys(route.views)){
    const b=btn(labels[key],()=>select(key,rows[index].n));b.id=key;$('directions').append(b);
  }
  $('scope').textContent=route.simulation?'此路线为独立仿真机位，并非现场实拍。':'参考图可能已经去畸变或缩放。测试图未用于高斯训练，但可能参与位姿与深度估计。场景单位不一定是米。';
  select(Object.keys(route.views)[0]);
}
routes.forEach((r,i)=>$('route').add(new Option(r.label,i)));$('route').onchange=changeRoute;
$('prev').onclick=()=>show(adjacent(-1));$('next').onclick=()=>show(adjacent(1));
$('slider').oninput=()=>show(+$('slider').value);$('layer').onchange=()=>show(index,false);changeRoute();
</script></html>'''
