// Point labels use contiguous original-file runs. Geometry stays in its original VBO.
export const defaultFilters=()=>({from:0,to:null,groupSize:10,groups:null,hiddenWindows:[]});
export function normalizeFilters(f={}){
  const integer=(v,fallback,min=0)=>Number.isSafeInteger(v)&&v>=min?v:fallback;
  return {from:integer(f.from,0),to:f.to===null?null:integer(f.to,null),
    groupSize:integer(f.groupSize,10,1),
    groups:Array.isArray(f.groups)?[...new Set(f.groups.filter(v=>Number.isSafeInteger(v)&&v>=0))]:null,
    hiddenWindows:Array.isArray(f.hiddenWindows)?[...new Set(f.hiddenWindows.filter(v=>Number.isInteger(v)&&v>=0&&v<=255))]:[]};
}
// Synthetic transfer IDs are not source labels. Keep incoming compare controls harmless.
export function filtersForLabels(rawFilters,hasWindowLabels=true){
  const filters=normalizeFilters(rawFilters);
  if(!hasWindowLabels)filters.hiddenWindows=[];
  return filters;
}
export function effectiveColorMode(mode,hasWindowLabels=true,hasFrameLabels=true){
  return (mode===1&&!hasWindowLabels)||(mode===2&&!hasFrameLabels)?0:mode;
}
export function findRun(runs,index){
  let lo=0,hi=runs.length;
  while(lo<hi){const mid=(lo+hi)>>>1;if(runs[mid][0]+runs[mid][1]<=index)lo=mid+1;else hi=mid;}
  return lo<runs.length&&runs[lo][0]<=index?lo:-1;
}
export function sourceAt(doc,loadedIndex,stride=1){
  if(!doc)return null;
  const sourceIndex=loadedIndex*stride,i=findRun(doc.runs,sourceIndex);
  if(i<0)return null;
  const [, ,window_id,frame_id]=doc.runs[i];
  return {sourceIndex,window_id,frame_id};
}
export function buildPlan(buffers,doc,stride,rawFilters,colorMode=0,hasWindowLabels=true){
  const f=filtersForLabels(rawFilters,hasWindowLabels),hidden=new Set(f.hiddenWindows),selected=f.groups===null?null:new Set(f.groups);
  const plan=[];
  function add(group,first,count,tint){
    if(!count)return;
    const last=plan.at(-1);
    if(last&&last.group===group&&last.first+last.count===first&&last.tint===tint)last.count+=count;
    else plan.push({group,first,count,tint});
  }
  for(const g of buffers){
    if(hidden.has(g.w))continue;
    // Without frame labels, only genuine window labels can be filtered.
    if(!doc){add(g,0,g.count,g.w);continue;}
    const begin=g.pointStart,end=begin+g.count;
    let i=findRun(doc.runs,begin*stride);
    if(i<0)throw Error('点序超出来源标签范围');
    for(;i<doc.runs.length;i++){
      const [start,count,w,frame]=doc.runs[i];
      const first=Math.max(begin,Math.ceil(start/stride)),last=Math.min(end,Math.ceil((start+count)/stride));
      if(first>=end)break;
      if(last<=first)continue;
      if(w!==g.w)throw Error('点云窗口与来源标签不一致');
      const timeGroup=Math.floor(frame/f.groupSize);
      if(frame<f.from||(f.to!==null&&frame>f.to)||(selected&&!selected.has(timeGroup)))continue;
      add(g,first-begin,last-first,colorMode===2?timeGroup:w);
    }
  }
  return plan;
}
