import test from 'node:test';
import assert from 'node:assert/strict';
import {buildPlan,sourceAt,defaultFilters,filtersForLabels,effectiveColorMode} from '../web/source-core.mjs';
const doc={runs:[[0,3,12,0],[3,7,12,1],[10,2,12,2],[12,4,13,0],[16,9,13,1],[25,2,13,2]]};
function buffers(stride){
  const out=[];let w,last;
  for(let i=0;i<Math.ceil(27/stride);i++){
    w=sourceAt(doc,i,stride).window_id;
    if(!last||last.w!==w||last.count===3){last={w,pointStart:i,count:0};out.push(last);}last.count++;
  }
  return out;
}
function indices(plan){return plan.flatMap(p=>Array.from({length:p.count},(_,i)=>p.group.pointStart+p.first+i));}
test('full and preview filters retain every matching point in original order',()=>{
  for(const stride of [1,2,4,8,30])for(const from of [0,1,2])for(const to of [null,0,1,2])for(const groups of [null,[],[0],[1]])for(const hiddenWindows of [[],[12],[13]]){
    const f={from,to,groupSize:2,groups,hiddenWindows};
    const actual=indices(buildPlan(buffers(stride),doc,stride,f));
    const expected=Array.from({length:Math.ceil(27/stride)},(_,i)=>i).filter(i=>{
      const s=sourceAt(doc,i,stride);return s.frame_id>=from&&(to===null||s.frame_id<=to)&&!hiddenWindows.includes(s.window_id)&&(groups===null||groups.includes(Math.floor(s.frame_id/2)));
    });
    assert.deepEqual(actual,expected,JSON.stringify({stride,f}));
  }
});
test('RGB full-density fast path has exactly one draw per existing buffer',()=>{
  const b=buffers(1),plan=buildPlan(b,doc,1,defaultFilters());assert.equal(plan.length,b.length);
  assert.equal(indices(plan).length,27);
});
test('time colors separate groups without changing points',()=>{
  const b=buffers(1),f={...defaultFilters(),groupSize:1},plan=buildPlan(b,doc,1,f,2);
  assert.deepEqual(indices(plan),indices(buildPlan(b,doc,1,f,0)));
  for(const p of plan)for(let i=p.first;i<p.first+p.count;i++)assert.equal(p.tint,sourceAt(doc,p.group.pointStart+i).frame_id);
});
test('legacy clouds keep window filters and explicitly lack frame lookup',()=>{
  const b=buffers(1),plan=buildPlan(b,null,1,{from:99,to:99,groups:[],hiddenWindows:[12]});
  assert.equal(indices(plan).length,15);assert.equal(sourceAt(null,0),null);
});

test('unlabeled clouds ignore synthetic window 0 in synchronized and inherited filters',()=>{
  const b=[{w:0,pointStart:0,count:4},{w:0,pointStart:4,count:2}],raw={...defaultFilters(),hiddenWindows:[0]};
  assert.deepEqual(indices(buildPlan(b,null,1,raw,1,true)),[]); // Genuine W0 may be hidden.
  assert.deepEqual(indices(buildPlan(b,null,1,raw,1,false)),[0,1,2,3,4,5]); // Even unsanitized controls are safe.
  const switched=filtersForLabels(raw,false);
  assert.deepEqual(switched.hiddenWindows,[]);assert.deepEqual(raw.hiddenWindows,[0]);
  assert.deepEqual(indices(buildPlan(b,null,1,switched,1,false)),[0,1,2,3,4,5]);
  // Repeated compare messages cannot turn the synthetic transfer byte into a label.
  assert.deepEqual(filtersForLabels({...switched,hiddenWindows:[0,3]},false).hiddenWindows,[]);
  assert.deepEqual(filtersForLabels(raw,true).hiddenWindows,[0]);
});
test('color controls fall back to RGB without actual source labels',()=>{
  assert.equal(effectiveColorMode(1,false,false),0);
  assert.equal(effectiveColorMode(2,false,false),0);
  assert.equal(effectiveColorMode(0,false,false),0);
  assert.equal(effectiveColorMode(1,true,false),1);
  assert.equal(effectiveColorMode(2,true,true),2);
});
