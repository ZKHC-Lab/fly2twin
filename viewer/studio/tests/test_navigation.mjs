import test from 'node:test';
import assert from 'node:assert/strict';
import {captureStatus,overviewCamera} from '../web/scene-navigation.mjs';

const pose=(x,z,frame_id)=>({eye:[x,0,0],target:[x,0,z],up:[0,1,0],frame_id});
test('a near point does not validate a reverse or rolled camera',()=>{
  const limits={distance:.15,angle:15};
  const views=[pose(0,-1,10),pose(1,1,11)];
  const camera=pose(0,1);
  const result=captureStatus(camera,views,limits);
  assert.equal(result.distance,0);assert.equal(result.angle,180);assert.equal(result.within,false);
  assert.equal(captureStatus({...camera,up:[0,-1,0]},[views[1]],{...limits,distance:2}).within,false);
  assert.equal(captureStatus(camera,views,null).within,null);
  assert.equal(captureStatus(camera,[],limits),null);
  views.push(pose(.1,1,13));assert.equal(captureStatus(camera,views,limits).within,true);
  views.push(pose(0,1,14));assert.equal(captureStatus(camera,views,limits).frame,14);
});

test('overview contains all box corners and outlying cameras even in a narrow pane',()=>{
  const min=[-20,-7,-50],max=[30,10,60],views=[pose(110,1,2)];
  const dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0);
  for(const aspect of [.5,2]){
    const {eye,target,up}=overviewCamera({min,max},views,aspect);
    const dir=target.map((v,i)=>v-eye[i]), forward=dir.map(x=>x/Math.hypot(...dir));
    for(const x of [-20,110])for(const y of [-7,10])for(const z of [-50,60]){
      const delta=[x,y,z].map((v,i)=>v-eye[i]), depth=dot(delta,forward),height=dot(delta,up);
      const width=Math.sqrt(Math.max(0,dot(delta,delta)-depth**2-height**2));
      const h=depth*Math.tan(29*Math.PI/180);
      assert.ok(h>0&&Math.abs(height)<h&&width<h*aspect);
    }
  }
  assert.deepEqual(max,[30,10,60]);assert.throws(()=>overviewCamera(null,[],1),/范围/);
});
