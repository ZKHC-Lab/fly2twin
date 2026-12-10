import test from 'node:test';
import assert from 'node:assert/strict';
import {prepareTrajectory,trajectoryState} from '../web/trajectory-core.mjs';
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
