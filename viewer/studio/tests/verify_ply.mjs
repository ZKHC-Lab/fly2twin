import {createReadStream} from 'node:fs';
import {open} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {readHeader, inspectChunk, streamRecords} from '../web/ply-core.mjs';

const path=process.argv[2];if(!path)throw Error('Usage: node tests/verify_ply.mjs /path/full.ply');
const file=await open(path,'r'),head=Buffer.alloc(65536);await file.read(head);await file.close();
const info=readHeader(head),before=createHash('sha256'),after=createHash('sha256'),windows={};
let skip=info.bytes,chunks=0;
async function* input(){
  for await(const data of createReadStream(path,{highWaterMark:1024*1024})){
    const n=Math.min(skip,data.length);skip-=n;before.update(data.subarray(n));yield data;
  }
}
const count=await streamRecords(input(),info.count,async(stage,length)=>{
  const buffer=structuredClone(stage.buffer,{transfer:[stage.buffer]}),bytes=new Uint8Array(buffer,0,length);
  after.update(bytes);const meta=inspectChunk(bytes,true);chunks++;
  for(const r of meta.ranges)windows[r.w]=(windows[r.w]||0)+r.count;
  return structuredClone(buffer,{transfer:[buffer]});
});
const sourceHash=before.digest('hex'),loadedHash=after.digest('hex');assert.equal(sourceHash,loadedHash);
console.log(JSON.stringify({path,count,chunks,windows,sourcePayloadSHA256:sourceHash,loadedPayloadSHA256:loadedHash,byteIdentical:true},null,2));
