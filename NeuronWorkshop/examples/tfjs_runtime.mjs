// Run trusted, local TensorFlow.js Layers or GraphModel data in another runtime.
// npm install @tensorflow/tfjs in a separate Node project and copy this file there.
// Select "classes" or "arrays" as the last argument to fit the case panel.
import fs from 'node:fs';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';

const check=(x,s)=>{if(!x)throw new Error(s);};
const mode=process.argv[2]??'classes';
const {request,model,request_id}=JSON.parse(fs.readFileSync(0,'utf8'));
check(request.protocol==='workshop.inputs.v1' && ['classes','arrays'].includes(mode),'protocol or mode');
const manifest=JSON.parse(fs.readFileSync(model,'utf8'));
const directory=fs.realpathSync(path.dirname(model));
const raw=[];
const spec=[];
for(const group of manifest.weightsManifest) {
  spec.push(...group.weights);
  for(const file of group.paths){
    const final=fs.realpathSync(path.resolve(directory,file));
    const name=path.relative(directory,final);
    check(name!=='' && name!=='..' && !name.startsWith('..'+path.sep) && !path.isAbsolute(name),'external shard');
    raw.push(fs.readFileSync(final));
  }
}
const bytes=Buffer.concat(raw);
const artifacts={...manifest,weightSpecs:spec,weightData:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length)};
delete artifacts.weightsManifest;
await tf.setBackend('cpu');
const net=manifest.format==='graph-model' ? await tf.loadGraphModel(tf.io.fromMemory(artifacts)):
  await tf.loadLayersModel(tf.io.fromMemory(artifacts));
const rows=[];
try {
  check(net.inputs.length===1,'supply a custom runtime for multi-input models');
  for(let start=0;start<request.items.length;start+=request.batch_size) {
    const batch=request.items.slice(start,start+request.batch_size);
    const answers=tf.tidy(()=>{
      const input=tf.tensor(batch.map(x=>x.input),undefined,net.inputs[0].dtype);
      const output=net.predict(input);
      check(!Array.isArray(output) && output.shape[0]===batch.length,'expected one output per input');
      check(output.dataSync().every(Number.isFinite),'nonfinite output');
      if(mode==='classes')check(output.rank===2 && output.shape[1]>1,'expected class scores');
      return (mode==='classes'?output.argMax(-1):output).arraySync();
    });
    batch.forEach(({id},i)=>rows.push({id,answer:answers[i],stop:'stop'}));
  }
} finally {net.dispose();}
process.stdout.write(JSON.stringify({protocol:'workshop.responses.v1',request:request_id,rows}));
