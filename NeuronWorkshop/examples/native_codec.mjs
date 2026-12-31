// Trusted local bridge for an independent JSON classifier. No npm dependencies.
// Accept a tensor exchange request or a Workshop inference request on stdin.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';

const message=JSON.parse(fs.readFileSync(0,'utf8'));
const {model,directory,request_id,protocol,operation,request}=message;
const object=JSON.parse(fs.readFileSync(model,'utf8'));
assert.equal(object.format,'linear-demo-v1');
const {kernel,offset}=object;
const c=kernel.length;
const d=kernel[0].length;
assert(c>1 && d>0 && offset.length===c && kernel.every(row=>row.length===d));
assert([...kernel.flat(),...offset].every(Number.isFinite));
const keys=['projection/kernel','offset'];
function send(value){process.stdout.write(JSON.stringify(value));}
if(protocol==='workshop.codec.v1'){
  assert.equal(message.codec,'linear-v1');
  const map=path.join(directory,'arrays.wsp.json');
  const file=path.join(directory,'arrays.bin');
  if(operation==='read'){
    const values=[...kernel.flat(),...offset];
    const bytes=Buffer.alloc(8*values.length);
    values.forEach((x,i)=>bytes.writeDoubleLE(x,8*i));
    fs.writeFileSync(file,bytes,{flag:'wx'});
    const spec=(pos,shape)=>({offset:pos,file:'arrays.bin',dtype:'F64',shape});
    const tensors={[keys[0]]:spec(0,[c,d]),[keys[1]]:spec(c*d*8,[c])};
    fs.writeFileSync(map,JSON.stringify({format:'workshop.binary.v1',tensors}),{flag:'wx'});
  }else{
    assert.equal(operation,'write');
    const {tensors,format}=JSON.parse(fs.readFileSync(map,'utf8'));
    const bytes=fs.readFileSync(file);
    assert.equal(format,'workshop.binary.v1');
    assert.deepEqual(Object.keys(tensors).sort(),[...keys].sort());
    function select(name,shape){
      const spec=tensors[name];
      assert.deepEqual(spec.shape,shape);
      assert.equal(spec.dtype,'F64');
      assert.equal(spec.file,'arrays.bin');
      const values=Array.from({length:shape.reduce((a,b)=>a*b)},(_,i)=>bytes.readDoubleLE(spec.offset+8*i));
      assert(values.every(Number.isFinite));
      return values;
    }
    const rows=select(keys[0],[c,d]);
    object.kernel=kernel.map((_,i)=>rows.slice(i*d,i*d+d));
    object.offset=select(keys[1],[c]);
    fs.writeFileSync(model,JSON.stringify(object));
  }
  send({protocol,request_id,ok:true});
}else{
  assert.equal(request.protocol,'workshop.inputs.v1');
  const rows=[];
  for(let i=0;i<request.items.length;i+=request.batch_size){
    const batch=request.items.slice(i,i+request.batch_size);
    const scores=batch.map(({input})=>{
      assert(input.length===d && input.every(Number.isFinite));
      return kernel.map((row,k)=>row.reduce((s,w,j)=>s+w*input[j],offset[k]));
    });
    scores.forEach((values,j)=>{
      assert(values.every(Number.isFinite));
      const answer=values.indexOf(Math.max(...values));
      rows.push({id:batch[j].id,answer,stop:'stop',trace:[{layer:'logits',values}]});
    });
  }
  send({protocol:'workshop.responses.v1',request:request_id,rows});
}
