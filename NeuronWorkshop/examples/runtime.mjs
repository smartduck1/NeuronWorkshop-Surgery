// A separate, dependency-free runtime for the first-run example.
// Implements one dense classifier in Node. No Workshop Python package or AI framework.
import fs from 'node:fs';
import path from 'node:path';

const requireValue = (test, message) => { if (!test) throw new Error(message); };
const {request, model, request_id} = JSON.parse(fs.readFileSync(0, 'utf8'));
requireValue(request.protocol === 'workshop.inputs.v1', 'protocol version');
const layout = JSON.parse(fs.readFileSync(model, 'utf8'));
const {dtype, shape, file, offset} = layout.tensors.classifier;
const [classes, width] = shape;
requireValue(layout.format === 'workshop.binary.v1' && dtype === 'F32' && shape.length === 2,
             'expected a dense F32 classifier');
requireValue(file === 'weights.bin' && classes >= 2 && width >= 1, 'wrong example model');
const weight = fs.readFileSync(path.join(path.dirname(model), file));
const rows = [];
for (let start = 0; start < request.items.length; start += request.batch_size) {
  const batch = request.items.slice(start, start + request.batch_size);
  const scores = batch.map(({input}) => {
    requireValue(Array.isArray(input) && input.length === width && input.every(Number.isFinite), 'input size');
    return Array.from({length: classes}, (_, i) =>
      input.reduce((sum,x,j) => sum + x * weight.readFloatLE(offset + 4*(i*width+j)), 0));
  });
  scores.forEach((values,i) => {
    requireValue(values.every(Number.isFinite), 'nonfinite score');
    const answer = values.indexOf(Math.max(...values));
    rows.push({id:batch[i].id,answer,stop:'stop',tokens:[answer],
               trace:[{layer:'classifier',values}]});
  });
}
process.stdout.write(JSON.stringify({protocol:'workshop.responses.v1',request:request_id,rows}));
