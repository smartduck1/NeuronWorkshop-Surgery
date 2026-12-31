/* Neuron Workshop 208. Small, local file engine for browsers and Node.
   Pure JavaScript. Source blobs stay read-only. New files are assembled from
   slices and exact stored bytes. No requests, script loading or eval. */
(function (root) {
"use strict";
const chunk = 4 * 1024 * 1024;
const encoder = new TextEncoder(), decoder = new TextDecoder("utf-8", {fatal:true});
const hex = a => Array.from(a, n => n.toString(16).padStart(2,"0")).join("");
const own = (a,k) => Object.prototype.hasOwnProperty.call(a,k);
const object = a => a && typeof a === "object" && !Array.isArray(a);
function requireOK(ok, message) { if (!ok) throw new Error(message); }
function uint(n, label="position", max=Number.MAX_SAFE_INTEGER) {
  requireOK(Number.isSafeInteger(n) && n>=0 && n<=max, "Invalid "+label); return n;
}
function number(x) {requireOK(Number.isFinite(x),"Use finite numbers");return x;}
function checkedKeys(value, required, optional=[]) {
  requireOK(object(value) && required.every(k=>own(value,k)) &&
    Object.keys(value).every(k=>required.includes(k)||optional.includes(k)), "Expected "+[...required,...optional].join(", ")+" with no extra fields");
}
function checkName(value) {
  requireOK(typeof value==="string" && value.length && value.length<=2048 &&
     !/[\u0000-\u001f\u007f]/.test(value), "Invalid name or label");return value;
}
function digestOK(value) {
  requireOK(typeof value==="string" && /^[0-9a-f]{64}$/i.test(value),"A 64-digit SHA-256 pin is required");
  return value.toLowerCase();
}
function parse(text) {
  // Reject duplicate keys, including aliases spelled with JSON escape sequences.
  requireOK(typeof text==="string" && text.length<=64*1024*1024,"Invalid or oversized JSON");
  let pos=0,count=0;
  const skip=()=>{while(/[\x20\x0a\x0d\x09]/.test(text.charAt(pos)))pos++;};
  const string=()=>{
    const start=pos;
    requireOK(text[pos++]==='"',"Expected a string");
    while(pos<text.length){
      const c=text[pos++];
      if(c==='"')return JSON.parse(text.slice(start,pos));
      if(c==='\\')pos++;
    }
    throw Error("Unclosed JSON string");
  };
  function read(depth){
    requireOK(depth<=56 && ++count<=4000000,"JSON too large or deeply nested");
    skip();
    if(text[pos]==='"')return string();
    if(text[pos]==="["||text[pos]==="{"){
      const list=text[pos++]==="[", end=list?"]":"}", v=list?[]:Object.create(null);
      skip();
      if(text[pos]!==end)for(;;){
        if(list)v.push(read(depth+1));
        else{
          const k=string();
          requireOK(!own(v,k),"Duplicate key "+k.slice(0,64)); skip();
          requireOK(text[pos++]===":","Missing colon in JSON");
          v[k]=read(depth+1);
        }
        skip();
        if(text[pos]!==",")break;
        pos++;skip();
      }
      requireOK(text[pos++]===end,"Invalid JSON field or delimiter");
      return v;
    }
    const start=pos;
    while(pos<text.length && /[0-9eE+.\-falstrun]/.test(text[pos]))pos++;
    const v=JSON.parse(text.slice(start,pos));
    return typeof v==='number'?number(v):v;
  }
  const result=read(0);skip();requireOK(pos===text.length,"Additional JSON content");
  return result;
}
function canon(v,binary=false){
  if(binary&&typeof v==="number"){
    const bytes=new Uint8Array(8);
    dataview(bytes).setFloat64(0,number(v)===0?0:v);
    return "N"+hex(bytes);
  }
  if(Array.isArray(v))return "["+v.map(x=>canon(x,binary)).join(",")+"]";
  if(object(v))return "{"+Object.keys(v).sort().map(k=>JSON.stringify(k)+":"+canon(v[k],binary)).join(",")+"}";
  return JSON.stringify(v);
}
async function read(file,start,length) {
  uint(file.size,"file size");uint(start,"offset");
  uint(length,"read length");uint(start+length,"file range",file.size);
  const b = new Uint8Array(await file.slice(start,start+length).arrayBuffer());
  requireOK(b.length===length,"The source file changed or was truncated");return b;
}
const dataview=a=>new DataView(a.buffer,a.byteOffset,a.byteLength);
const rotate=(x,n)=>(x>>>n)|(x<<(32-n));
const K=new Uint32Array([
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
]);
class SHA256 {
  constructor() {
    this.h=new Uint32Array([0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19]);
    this.tail=new Uint8Array(64);this.size=0;this.w=new Uint32Array(64);
  }
  block(data,pos){
    const w=this.w,H=this.h;
    for(let i=0;i<16;i++,pos+=4)w[i]=data[pos]<<24|data[pos+1]<<16|data[pos+2]<<8|data[pos+3];
    for(let i=16;i<64;i++){
      const x=w[i-15],y=w[i-2];
      w[i]=w[i-16]+(rotate(x,7)^rotate(x,18)^(x>>>3))+w[i-7]+(rotate(y,17)^rotate(y,19)^(y>>>10));
    }
    let a=H[0],b=H[1],c=H[2],d=H[3],e=H[4],f=H[5],g=H[6],h=H[7];
    for(let i=0;i<64;i++){
      const u=(h+(rotate(e,6)^rotate(e,11)^rotate(e,25))+((e&f)^(~e&g))+K[i]+w[i])|0;
      const v=((rotate(a,2)^rotate(a,13)^rotate(a,22))+((a&b)^(a&c)^(b&c)))|0;
      h=g;g=f;f=e;e=(d+u)|0;d=c;c=b;b=a;a=(u+v)|0;
    }
    H[0]+=a;H[1]+=b;H[2]+=c;H[3]+=d;H[4]+=e;H[5]+=f;H[6]+=g;H[7]+=h;
  }
  update(data){
    const rem=this.size%64;
    this.size=uint(this.size+data.length,"hash length");
    let p=0;
    if(rem){
      p=Math.min(data.length,64-rem);
      this.tail.set(data.subarray(0,p),rem);
      if(p+rem<64)return this;
      this.block(this.tail,0);
    }
    for(;p+64<=data.length;p+=64)this.block(data,p);
    if(p<data.length)this.tail.set(data.subarray(p));
    return this;
  }
  finish(){
    const len=this.size%64,pad=new Uint8Array(len<56?64:128);
    pad.set(this.tail.subarray(0,len));pad[len]=128;
    dataview(pad).setBigUint64(pad.length-8,BigInt(this.size)*8n);
    for(let p=0;p<pad.length;p+=64)this.block(pad,p);
    const out=new Uint8Array(32),v=dataview(out);
    this.h.forEach((x,i)=>v.setUint32(i*4,x));return out;
  }
}
const hashBytes=a=>new SHA256().update(a).finish();
const hashJSON=v=>hex(hashBytes(encoder.encode(canon(v,true))));
async function hash(blob,progress,label="Checking file"){
  const sha=new SHA256();
  for(let i=0;i<blob.size;i+=chunk){
    const n=Math.min(chunk,blob.size-i);
    sha.update(await read(blob,i,n));
    if(progress)await progress(label,i+n,blob.size);
  }
  return hex(sha.finish());
}
const kindBytes={F64:8,F32:4,F16:2,BF16:2,BOOL:1,U8:1,I8:1,U16:2,I16:2,U32:4,I32:4,I64:8,U64:8,F8_E4M3:1,F8_E5M2:1,F8_E8M0:1};
const editable=type=>["F16","BF16","F32","F64"].includes(type);
function shapeSize(shape) {
  requireOK(Array.isArray(shape)&&shape.length<=32,"Invalid rank");
  return shape.reduce((n,d)=>uint(n*uint(d,"dimension"),"shape"),1);
}
function slot(name,dtype,shape,start,end) {
  checkName(name);uint(start,"tensor start");uint(end,"tensor end");
  requireOK(typeof dtype==="string"&&own(kindBytes,dtype),"Unsupported data type");
  const count=shapeSize(shape),width=kindBytes[dtype];
  requireOK(uint(width*count,"tensor size")===end-start,"Wrong byte count for "+name);
  return Object.freeze({name,dtype,shape:Object.freeze([...shape]),width,count,start,end,editable:editable(dtype)&&count>0});
}
function mapSlots(slots,file,first=null){
  requireOK(slots.length>0 && slots.length<=500000,"No tensors or too many entries");
  let offset=first??0;
  const table=new Map();
  for(const item of slots.sort((a,b)=>a.start-b.start||a.end-b.end)){
    requireOK(item.start>=offset&&item.end<=file.size&&(first==null||item.start===offset),
        "Out-of-range, overlapping or incomplete tensor data");
    requireOK(!table.has(item.name),"Duplicate tensor");
    table.set(item.name,item);offset=item.end;
  }
  if(first!=null)requireOK(offset===file.size,"Trailing tensor data");
  return table;
}
async function inspect(file,map=null){
  uint(file.size,"file size");
  if(map){
    checkedKeys(map,["format","tensors"]);
    requireOK(map.format==="workshop.binary.v1"&&object(map.tensors),"Use a Workshop v1 map for one file");
    const names=new Set();
    const slots=Object.entries(map.tensors).map(([k,v])=>{
      checkedKeys(v,["file","offset","dtype","shape"]);
      checkName(v.file);names.add(v.file);
      requireOK(!v.file.includes("/")&&!v.file.includes("\\")&&!v.file.includes(":")&&v.file!=="."&&v.file!=="..","Use a plain file name");
      const width=own(kindBytes,v.dtype)?kindBytes[v.dtype]:0;
      return slot(k,v.dtype,v.shape,v.offset,v.offset+width*shapeSize(v.shape));
    });
    requireOK(names.size===1&&(!file.name||names.has(file.name)),"The map must name the selected file only");
    return {format:"Raw map",slots:mapSlots(slots,file)};
  }
  const prefix=await read(file,0,Math.min(file.size,12)),v=dataview(prefix);
  if(hex(prefix.slice(0,6))==="934e554d5059"){
    requireOK([1,2].includes(prefix[6])&&prefix[7]===0&&prefix.length===12,"Use NPY 1.0 or 2.0");
    const pos=prefix[6]===1?10:12,n=pos===10?v.getUint16(8,true):v.getUint32(8,true);
    uint(n,"array header",65536);
    const hdr=decoder.decode(await read(file,pos,n));
    // Allow only the numeric scalar dictionary produced by NumPy. Never run Python code.
    const match=/^\{\s*'descr'\s*:\s*'([<=|>])([fiu])([1248])'\s*,\s*'fortran_order'\s*:\s*False\s*,\s*'shape'\s*:\s*\(\s*((?:[0-9]+\s*,\s*)*[0-9]*\s*)\)\s*,?\s*\}\s*$/.exec(hdr);
    requireOK(match&&match[1]==="<","Use C-order little-endian NumPy arrays");
    const shape=match[4].split(",").filter(s=>s.trim()).map(Number);
    const dtype=match[2].toUpperCase()+String(Number(match[3])*8);
    return {format:"NPY",slots:mapSlots([slot("array",dtype,shape,pos+n,file.size)],file,pos+n)};
  }
  requireOK(prefix.length>=9 && prefix[8]===123,"Choose SafeTensors, little-endian NPY or supply a raw file map");
  const size=uint(Number(v.getBigUint64(0,true)),"header length",64*1024*1024);
  const info=parse(decoder.decode(await read(file,8,size)));
  requireOK(object(info),"Invalid SafeTensors header");
  const slots=[];
  for(const [k,s] of Object.entries(info)){
    if(k==="__metadata__"){
      requireOK(s===null||object(s)&&Object.values(s).every(x=>typeof x==="string"),"Invalid SafeTensors metadata");
      continue;
    }
    checkedKeys(s,["data_offsets","shape","dtype"]);
    const p=s.data_offsets;
    requireOK(Array.isArray(p)&&p.length===2,"Expected two offsets");
    const item=slot(k,s.dtype,s.shape,8+size+uint(p[0]),8+size+uint(p[1]));
    const head=k.slice(0,k.lastIndexOf(".")+1);
    const table=/(^|\.)(weight_scale_inv|weight\.(nested_)?(quant_map|absmax))$/.test(k);
    const group=/(^|\.)(scales|biases)$/.test(k)&&(own(info,head+"qweight")||info[head+"weight"]?.dtype==="U32");
    slots.push(table||group?Object.freeze({...item,editable:false}):item);
  }
  return {format:"SafeTensors",slots:mapSlots(slots,file,8+size)};
}
function pos(t,index){
  requireOK(Array.isArray(index)&&t.shape.length===index.length,"Select one coordinate per dimension");
  return t.start+t.width*index.reduce((at,v,i)=>at*t.shape[i]+uint(v,"index on axis "+i,t.shape[i]-1),0);
}
function decode(dtype,a,i=0){
  const v=dataview(a);
  if(dtype==="F32")return v.getFloat32(i,true);
  if(dtype==="F64")return v.getFloat64(i,true);
  requireOK(editable(dtype),"This tensor is read-only");
  const bits=v.getUint16(i,true),mant=dtype==="F16"?10:7,bias=dtype==="F16"?15:127;
  const sign=(bits&32768)?-1:1,e=(bits&32767)>>mant,m=bits&((1<<mant)-1);
  if(e===bias*2+1)return m?NaN:sign*Infinity;
  return sign*((e?1:0)+m/(1<<mant))*Math.pow(2,(e||1)-bias);
}
function encode(dtype,value){
  requireOK(editable(dtype),"Only floating-point tensors can be edited");
  const bytes=new Uint8Array(kindBytes[dtype]),v=dataview(bytes);
  number(value);
  if(dtype==="BF16")value=number(Math.fround(value));
  if(dtype==="F64")v.setFloat64(0,value,true);
  else if(dtype==="F32")v.setFloat32(0,value,true);
  else{
    const mant=dtype==="F16"?10:7,bias=dtype==="F16"?15:127;
    const val=Math.abs(value),sign=(value<0||Object.is(value,-0))?0x8000:0;
    let p=val?Math.floor(Math.log2(val)):1-bias;
    if(val&&Math.pow(2,p)>val)p--;
    p=Math.max(p,1-bias);
    requireOK(p<=bias,"Value overflows "+dtype);
    const x=val/Math.pow(2,p-mant),f=Math.floor(x);
    const r=f+Number(x-f>0.5||(x-f===0.5&&(f&1)));
    const bits=((p+bias-1)<<mant)+r;
    requireOK(bits<((bias*2+1)<<mant),"Value overflows "+dtype);
    v.setUint16(0,sign|bits,true);
  }
  requireOK(Number.isFinite(decode(dtype,bytes)),"Value overflows "+dtype);
  return bytes;
}
function unhex(value) {
  requireOK(typeof value==="string"&&/^(?:[0-9a-fA-F]{2})+$/.test(value),"Invalid byte sequence");
  return Uint8Array.from(value.match(/../g),v=>parseInt(v,16));
}
const targetFor=(table,name)=>{
  const t=table.get(name);
  requireOK(t&&t.editable,"Choose an editable tensor");
  return t;
};
function at64(v,i){return uint(Number(v.getBigUint64(i)),"delta offset");}
const magic=[78,87,88,70,69,82,1,0];
function combine(file,spans){
  const parts=[];let start=0;
  for(const span of spans){
    const where=span.offset;
    requireOK(where>=start&&where+span.data.length<=file.size,"Invalid edit extent");
    if(where>start)parts.push(file.slice(start,where));
    parts.push(span.data);start=where+span.data.length;
  }
  if(start<file.size)parts.push(file.slice(start));
  return new Blob(parts,{type:"application/octet-stream"});
}
function makeDelta(size,oldHash,newHash,spans){
  const hdr=new Uint8Array(128),v=dataview(hdr);hdr.set(magic);
  v.setBigUint64(8,BigInt(size));v.setBigUint64(16,BigInt(size));
  hdr.set(unhex(oldHash),24);hdr.set(unhex(newHash),56);
  const parts=[hdr],sum=new SHA256().update(hdr);
  for(const s of spans){
    const head=new Uint8Array(12),view=dataview(head);
    view.setBigUint64(0,BigInt(s.offset));view.setUint32(8,s.data.length);
    const mask=Uint8Array.from(s.data,(b,i)=>b^s.before[i]);
    parts.push(head,mask);sum.update(head).update(mask);
  }
  parts.push(sum.finish());
  return new Blob(parts,{type:"application/octet-stream"});
}
async function transfer(file,patch,pin,{reverse=false,progress}={}){
  pin=digestOK(pin);
  requireOK(typeof reverse==="boolean","Choose a direction");
  requireOK(patch.size>=160&&patch.size<=64*1024*1024,"Use Workshop CLI for patches over 64 MiB");
  const data=await read(patch,0,patch.size),v=dataview(data),end=data.length-32;
  requireOK(pin===hex(hashBytes(data)),"Patch pin does not match");
  requireOK(hex(hashBytes(data.subarray(0,end)))===hex(data.subarray(end)),"Damaged patch");
  requireOK(magic.every((c,i)=>data[i]===c)&&v.getBigUint64(120)===0n,"Invalid delta header");
  const from=at64(v,reverse?16:8),to=at64(v,reverse?8:16),max=Math.max(from,to);
  const a=reverse?56:24,b=reverse?24:56;
  const sourceHash=hex(data.subarray(a,a+32)),targetHash=hex(data.subarray(b,b+32));
  requireOK(file.size===from,"Wrong original size or direction");
  requireOK(sourceHash===await hash(file,progress,"Checking original"),"Wrong original model or direction");
  let pos=0,i=128,count=0;
  const parts=[];
  while(i<end){
    requireOK(i+12<=end,"Incomplete patch range");
    const start=at64(v,i),size=v.getUint32(i+8);i+=12;
    requireOK(++count<=100000&&size>0&&size<=1048576&&start>=pos&&start+size<=max&&i+size<=end,
              "Bad patch extent or too many ranges for the browser");
    if(start>pos){
      requireOK(start<=Math.min(from,to),"Missing length-changing bytes");
      parts.push(file.slice(pos,start));
    }
    const block=data.slice(i,i+size);i+=size;
    const n=Math.max(0,Math.min(from-start,size)),keep=Math.max(0,Math.min(to-start,size));
    if(n){
      const old=await read(file,start,n);
      for(let j=0;j<n;j++)block[j]^=old[j];
    }
    requireOK(!block.subarray(keep).some(Boolean),"Invalid length-changing padding");
    if(keep)parts.push(block.subarray(0,keep));
    pos=start+size;
  }
  requireOK(pos===max||from===to,"Missing patch tail");
  if(pos<to)parts.push(file.slice(pos,to));
  const output=new Blob(parts);
  requireOK(output.size===to&&targetHash===await hash(output,progress,"Checking result"),"Result hash mismatch");
  return {file:output,sha256:targetHash,source:sourceHash,revision:hex(data.slice(88,120)),count};
}
function adjusted(value,op,n){
  number(value);number(n);
  requireOK(["set","add","scale"].includes(op),"Use set, add or scale");
  return number(op==="set"?n:op==="add"?value+n:value*n);
}
const MAX_EDITS=8192;
class Notebook {
  static async open(source,{map=null,progress}={}){
    const schema=map?parse(canon(map)):null;
    const model=await inspect(source,schema);
    const pin=await hash(source,progress,"Identifying original");
    return new Notebook(source,model,pin,schema);
  }
  constructor(file,model,pin,map){
    this.file=file;this.format=model.format;this.tensors=model.slots;this.map=map;this.sha256=pin;
    this.nodes=[];this.head=0;this.edits=new Map();
  }
  lineage(id=this.head){
    uint(id,"checkpoint",this.nodes.length);
    const nodes=[];
    while(id){
      const row=this.nodes[id-1];
      requireOK(row&&row.parent<id,"Invalid parent");
      nodes.push(row);id=row.parent;
    }
    return nodes.reverse();
  }
  checkout(id){
    const state=new Map();
    for(const row of this.lineage(id)){
      for(const edit of row.edits){
        if(edit.original===edit.after)state.delete(edit.offset);
        else state.set(edit.offset,edit);
      }
    }
    this.head=id;this.edits=state;
  }
  async inspect(target,index) {
    const t=targetFor(this.tensors,target),offset=pos(t,index);
    const original=await read(this.file,offset,t.width);
    const stored=this.edits.get(offset)?.after ?? hex(original);
    return {dtype:t.dtype,offset,original:hex(original),before:stored,
            base:decode(t.dtype,original),current:decode(t.dtype,unhex(stored))};
  }
  async preview(target,index,op,value){
    const t=targetFor(this.tensors,target);
    const sample=await this.inspect(target,index);
    const requested=adjusted(sample.current,op,value),bytes=encode(t.dtype,requested);
    return {...sample,requested,after:hex(bytes),stored:decode(t.dtype,bytes),changed:hex(bytes)!==sample.before};
  }
  async stage(label,ops,policy=null) {
    checkName(label);
    requireOK(Array.isArray(ops)&&ops.length>0&&ops.length+this.nodes.reduce((s,n)=>s+n.edits.length,0)<=MAX_EDITS,
              "Choose at least one edit and keep this notebook within "+MAX_EDITS+" coordinates");
    const seen=new Set(),edits=[],parent=this.head;
    for(const op of ops){
      checkedKeys(op,["target","index","op","value"]);
      const {target,index,op:kind,value}=op;
      const a=await this.preview(target,index,kind,value);
      requireOK(a.changed,"This edit rounds to the stored value");
      requireOK(!seen.has(a.offset),"Repeated coordinate in the same step");
      requireOK(!Object.is(value,-0)&&!Object.is(a.stored,-0),"Signed zero is ambiguous in portable JSON");
      seen.add(a.offset);
      edits.push(Object.freeze({target,index:Object.freeze([...index]),op:kind,value,offset:a.offset,
               original:a.original,before:a.before,after:a.after}));
    }
    requireOK(parent===this.head,"The active checkpoint changed during staging");
    const row={label,parent,edits:Object.freeze(edits),id:this.nodes.length+1};
    if(policy!==null){
      checkedKeys(policy,["origin","exclude","validation","limits"]);
      digestOK(policy.origin);
      for(const key of ["exclude","validation"]){
        const a=policy[key];
        requireOK(Array.isArray(a)&&a.length<=500000&&a.every(k=>digestOK(k)===k)&&new Set(a).size===a.length,"Invalid input reservations");
      }
      const reserved=new Set(policy.exclude);
      requireOK(!policy.validation.some(x=>reserved.has(x)),"A case cannot be both training and validation in the same step");
      checkedKeys(policy.limits,[],["collateral","erased","max_abs","max_rounding","rms","relative_norm","changed"]);
      requireOK(Object.values(policy.limits).every(x=>number(x)>=0),"Invalid policy limits");
      row.policy=parse(canon(policy));
    }
    this.nodes.push(Object.freeze(row));
    this.checkout(row.id);
    return row.id;
  }
  save(){
    const payload={type:"workshop.pocket.v1",source:this.sha256,bytes:this.file.size,
                   map:this.map,nodes:[...this.nodes],head:this.head};
    return {...payload,digest:hashJSON(payload)};
  }
  static async resume(file,notebook,progress){
    checkedKeys(notebook,["type","source","bytes","map","nodes","head","digest"]);
    const {digest,...payload}=notebook;
    requireOK(payload.type==="workshop.pocket.v1"&&file.size===payload.bytes&&hashJSON(payload)===digestOK(digest),
              "Wrong file size or notebook checksum");
    const book=await Notebook.open(file,{map:payload.map,progress});
    requireOK(book.sha256===payload.source,"Select the original model used for this notebook");
    requireOK(Array.isArray(payload.nodes)&&payload.nodes.length<=MAX_EDITS,"Invalid history length");
    for(const row of payload.nodes){
      requireOK(object(row)&&Array.isArray(row.edits)&&row.edits.length<=MAX_EDITS,"Invalid checkpoint");
      book.checkout(row.parent);
      const id=await book.stage(row.label,row.edits.map(({target,index,op,value})=>({target,index,op,value})),row.policy??null);
      requireOK(canon(row)===canon(book.nodes[id-1]),"The saved checkpoint does not reproduce its original bytes");
      if(progress&&id%100===0)await progress("Replaying checkpoints",id,payload.nodes.length);
    }
    book.checkout(payload.head);return book;
  }
  changed(){
    return [...this.edits.values()].sort((a,b)=>a.offset-b.offset);
  }
  recipe(){
    const items=this.changed();
    requireOK(items.length,"Choose a checkpoint that changes stored weights");
    const reserved={exclude:new Set(),validation:new Set()};
    for(const row of this.lineage())if(row.policy){
      for(const k of Object.keys(reserved))for(const pin of row.policy[k])reserved[k].add(pin);
    }
    for(const pin of reserved.exclude)reserved.validation.delete(pin);
    const data={};
    for(const k of Object.keys(reserved))if(reserved[k].size)data[k]=[...reserved[k]].sort();
    return {...data,label:"Pocket checkpoint "+this.head,binding:{type:"workshop.pocket.base.v1",source:this.sha256,bytes:this.file.size,map:this.map},edits:items.map(e=>{
      const dtype=this.tensors.get(e.target).dtype;
      return {op:"set",target:e.target,slice:[...e.index],value:decode(dtype,unhex(e.after))};
    })};
  }
  async bake(progress){
    const revision=this.head,changed=this.changed();
    requireOK(changed.length,"Choose a checkpoint that changes stored weights");
    const spans=changed.map(c=>({offset:c.offset,data:unhex(c.after),before:unhex(c.original)}));
    requireOK(this.sha256===await hash(this.file,progress,"Rechecking original"),"Source changed, reopen the original file");
    const output=combine(this.file,spans);
    const h=await hash(output,progress,"Checking baked model");
    requireOK(h!==this.sha256,"No stored change");
    const delta=makeDelta(this.file.size,this.sha256,h,spans);
    const pin=await hash(delta);
    const verified=await transfer(output,delta,pin,{reverse:true,progress});
    requireOK(verified.sha256===this.sha256&&this.head===revision,"Rollback or checkpoint changed");
    return {file:output,sha256:h,delta,pin,source:this.sha256,revision};
  }
}
function fingerprint(t,w){
  const span=dataview(w);
  const values=new Float64Array(t.count);
  for(let i=0;i<t.count;i++){
    const b=i*t.width;
    values[i]=number(t.dtype==="F32"?span.getFloat32(b,true):t.dtype==="F64"?span.getFloat64(b,true):decode(t.dtype,w,b));
  }
  return values;
}
function scoreNetwork(layers,input,patched){
  let active=input;
  for(const l of layers){
    const next=new Float64Array(l.outputs);
    const w=patched?l.weight.edited:l.weight.base;
    const b=l.bias?(patched?l.bias.edited:l.bias.base):null;
    for(let j=0;j<l.outputs;j++){
      let v=0;
      for(let i=0;i<active.length;i++)v+=active[i]*w[l.transpose?i*l.outputs+j:j*active.length+i];
      if(b)v+=b[j];
      number(v);
      if(l.activation==="relu")v=Math.max(0,v);
      else if(l.activation==="tanh")v=Math.tanh(v);
      else if(l.activation==="silu")v/=1+Math.exp(Math.max(-700,Math.min(700,-v)));
      next[j]=number(v);
    }
    active=next;
  }
  let best=0;
  for(let j=1;j<active.length;j++)if(active[j]>active[best])best=j;
  return best;
}
async function trial(book,runner,panel,progress){
  checkedKeys(runner,["type","layers"],["task","trace"]);
  requireOK(runner.type==="dense"&&(runner.task??"class")==="class"&&Array.isArray(runner.layers)&&runner.layers.length&&runner.layers.length<=64,
            "Use a dense classification runner with one to 64 layers");
  checkedKeys(panel,["cases"],["version","split","name","repeats","batches"]);
  requireOK((panel.version??1)===1&&Array.isArray(panel.cases)&&panel.cases.length&&panel.cases.length<=10000,
            "Supply 1 to 10,000 classification cases");
  const layers=[],weights=new Map(),revision=book.head,changes=book.changed();
  let values=0,previous=null,total=0;
  async function get(name) {
    if(weights.has(name))return weights.get(name);
    const t=targetFor(book.tensors,name);
    values+=t.count;
    requireOK(values<=4000000,"Local preview limit is four million parameters");
    const raw=await read(book.file,t.start,t.end-t.start);
    const base=fingerprint(t,raw);
    for(const edit of changes)if(edit.target===name){
      const old=raw.subarray(edit.offset-t.start,edit.offset-t.start+t.width);
      requireOK(hex(old)===edit.original,"Weight bytes changed since staging");
      raw.set(unhex(edit.after),edit.offset-t.start);
    }
    const value={shape:t.shape,base,edited:fingerprint(t,raw)};
    weights.set(name,value);
    return value;
  }
  for(const layer of runner.layers){
    checkedKeys(layer,["weight"],["activation","bias","transpose"]);
    const weight=await get(layer.weight),bias=own(layer,"bias")?await get(layer.bias):null;
    const transpose=layer.transpose??false,activation=layer.activation??"linear";
    requireOK(typeof transpose==="boolean" && weight.shape.length===2 &&
              ["linear","relu","tanh","silu"].includes(activation),"Choose linear, relu, tanh or silu and a matrix");
    const [inputs,outputs]=transpose?weight.shape:[weight.shape[1],weight.shape[0]];
    requireOK((!bias||(bias.shape.length===1&&bias.shape[0]===outputs)) &&
              (!previous||inputs===previous),"Incompatible dense layers");
    previous=outputs;total+=inputs*outputs;
    layers.push({weight,bias,inputs,outputs,activation,transpose});
  }
  requireOK(total*panel.cases.length<=80000000,"Use the full Workshop for a panel this large");
  const seen=new Set();
  const result={type:"workshop.pocket.preview.v1",revision,model:book.sha256,notebook:book.save().digest,
    cases:[],baseline:0,candidate:0,gains:0,losses:0,rewrites:0,count:panel.cases.length,
    split:panel.split||"unspecified",runs:1,
    note:"One JavaScript forward pass per branch. Repeats and batch scheduling are for the full Workshop. This preview cannot authorize an evidence-backed bake."};
  for(const row of panel.cases){
    checkedKeys(row,["id","input","accept"],["group"]);
    checkName(row.id);
    requireOK(!seen.has(row.id),"Duplicate case ID");seen.add(row.id);
    requireOK(Array.isArray(row.input)&&row.input.length===layers[0].inputs&&row.input.every(Number.isFinite),
              "Case "+row.id+" needs a vector of length "+layers[0].inputs);
    requireOK(Array.isArray(row.accept)&&row.accept.length&&row.accept.every(x=>Number.isInteger(x)&&x>=0&&x<previous),
              "Expected acceptable class indices for "+row.id);
    const old=scoreNetwork(layers,row.input,false),fresh=scoreNetwork(layers,row.input,true);
    const a=row.accept.includes(old),b=row.accept.includes(fresh);
    const status=!a&&b?"gain":a&&!b?"loss":a&&b&&old!==fresh?"rewrite":b?"retained":"miss";
    result.baseline+=a?1:0;result.candidate+=b?1:0;result.gains+=status==="gain"?1:0;
    result.losses+=status==="loss"?1:0;result.rewrites+=status==="rewrite"?1:0;
    result.cases.push({id:row.id,old,fresh,status});
    if(progress&&result.cases.length%80===0)await progress("Previewing answers",result.cases.length,panel.cases.length);
  }
  requireOK(book.head===revision,"Active checkpoint changed during the preview");return result;
}
const api={inspect,Notebook,trial,transfer,hash,hex,parse,encode,decode,read,hashBytes,hashJSON};
if(typeof module!=="undefined"&&module.exports)module.exports=api;
else Object.defineProperty(root,"NeuronPocket",{value:Object.freeze(api)});
})(globalThis);
