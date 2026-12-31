/**
 * Reversible single-file Neuron Workshop delivery. Requires Node.js 18+.
 * node delta.mjs apply   original.bin change.nwd result.bin PATCH_SHA256
 * node delta.mjs reverse result.bin   change.nwd copy.bin   PATCH_SHA256
 *
 * Import applyDelta to use the same function in an existing Node.js host.
 * No subprocesses, services, model packages or npm dependencies.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";

const LIMIT=1<<20;
function check(condition,message) {
  if(!condition) throw new Error(message);
}
function u64(buf,offset) {
  const n=Number(buf.readBigUInt64BE(offset));
  check(Number.isSafeInteger(n),"Unsupported byte length");
  return n;
}
function read(file,n) {
  const buf=Buffer.allocUnsafe(n);
  let at=0;
  while(at<n){
    const size=fs.readSync(file,buf,at,n-at,null);
    check(size>0,"Truncated input");
    at+=size;
  }
  return buf;
}
function write(file,buf) {
  let at=0;
  while(at<buf.length){
    const size=fs.writeSync(file,buf,at,buf.length-at,null);
    check(size>0,"Short write");
    at+=size;
  }
}
function hashFile(name) {
  const hash=createHash("sha256"), fd=fs.openSync(name,"r");
  const block=Buffer.allocUnsafe(LIMIT);
  try {
    for(;;){
      const n=fs.readSync(fd,block,0,LIMIT,null);
      if(!n)break;
      hash.update(block.subarray(0,n));
    }
  } finally { fs.closeSync(fd); }
  return hash.digest("hex");
}
export function applyDelta(source,patch,output,pin,reverse=false) {
  check(typeof reverse==="boolean" && /^[a-f0-9]{64}$/.test(pin),"A lowercase SHA-256 pin is required");
  for(const name of [source,patch])check(fs.lstatSync(name).isFile(),"Select regular files");
  const tmp=fs.mkdtempSync(path.join(path.dirname(path.resolve(output)),".workshop-"));
  const stage=path.join(tmp,"partial");
  const handles=[];
  function open(p,mode){const fd=fs.openSync(p,mode);handles.push(fd);return fd;}
  function close(){while(handles.length)fs.closeSync(handles.pop());}
  try{
    const base=open(source,"r"), delta=open(patch,"r"), out=open(stage,"wx");
    const end=fs.fstatSync(delta).size-32;
    check(Number.isSafeInteger(end)&&end>=128,"Unsupported delivery length");
    const hash=createHash("sha256"), original=createHash("sha256"), result=createHash("sha256");
    let pos=0,bytes=0;
    function take(n){
      check(bytes+n<=end,"Truncated delivery record");
      bytes+=n;
      const buf=read(delta,n);hash.update(buf);return buf;
    }
    const header=take(128);
    check(header.subarray(0,8).toString("hex")==="4e57584645520100"&&u64(header,120)===0,"Bad delivery header");
    const first=u64(header,reverse?16:8),last=u64(header,reverse?8:16);
    const before=header.subarray(reverse?56:24,reverse?88:56);
    const after=header.subarray(reverse?24:56,reverse?56:88);
    check(fs.fstatSync(base).size===first,"Wrong starting file size");
    function emit(n,mask){
      const have=Math.min(n,Math.max(first-pos,0)), keep=Math.min(n,Math.max(last-pos,0));
      const data=read(base,have);
      original.update(data);
      if(mask){
        for(let i=0;i<have;i++)mask[i]^=data[i];
      }
      const block=mask||data;
      check(block.length===n&&!block.subarray(keep).some(Boolean),"Invalid padding");
      result.update(block.subarray(0,keep));
      write(out,block.subarray(0,keep));pos+=n;
    }
    while(bytes<end){
      const record=take(12),start=u64(record,0),n=record.readUInt32BE(8);
      check(n>0&&n<=LIMIT&&pos<=start&&start<=Math.max(first,last)-n,"Invalid range");
      check(start<=Math.min(first,last)||start===pos,"Unspecified extension");
      while(pos<start)emit(Math.min(start-pos,LIMIT));
      emit(n,take(n));
    }
    check(first===last||pos===Math.max(first,last),"Missing length-changing records");
    while(pos<first)emit(Math.min(first-pos,LIMIT));
    const trailer=read(delta,32);
    check(hash.copy().digest().equals(trailer),"Damaged delivery");
    check(hash.update(trailer).digest("hex")===pin,"Unexpected patch digest");
    check(original.digest().equals(before)&&result.digest().equals(after),"Model verification failed");
    for(const fd of [base,delta])check(fs.readSync(fd,Buffer.alloc(1),0,1,null)===0,"File grew while reading");
    fs.fsyncSync(out);close();
    check(hashFile(stage)===after.toString("hex"),"Output verification failed");
    try{ fs.linkSync(stage,output); }
    catch(err){
      if(!["EXDEV","ENOSYS","ENOTSUP","EPERM","EACCES"].includes(err.code))throw err;
      fs.copyFileSync(stage,output,fs.constants.COPYFILE_EXCL);
    }
    return {revision:header.subarray(88,120).toString("hex"),sha256:after.toString("hex"),bytes:last,reverse};
  } finally {
    close();
    fs.rmSync(stage,{force:true});
    fs.rmdirSync(tmp);
  }
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  try{
    const [mode,source,patch,out,pin]=process.argv.slice(2);
    check(["apply","reverse"].includes(mode)&&process.argv.length===7,
          "Usage: node delta.mjs apply|reverse SOURCE PATCH OUTPUT PATCH_SHA256");
    console.log(JSON.stringify(applyDelta(source,patch,out,pin,mode==="reverse")));
  }catch(e){ console.error(e.message);process.exitCode=2; }
}
