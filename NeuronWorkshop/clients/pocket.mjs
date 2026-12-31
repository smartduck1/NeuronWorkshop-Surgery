#!/usr/bin/env node
// Local Node counterpart to Pocket Workshop. No npm packages or Python needed.
import fs from "node:fs";
import path from "node:path";
import {Readable} from "node:stream";
import {pipeline} from "node:stream/promises";
import {createHash} from "node:crypto";
import kit from "./pocket.js";

const help = `Pocket Workshop 208 | node clients/pocket.mjs

  inspect MODEL [--map FILE]
  stage MODEL OPS.json NEW-NOTEBOOK.json [--map FILE | --resume BOOK.json] [--head N] [--label WORD]
  preview MODEL BOOK.json RUNTIME.json PANEL.json [--head N]
  bake MODEL BOOK.json NEW-DIRECTORY [--head N]
  apply MODEL PATCH.nwd SHA256 NEW-FILE [--reverse]

OPS is a list of {target,index,op,value}. Use set, add or scale.
A saved notebook contains the edit history. Keep the original model.
Bake writes a new model and rollback patch. The preview is a local check.
Use the desktop Workshop for repeated tests and verified evidence.
Use Node 22 or newer for large file support.`;

function check(ok,why){if(!ok)throw new Error(why);}
async function source(name){
  const s=await fs.promises.lstat(name);
  check(s.isFile()&&!s.isSymbolicLink(),"Choose an unlinked regular file");
  check(fs.openAsBlob||s.size<=64*1024*1024,"Update Node for files over 64 MiB");
  const blob=fs.openAsBlob?await fs.openAsBlob(name):new Blob([await fs.promises.readFile(name)]);
  Object.defineProperty(blob,"name",{value:path.basename(name)});
  return blob;
}
async function data(name){
  const f=await source(name);check(f.size<=64*1024*1024,"Oversized metadata");
  return kit.parse(new TextDecoder("utf-8",{fatal:true}).decode(await f.arrayBuffer()));
}
async function save(name,blob,pin){
  const stream=fs.createWriteStream(name,{flags:"wx",mode:0o600});
  let created=false;
  stream.on("open",()=>{created=true;});
  try{
    await pipeline(Readable.fromWeb(blob.stream()),stream);
    const hash=createHash("sha256");
    for await(const c of fs.createReadStream(name))hash.update(c);
    check(pin===hash.digest("hex"),"Output validation failed");
  }catch(error){
    if(created)await fs.promises.unlink(name).catch(()=>{});
    throw error;
  }
}
const record=(name,obj)=>fs.promises.writeFile(name,JSON.stringify(obj,null,2)+"\n",{flag:"wx",mode:0o600});
async function main(argv){
  const [mode,...items]=argv;
  if(!mode||mode==="--help"){console.log(help);return;}
  const count={inspect:1,stage:3,preview:4,bake:3,apply:4};
  const allowed={inspect:["map"],stage:["resume","map","head","label"],preview:["head"],bake:["head"],apply:["reverse"]};
  check(Object.hasOwn(count,mode)&&items.length>=count[mode],help);
  const names=items.splice(0,count[mode]),opts={};
  while(items.length){
    const s=items.shift(),k=s.slice(2);
    check(s.startsWith("--")&&allowed[mode].includes(k)&&!Object.hasOwn(opts,k),help);
    opts[k]=k==="reverse"?true:items.shift();
    check(opts[k],help);
  }
  const file=await source(names[0]);
  if(mode==="apply"){
    const r=await kit.transfer(file,await source(names[1]),names[2],{reverse:!!opts.reverse});
    await save(names[3],r.file,r.sha256);
    return {output:names[3],sha256:r.sha256,spans:r.count};
  }
  check(!opts.map||!opts.resume,"The existing notebook already includes the map");
  const previous=mode==="preview"||mode==="bake"?names[1]:opts.resume;
  const book=previous?await kit.Notebook.resume(file,await data(previous)):
                        await kit.Notebook.open(file,{map:opts.map?await data(opts.map):null});
  if(opts.head!==undefined){
    check(/^[0-9]+$/.test(opts.head),"Choose a checkpoint number");
    book.checkout(Number(opts.head));
  }
  if(mode==="inspect")return {format:book.format,sha256:book.sha256,tensors:[...book.tensors.values()]};
  if(mode==="stage"){
    const id=await book.stage(opts.label||"Step "+(book.nodes.length+1),await data(names[1]));
    const notebook=book.save();await record(names[2],notebook);
    return {checkpoint:id,stored:book.edits.size,notebook:notebook.digest};
  }
  if(mode==="preview")return await kit.trial(book,await data(names[2]),await data(names[3]));
  const result=await book.bake();
  const base=names[2],target=path.join(base,"model");
  await fs.promises.mkdir(base,{mode:0o700});
  await fs.promises.mkdir(target,{mode:0o700});
  await save(path.join(target,file.name),result.file,result.sha256);
  await save(path.join(base,"changes.nwd"),result.delta,result.pin);
  await record(path.join(base,"recipe.json"),book.recipe());
  await record(path.join(base,"notebook.json"),book.save());
  if(book.map)await record(path.join(target,"layout.wsp.json"),book.map);
  const report={status:"weights-only",checkpoint:book.head,source:book.sha256,model:result.sha256,delta:result.pin,stored:book.edits.size};
  await record(path.join(base,"receipt.json"),report);
  return report;
}
main(process.argv.slice(2)).then(r=>{if(r)console.log(JSON.stringify(r,null,2));})
.catch(err=>{console.error(err.message);process.exitCode=1;});
