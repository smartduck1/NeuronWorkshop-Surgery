"use strict";
const log=(...s)=>postMessage({log:s.join(" ")});
const text=new TextDecoder("utf-8");
const array=s=>{
 if(Uint8Array.fromBase64)return Uint8Array.fromBase64(s);
 const str=atob(s),v=new Uint8Array(str.length);for(let i=0;i<str.length;i++)v[i]=str.charCodeAt(i);return v;
};
// Every fetch in this worker must resolve to bytes from the local document.
const base="https://offline.invalid/";
async function loadEngine(pack,modules){
 const file=k=>{if(!Object.hasOwn(pack,k))throw Error("No local package "+k);return array(pack[k])};
 const read=k=>text.decode(file(k));
 const localModule=async name=>{
   const url=URL.createObjectURL(new Blob([file(name)],{type:"text/javascript"}));
   try{return await import(url)}finally{URL.revokeObjectURL(url)}
 };
 self.fetch=async request=>{
   const path=typeof request==="string"?request:request.url||String(request);
   if(!path.startsWith(base))throw Error("Only local packages are enabled");
   const name=path.slice(base.length);
   const bytes=file(name);
   const type=name.endsWith("wasm")?"application/wasm":name.endsWith(".json")?"application/json":"application/octet-stream";
   return new Response(bytes,{status:200,headers:{"Content-Type":type}});
 };
 const [{loadPyodide},{default:createPyodideModule}]=await Promise.all([localModule("pyodide.mjs"),localModule("pyodide.asm.mjs")]);
 const py=await loadPyodide({indexURL:base,packageBaseUrl:base,createPyodideModule,
      lockFileContents:read("pyodide-lock.json"),fullStdLib:false,
      env:{PYTHONDONTWRITEBYTECODE:"1",PYTHONUTF8:"1",HF_HUB_OFFLINE:"1"},stdout:log,stderr:log});
 await py.loadPackage(modules,{messageCallback:log,errorCallback:log});
 py.FS.mkdirTree("/app");
 py.unpackArchive(file("application.zip"),"zip",{extractDir:"/app"});
 py.runPython("import sys,os\nos.chdir('/app')\nsys.path.insert(0,'/app')\nsys.dont_write_bytecode=True");
 return py;
}


// Read unmodified ONNX Runtime Web bytes from the same offline application.
// Each call to start gets a new session for the requested checkpoint.
const encodeBytes=bytes=>{
  if(bytes.toBase64)return bytes.toBase64();
  const pieces=[];
  for(let p=0;p<bytes.length;p+=16384)pieces.push(String.fromCharCode(...bytes.subarray(p,p+16384)));
  return btoa(pieces.join(""));
};
function installOnnx(pack){
 let runtime,session;
 const types={float32:Float32Array,float64:Float64Array,float16:Uint16Array,bool:Uint8Array,
   int8:Int8Array,uint8:Uint8Array,int16:Int16Array,uint16:Uint16Array,
   int32:Int32Array,uint32:Uint32Array,int64:BigInt64Array,uint64:BigUint64Array};
 async function load(){
   if(runtime)return runtime;
   const url=URL.createObjectURL(new Blob([array(pack["ort.wasm.bundle.min.mjs"])],{type:"text/javascript"}));
   try{
     const module=await import(url),ort=module.default||module;
     ort.env.wasm.numThreads=1;
     ort.env.wasm.proxy=false;
     ort.env.wasm.wasmBinary=array(pack["ort-wasm-simd-threaded.wasm"]);
     runtime=ort;
     return ort;
   }finally{URL.revokeObjectURL(url)}
 }
 async function release(){if(session){const prior=session;session=null;await prior.release()}}
 self.workshopORT=async(mode,json)=>{
   const value=JSON.parse(json);
   if(mode==="close"){await release();return "true"}
   if(mode==="start"){
      await release();
      const ort=await load();
      const model=engine.FS.readFile(value.path);
      session=await ort.InferenceSession.create(model,{executionProviders:["wasm"],graphOptimizationLevel:"all"});
      return JSON.stringify({version:ort.env.versions.web,inputs:session.inputNames,outputs:session.outputNames});
   }
   if(mode!=="predict"||!session)throw Error("No ONNX session selected.");
   const feed=Object.create(null),keep=[];
   let result;
   try{
     for(const [key,item]of Object.entries(value.feed)){
        if(!Object.hasOwn(types,item.type))throw Error("Unsupported ONNX input type.");
        const raw=array(item.raw);
        const view=new types[item.type](raw.buffer,raw.byteOffset,raw.byteLength/types[item.type].BYTES_PER_ELEMENT);
        const tensor=new runtime.Tensor(item.type,view,item.dims);
        keep.push(tensor);feed[key]=tensor;
     }
     result=await session.run(feed,value.names);
     const outputs=value.names.map(name=>{
       if(!Object.hasOwn(result,name))throw Error("Missing ONNX output.");
       const tensor=result[name];
       if(!Object.hasOwn(types,tensor.type))throw Error("Unsupported ONNX output type.");
       const arr=tensor.data;
       return {type:tensor.type,dims:tensor.dims,raw:encodeBytes(new Uint8Array(arr.buffer,arr.byteOffset,arr.byteLength))};
     });
     return JSON.stringify(outputs);
   }finally{
     for(const tensor of new Set([...keep,...Object.values(result||{})]))tensor.dispose();
   }
 };
}

let engine,dispatch,example;
async function boot(payload){
  engine=await loadEngine(payload.pack,payload.modules);
  for(const name of ["flatbuffers","tflite"])engine.unpackArchive(array(payload.pack[name+".whl"]),"zip",{extractDir:"/opt/wheels"});
  engine.runPython("sys.path.append('/opt/wheels')");
  installOnnx(payload.pack);
  if(payload.onlyTests){
    engine.runPython([
      "import sys,json",
      "from workshop_core.proof import _check,_select",
      "sys.path.insert(0,'/app/tests')",
      "def sample(module):",
      "    row,_=_select(module)",
      "    test=row['example_id']",
      "    return json.dumps(_check(test,[module])[module])",
    ].join("\n"));
    example=engine.globals.get("sample");
  }else{
    engine.runPython([
      "from workshop_core.browser import BrowserDrive",
      "_session=BrowserDrive('/Drive')",
      "_action=_session.dispatch",
    ].join("\n"));
    dispatch=engine.globals.get("_action");
  }
  return {version:engine.version};
}
async function execute(payload){
  const {request,files}=payload;
  if(example){
    if(request.action!=="exercise"||typeof request.module!=="string")throw Error("Choose a packaged example.");
    return {result:JSON.parse(example(request.module))};
  }
  const staged=[],fs=engine.FS;
  const output="/Drive/Download/output.zip";
  try{
    if(files){
      if(!["import","resume_workspace"].includes(request.action))throw Error("Choose an input type.");
      for(const file of files){
        const key="/Drive/Incoming/"+staged.length;
        staged.push(key);
        const bytes=new Uint8Array(await file.arrayBuffer());
        fs.writeFile(key,bytes,{canOwn:true});
      }
    }
    const message=JSON.stringify(request);
    const value=JSON.parse(typeof WebAssembly.promising==="function"?await dispatch.callPromising(message):dispatch(message));
    if(request.action==="download"&&value.result){
      value.file=fs.readFile(output);
      if(value.file.length!==value.result.bytes)throw Error("Incomplete download.");
    }
    return value;
  }finally{
    for(const name of [...staged,output])if(fs.analyzePath(name).exists)fs.unlink(name);
  }
}
let serial=Promise.resolve();
self.onmessage=e=>{
  const {id,payload}=e.data;
  serial=serial.then(async()=>{
    try{
      const result=payload.pack?{result:await boot(payload)}:await execute(payload);
      postMessage({id,...result},result.file?[result.file.buffer]:[]);
    }catch(error){
      postMessage({id,error:(error.message||String(error)).slice(0,1560)});
    }
  });
};
