/* Browser edition. The data element contains all runtime, source and license bytes. */
(()=>{
"use strict";
const $=id=>document.getElementById(id);
const bundles=JSON.parse($("workshop-payload").textContent);
$("workshop-payload").remove();
const bytes=s=>{
 if(Uint8Array.fromBase64)return Uint8Array.fromBase64(s);
 const v=atob(s),out=new Uint8Array(v.length);
 for(let i=0;i<v.length;i++)out[i]=v.charCodeAt(i);
 return out;
};
const code=name=>URL.createObjectURL(new Blob([bytes(bundles.ui[name])],{type:"text/javascript"}));
const html=value=>String(value??"").replace(/[&<>"']/g,k=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[k]);
const size=n=>n>=1048576?(n/1048576).toFixed(1)+" MiB":n>=1024?(n/1024).toFixed(1)+" KiB":n+" B";
const workerURL=code("browser-engine.js");
let host=null,session=null,status="",paused=false,shut=false,started=false;
let state={generation:0,saved:0},options={},selection=[],pendingURL=null;
const dirty=()=>state.generation!==state.saved;
function paint(){
 const label=$("drive-label");
 if(label){
   label.textContent=dirty()?"Unsaved changes":state.saved?"Workspace saved":"Temporary workspace";
   label.classList.toggle("dirty",dirty());
 }
}
function progress(value){
 const label=$("load-info");
 if(label)label.textContent=value;
}
function createWorker(onlyTests=false){
 const pool=new Map();
 const worker=new Worker(workerURL);
 let nextId=0,closed=false;
 function close(){
   closed=true;worker.terminate();
   for(const row of pool.values())row.reject(Error("The local worker closed."));
   pool.clear();
 }
 function send(payload){
    if(closed)return Promise.reject(Error("This session is closed."));
    const id=++nextId;
    return new Promise((resolve,reject)=>{
       pool.set(id,{resolve,reject});
       try{worker.postMessage({id,payload})}catch(e){pool.delete(id);reject(e)}
    });
 }
 worker.onerror=event=>{
    for(const row of pool.values())row.reject(Error(event.message||"This browser could not start the offline worker."));
    pool.clear();close();
 };
 worker.onmessage=event=>{
    const {id,log,result,file,error,drive}=event.data;
    if(log){if(!onlyTests&&log.startsWith("Loading "))progress("Loading numerical libraries…");return;}
    if(drive&&!onlyTests){state=drive;paint()}
    const job=pool.get(id);
    if(!job)return;
    pool.delete(id);
    if(error)job.reject(Error(error));
    else job.resolve(file?{...result,file}:result);
 };
 const ready=send({onlyTests,pack:bundles.runtime,modules:bundles.modules});
 return {close,ready,send};
}
function command(request,files){return session.send({request,files})}
async function api(request){
 if(shut)throw Error("The offline worker is closed. Reopen the document to start a new session.");
 if(request.action==="status")return {active:status,transfer:null};
 if(request.action==="pause"){paused=true;return {pending:true}}
 if(request.action==="shutdown"){
   session?.close();shut=true;clearDownload();return {closed:true};
 }
 if(request.action==="exercise"){
    let test;
    try{
       test=createWorker(true);
       await test.ready;
       return await test.send({request});
    }finally{test?.close();}
 }
 if(!session){
   progress("Starting Python and the editing engine…");
   session=createWorker();
 }
 await session.ready;
 if(!started){started=true;progress("Opening the workspace…")}
 if(request.action==="campaign"&&Number.isInteger(request.steps)&&request.steps>1&&request.steps<=4096){
   paused=false;let answer,done=0;
   try{
     while(done<request.steps){
       const result=await command({...request,steps:1});
       done+=result.completed;
       answer={...result,completed:done};
       status="Measured "+done+" of "+request.steps;
       if(result.reason!=="step limit"||result.completed!==1)break;
       if(paused){answer.reason="stop requested";break}
     }
   }finally{status="";paused=false}
   return answer;
 }
 const result=await command(request);
 if(request.action==="inventory")options=result.browser;
 return result;
}
function clearDownload(){
 if(pendingURL){URL.revokeObjectURL(pendingURL);pendingURL=null;}
}
function pendingLink(data,name,text){
 clearDownload();
 pendingURL=URL.createObjectURL(data);
 return '<a id="browser-link" href="'+html(pendingURL)+'" download="'+html(name)+'" class="btn download-link">'+html(text)+'</a>';
}
async function collectDownload(key){
 const {show,btn,callout}=host;
 const info=await command({action:"download",key});
 const snapshot=key==="workspace";
 const priv=info.private;
 const link=pendingLink(new Blob([info.file],{type:"application/zip"}),info.filename,"Download ZIP");
 show(snapshot?"Save private workspace":priv?"Save private folder":"Download model",
   callout(snapshot?"Includes your inputs, model files, projects, answers and recovery data. Keep it private.":priv?"These files can include private inputs, test answers or the original weights.":"This ZIP contains the files in the model folder. Review them before sharing.",priv?"warn":"")+
   '<p><strong>'+html(info.filename)+'</strong><br>'+info.files.toLocaleString()+" files · "+size(info.bytes)+'</p>'+
   '<div class="drive-hash">SHA-256<code>'+html(info.sha256)+'</code></div>'+
   (snapshot?'<p>After the download finishes, confirm you have the ZIP. Reopen it in an empty browser workspace or in desktop Workshop.</p>':""),
   btn("cancel","Close","","ghost")+link+(snapshot?btn("driveDone","I have saved it","check","alt",String(info.generation),true):""));
 const node=$("browser-link");
 if(snapshot)node.addEventListener("click",()=>{const ok=document.querySelector('[data-action="driveDone"]');if(ok)ok.disabled=false});
}
function toolbar(){
 return '<div class="drive-strip"><div class="drive-copy"><strong>Offline browser</strong><span id="drive-label" class="'+(dirty()?"dirty":"")+'">'+(dirty()?"Unsaved changes":state.saved?"Workspace saved":"Temporary workspace")+'</span></div>'+
   '<div class="row">'+host.btn("drive","Files & downloads","tensors","alt small")+host.btn("driveSave","Save workspace","copy","small")+'</div></div>';
}
function summary(){
 const {btn,link,panel,pad,tag}=host;
 return panel("This tab’s workspace",pad('<p>Keep your originals on disk. Use <strong>Files &amp; downloads</strong> to add files or a folder. Save a private workspace ZIP before closing or refreshing this tab.</p><div class="row">'+btn("driveImport","Add files","plus","alt small")+btn("driveFolder","Add folder","plus","alt small")+btn("driveOpen","Open workspace","reload","ghost small")+link("driveInfo","How this works")+"</div>"),tag("In memory","warn"));
}
function info(){
 const {show,btn,link}=host;
 show("Offline Workshop",'<p>This document contains its own Python interpreter and NumPy. All calculations run in a local browser worker. No server, installation or account is required.</p>'+
  '<h3>What runs here</h3><p>Open supported small tensor files and structural projects. Stage edits, try adapters, probe dense paths, run numeric experiments, inspect checkpoints, bake and recover. Run supported ONNX graphs with ONNX Runtime Web on browsers that support WebAssembly stack switching. Use the desktop edition with your own runtime for other models, native frameworks, GPUs, subprocesses and large models.</p>'+
  '<h3>Memory and privacy</h3><p>Imports are limited to 128 MiB at a time. Snapshots support up to 384 MiB of uncompressed data. The browser can run out of memory sooner. Work in small steps and save often. A workspace ZIP contains your supplied data. A model download contains just the selected model folder.</p>'+
  '<p>Only import trusted workspaces and checkpoints. Archive checks detect accidental changes. They cannot establish the origin of a file.</p>'+
  '<div class="row">'+link("driveSource","Workshop source ZIP")+link("driveLicenses","Third-party notices")+"</div>",
   btn("cancel","Close","check"));
}
function aboutFile(licenses){
 const {show,btn}=host;
 const data=licenses?bundles.notices:bundles.runtime["application.zip"];
 const name=licenses?"Browser-notices.txt":"NeuronWorkshop-source.zip";
 const link=pendingLink(new Blob([bytes(data)],{type:licenses?"text/plain":"application/zip"}),name,"Download");
 show(licenses?"Third-party notices":"Workshop source",licenses?
   '<p>Includes component versions, upstream locations and license texts.</p><pre class="drive-notices">'+html(new TextDecoder().decode(bytes(data)))+'</pre>':
   '<p>The ZIP contains the full packaged application source, examples, user guides and tests. It does not include any personal workspace data.</p>',
   btn("cancel","Close","","ghost")+link,true);
}
async function files(){
 const {show,btn,link,table,callout}=host;
 const current=await command({action:"drive"});
 options={...options,...current};
 const rows=current.downloads.map(it=>[html(it.project),html(it.title),it.kind==="model"?"Model files":"Private · "+html(it.group),btn("driveGet",it.kind==="model"?"Model ZIP":"Private ZIP","",it.kind==="model"?"small":"alt small",it.key)]);
 show("Files & downloads",
    '<div class="drive-controls"><div><h3>Model and data inputs</h3><small>'+current.input_files.toLocaleString()+' files loaded · 128 MiB per import</small></div><div class="row">'+btn("driveImport","Add files","plus","alt small")+btn("driveFolder","Add folder","plus","alt small")+'</div></div>'+
    '<div class="drive-controls"><div><h3>Private workspace</h3><small>Keep your projects and checkpoints between sessions.</small></div><div class="row">'+btn("driveOpen","Open ZIP","reload","alt small","",!current.can_open)+btn("driveSave","Save ZIP","copy","small")+'</div></div>'+
    callout(current.can_open?"Open a workspace ZIP here or add the inputs for a new project.":"Save before leaving this page. To open a different workspace, open a fresh copy of this document in another tab.",dirty()?"warn":"")+
    '<h3>Project files</h3>'+(rows.length?table(["Project","Result","Contents",""],rows):'<p class="helper">Baked models, saved reports and other outputs will appear here.</p>')+
    '<p class="helper">Keep recovery and workspace files private. To share a finished model, use its Model ZIP. Inspect the files first.</p>',
    link("driveInfo","About this edition")+btn("cancel","Done","check"),true);
}

function pick(which){
 const {show,btn,callout}=host;
 selection=[];
 const archive=which==="driveOpen",dir=which==="driveFolder";
 if(archive&&!options.can_open)throw Error("Open this document in a fresh tab to restore a workspace.");
 const title=archive?"Open private workspace":dir?"Add a model folder":"Add input files";
 show(title,'<div class="drive-chooser"><label for="drive-files">'+(archive?"Choose a trusted .workspace.zip":dir?"Choose a folder containing only the intended inputs":"Choose one or more files to copy to Inputs")+'</label>'+
   '<input type="file" id="drive-files" '+(archive?'accept=".zip"':dir?'webkitdirectory multiple':"multiple")+"></div>"+
   (archive?'<div class="field"><label for="drive-pin">Expected SHA-256 · optional</label><input id="drive-pin" placeholder="Check the copy against a separate trusted digest" maxlength="64" spellcheck="false"></div>':"")+
   '<div id="drive-selection"></div>'+
   callout(archive?"Open only your own saved workspace or one you trust. This creates a private copy in memory.":"Each selected file becomes part of your private workspace. Review the full list. Existing files will be preserved.","warn"),
   btn("cancel","Cancel","","ghost")+btn("driveConfirm",archive?"Open workspace":"Add to Inputs","check","",archive?"zip":"inputs",true),true);
 $("drive-files").addEventListener("change",e=>{
    selection=Array.from(e.target.files);
    const total=selection.reduce((s,f)=>s+f.size,0);
    const max=archive?options.archive_bytes:options.import_bytes;
    const valid=selection.length>0&&selection.length<=(archive?1:options.import_files)&&total<=max;
    $("drive-selection").innerHTML='<strong>'+selection.length.toLocaleString()+' selected · '+size(total)+'</strong>'+
       (!valid&&selection.length?callout("Choose a smaller input group. The limit for this operation is "+size(max)+".","warn"):"")+
       '<div class="drive-files">'+selection.map(f=>'<div><code>'+html(f.webkitRelativePath||f.name)+'</code><span>'+size(f.size)+'</span></div>').join("")+'</div>';
    document.querySelector('[data-action="driveConfirm"]').disabled=!valid;
 });
}
async function handle(k,v){
 const {close,show,btn,notice}=host;
 switch(k){
 case "drive":return files();
 case "driveImport":case "driveFolder":case "driveOpen":return pick(k);
 case "driveInfo":return info();
 case "driveLicenses":return aboutFile(true);
 case "driveSource":return aboutFile(false);
 case "driveGet":return collectDownload(v);
 case "driveSave":return collectDownload("workspace");
 case "driveDone":{
   const next=await command({action:"confirm_saved",generation:Number(v)});
   state=next;paint();close();notice("Workspace ZIP confirmed. Keep it private.");return;
 }
 case "driveConfirm":{
    const req=v==="zip"?{action:"resume_workspace",sha256:$("drive-pin").value.trim().toLowerCase()||null}
         :{action:"import",entries:selection.map(f=>({name:f.webkitRelativePath||f.name,size:f.size}))};
    const chosen=selection;selection=[];close();
    const value=await command(req,chosen);
    await host.refresh(v==="zip");
    if(v==="zip")return show("Workspace restored",'<p>'+value.projects.length.toLocaleString()+' projects and '+value.files.toLocaleString()+' files verified. Your workspace now lives in this tab.</p><div class="drive-hash">SHA-256<code>'+html(value.sha256)+'</code></div>',btn("cancel","Continue","check"));
    notice("Added "+value.added.toLocaleString()+" input file"+(value.added===1?"":"s")+". Choose New project to begin.");return;
 }
 case "driveQuit":
    return show("End browser session?",dirty()?"<p>This tab contains unsaved changes. Ending the session discards everything in memory. Save a private workspace ZIP to keep it.</p>":"<p>Ending the session clears the in-memory workspace. Files you already downloaded stay on disk.</p>",btn("cancel","Keep open","","ghost")+btn("driveSave","Save first","copy","alt")+btn("shutdown",dirty()?"Discard and end":"End session","stop"));
 }
 throw Error("Unknown browser action");
}
window.addEventListener("beforeunload",event=>{
 if(!shut&&dirty()){event.preventDefault();event.returnValue="";}
});
window.WorkshopBrowser=Object.freeze({
 api,handle,toolbar,summary,paint,attach(hooks){host=hooks},
 release(){clearDownload();selection=[];}
});
async function boot(){
 for(const item of ["library.js","trace.js","workshop.js"]){
   const url=code(item);
   try{
      await new Promise((resolve,reject)=>{
         const s=document.createElement("script");
         s.onload=resolve;s.onerror=()=>reject(Error("Cannot load "+item));
         s.src=url;document.head.append(s);
      });
   }finally{URL.revokeObjectURL(url)}
 }
}
boot().catch(e=>progress(e.message));
})();
