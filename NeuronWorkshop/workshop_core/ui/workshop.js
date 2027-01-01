/* Neuron Workshop 208 · all data stays in the selected workspace. */
(() => {
"use strict";
const $ = id => document.getElementById(id);
const drive=location.protocol==="file:"?window.WorkshopBrowser:null;
const file = location.protocol === "file:"&&!drive;
const library = window.WORKSHOP_LIBRARY || {modules:[],ports:[]};
const offline = library.demo;
const el = $("main");
const modal = $("modal");
const em = "—";
let token = new URLSearchParams(location.hash.slice(1)).get("session");
if(!file&&!drive) {
  try {
    if(token) {
      sessionStorage.setItem("workshop-session",token);
      history.replaceState(null,"",location.pathname);
    } else token=sessionStorage.getItem("workshop-session");
  } catch { /* The URL fragment still works without browser storage. */ }
}
let detached=false;
let inv, data, revision="base", page="projects", current="", working=false, closed=false;
let method="", target="", filter="", reportName="", report=null, mode="reports", gradeFilter="", caseSearch="", heat=null, compareTo="base", mapType="mean", recent=null;
let tab="modules", toolQ="", toolGroup="", toolIndex=-1, campaignMode="campaign", studyStats=null, studied="", jobNow=null;
const drafts=new Map();
const E = v => String(v ?? "").replace(/[&<>"']/g,x=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[x]);
const js = x=> JSON.stringify(x,null,2);
const num = x => x == null ? em : Number(x).toLocaleString("en-US",{maximumFractionDigits:6});
const decimal = x => !Number.isFinite(x) ? em : Math.abs(x)>0&&(Math.abs(x)<0.0001||Math.abs(x)>=1e6) ? x.toExponential(4) : num(x);
const short = x=> x==="base" ? "Base" : String(x||em).slice(0,10);
const bytes = x=> {
  const i=x>0?Math.min(5,Math.floor(Math.log2(x)/10)):0;
  return Number((x/1024**i).toFixed(2))+" "+["B","KiB","MiB","GiB","TiB","PiB"][i];
};
const singular = (n,type,s="s")=>num(n)+" "+type+(n===1?"":s);
const glyphs={
 projects:"M3 6h7l2 2h9v12H3z M3 10h18", overview:"M3 3h7v7H3z M14 3h7v11h-7z M3 14h7v7H3z M14 18h7v3h-7z",
 tensors:"m12 3 10 5-10 5L2 8z M2 12l10 5 10-5 M2 16l10 5 10-5",
 surgery:"M3 6h5 M12 6h9 M3 12h10 M17 12h4 M3 18h3 M10 18h11 M12 6a2 2 0 1 1-4 0 2 2 0 0 1 4 0 M17 12a2 2 0 1 1-4 0 2 2 0 0 1 4 0 M10 18a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
 campaigns:"M9 3h6 M10 3v7L4 20q-.5 1 1 1h14q1.5 0 1-1l-6-10V3 M8 14h8",
 evidence:"M3 20V4 M3 20h18 M6 14l4-5 4 3 6-7 M16 5h4v4",
 finalize:"m12 2 9 5v10l-9 5-9-5V7z M3 7l9 5 9-5 M12 12v10 M7.5 4.5l9 5",
 library:"M3 4h5v16H3z M8 4h5v16H8z M15 5l4-1 3 15-4 1z",
 guide:"M3 4q6-2 9 1 3-3 9-1v15q-6-2-9 1-3-3-9-1z M12 5v15",
 close:"M6 6l12 12M6 18 18 6", stop:"M12 2v10 M7 5a9 9 0 1 0 10 0",
 reload:"M3 12a9 9 0 1 0 3-6l-3 3M3 3v6h6",
 plus:"M12 4v16 M4 12h16", arrow:"M4 12h16m-6-6 6 6-6 6",
 play:"m6 4 13 8-13 8z", copy:"M8 8h12v13H8z M15 8V3H3v12h5",
 check:"m4 12 5 5L20 6", fork:"M6 5v14M6 14Q6 9 17 9V5 M8 5a2 2 0 1 0-4 0 2 2 0 1 0 4 0 M19 5a2 2 0 1 0-4 0 2 2 0 1 0 4 0 M8 19a2 2 0 1 0-4 0 2 2 0 1 0 4 0",
};
const icon=k=>k?`<svg class="icon" aria-hidden="true" viewBox="0 0 24 24"><path d="${glyphs[k]}"/></svg>`:"";
glyphs.research=glyphs.campaigns;
glyphs.checkpoints="M3 8h18v13H3zM2 3h20v5H2zM9 12h6";
let checkpointData, checkpointResult, checkpointName="";
function checkpointPage(){
 const {sources,archives,inputPath,archivePath}=checkpointData;
 const pick=a=>a.length?a.map(k=>[k,k]):[["","None available"]];
 const result=checkpointResult;
 const saving=result?.saved;
 const pct=result?.original?(100*Math.abs(saving)/result.original).toFixed(1)+"%":"";
 const card=result?panel(result.status,pad(`<div class="row">${tag("Verified","good")}<strong>${E(result.name)}</strong></div>
 <div>${E(singular(result.files,"file"))} · ${bytes(result.original)} original → ${bytes(result.stored)} archived</div>
 <div><strong>${saving>=0?bytes(saving)+" smaller":bytes(-saving)+" larger"} ${pct?"("+pct+")":""}</strong></div>
 <small>${bytes(result.reused)} of repeated blocks stored once · ${num(result.deltas)} difference blocks</small>`)):"";
 return head("Checkpoints","Archive full models and training runs without changing a single byte.",btn("cp-refresh","Refresh"),"Lossless storage")+card+
 panel("Collect checkpoints",pad(`<p>Place a checkpoint or a folder of related versions in Inputs. Every file in the selected folder is included. Keep private files separate.</p>
 <code>${E(inputPath)}</code>${field("cp-source",pick(sources),"","Checkpoint file or folder")}${input("cp-name","Archive name (optional)","","Automatic name with date and time")}
 <div class="row">${btn("cp-pack","Collect and compress","","alt","",!sources.length)}<small>Automatically compressed and verified as .nwcp</small></div>
 <small>Workshop compares the archive with the original files and keeps both. Already compressed files may grow slightly.</small>`))+
 panel("Verify or restore",pad(`<code>${E(archivePath)}</code>${field("cp-archive",pick(archives),checkpointName,"Saved archive")}
 ${input("cp-folder","New folder in Inputs","","Restored run")}
 <div class="row">${btn("cp-verify","Verify archive","","","",!archives.length)}${btn("cp-restore","Restore files","","","",!archives.length)}</div>
 <small>Existing files and folders are never overwritten. Keep independent backups.</small>`));
}
async function checkpointAction(k){
 if(k==="cp-refresh"){checkpointResult=null;return go("checkpoints",false);}
 const pack=k==="cp-pack",restore=k==="cp-restore";
 const source=$("cp-source").value,destination=val("cp-folder"),name=val("cp-name");

 if(restore&&!destination)throw Error("Enter a new folder name.");
 const archive=pack&&!name?"":pack?name.replace(/\.nwcp$/i,"")+".nwcp":$("cp-archive").value;
 const stat=await api(pack?"checkpoint_collect":restore?"checkpoint_restore":"checkpoint_verify",{source,destination,archive});
 checkpointName=stat.archive||archive;
 checkpointResult={...stat,name:restore?destination:checkpointName,status:pack?"Archive created":restore?"Files restored":"Archive verified"};
 await go("checkpoints");
}
async function applicationAgreement(){
 const info=await api("terms");
 if(info.accepted)return true;
 modal.innerHTML=pad(`<div class="eyebrow">Hohasha · Neuron Workshop</div><h2 id="title">Application and research agreement</h2>
 ${info.text.split("\n\n").map(t=>"<p>"+E(t)+"</p>").join("")}
 <small>Only the agreement version is saved locally. No acceptance data is sent.</small>
 <label class="row"><input type="checkbox" id="terms-check">I have read and agree to these terms.</label>
 <div class="row"><button class="btn" id="terms-exit">Decline</button><button class="btn accent" disabled id="terms-next">Accept and continue</button></div>`);
 modal.showModal();
 const yes=await new Promise(resolve=>{
   modal.addEventListener("close",()=>resolve(false),{once:true});
   $("terms-exit").onclick=()=>resolve(false);
   $("terms-check").onchange=e=>$("terms-next").disabled=!e.target.checked;
   $("terms-next").onclick=()=>resolve($("terms-check").checked);
 });
 close();
 if(yes)return await api("terms_accept",{agree:true,key:info.key});
 el.innerHTML=pad("<h1>Workshop closed</h1><p>No research operation started. Close this window or reload to review the agreement.</p>");
 return false;
}

const sections={projects:"Projects",...(!file&&!drive?{checkpoints:"Checkpoints"}:{}),overview:"Overview",tensors:"Weights",surgery:"Live Surgery",research:"Research lab",campaigns:"Campaigns",evidence:"Evidence",finalize:"Finalize",library:"Tool library",guide:"Quick guide"};
const workspace=["overview","tensors","surgery","research","campaigns","evidence","finalize"];
const action=(k,v="")=>`data-action="${E(k)}" data-value="${E(v)}"`;
const btn=(k,title,ico="",type="",v="",disabled=false)=>`<button type="button" class="btn ${type}" ${action(k,v)} ${disabled?"disabled":""}>${icon(ico)}${E(title)}</button>`;
const goBtn=(id,title,ico="",type="alt")=>btn("go",title,ico,type,id);
const link=(k,text,v="")=>`<button class="link" ${action(k,v)}>${E(text)}</button>`;
const tag=(s,k="")=>`<span class="tag ${k}">${E(s)}</span>`;
const callout=(s,k="")=>`<div class="callout ${k}">${s}</div>`;
const panel=(title,body,extra="",bottom="")=>`<section class="panel"><div class="bar"><h2>${E(title)}</h2>${extra}</div>${body}${bottom?`<div class="note">${bottom}</div>`:""}</section>`;
const pad=body=>`<div class="pad stack">${body}</div>`;
const empty=(title,msg="",button="",ico="")=>`<div class="empty">${icon(ico)}<h3>${E(title)}</h3>${msg?`<p class="helper">${E(msg)}</p>`:""}${button?`<div class="mt">${button}</div>`:""}</div>`;
const head=(title,msg="",controls="",brow="")=>`<div class="headline"><div>${brow?`<div class="eyebrow">${E(brow)}</div>`:""}<h1>${E(title)}</h1>${msg?`<p>${E(msg)}</p>`:""}</div><div class="actions">${controls}</div></div>`;
const path=s=>`<div class="path"><code>${E(s)}</code>${btn("copy","Copy","copy","flat small",s)}</div>`;
const stat=items=>`<section class="panel pad stats">${items.map(([key,value,description="",css=""])=>`<div><span>${E(key)}</span><strong class="${css}">${E(value)}</strong><small>${E(description)}</small></div>`).join("")}</section>`;
const table=(names,rows)=>`<div class="table"><table><thead><tr>${names.map(n=>`<th>${E(n)}</th>`).join("")}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(n=>`<td>${n}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const tabs=(key,which,items)=>`<div class="tabs">${items.map(([n,s])=>`<button class="${n===which?"active":""}" aria-pressed="${n===which}" ${action(key,n)}>${E(s)}</button>`).join("")}</div>`;
const input=(id,title,value="",placeholder="",extra="")=>`<div class="field"><label for="${id}">${E(title)}</label><input id="${id}" value="${E(value)}" placeholder="${E(placeholder)}" spellcheck="false" autocomplete="off" ${extra}></div>`;
const options=(items,value)=>items.map(item=>{
 const [v,title]=Array.isArray(item)?item:[item,item];
 return `<option value="${E(v)}" ${value===v?"selected":""}>${E(title)}</option>`;
}).join("");
const select=(id,items,value,title="",compact=false)=>`${title?`<label for="${id}">${E(title)}</label>`:""}<select id="${id}" aria-label="${E(title||id.replaceAll("-"," "))}" class="${compact?"compact":""}">${options(items,value)}</select>`;
const field=(id,items,value,title)=>`<div class="field">${select(id,items,value,title)}</div>`;
const val=k=>$(k)?.value.trim()||"";
const keyFor=id=>JSON.stringify([current,["link-probe","link-fit","link-val","link-options"].includes(id)?"project":revision,id]);
function remember(id){ if($(id))drafts.set(keyFor(id),$(id).value); }
function draft(id,fallback){return drafts.get(keyFor(id))??fallback;}
function area(id,title,body,rows=9,allow=true) {
 const text=draft(id,typeof body==="string"?body:js(body));
 const list=data?.config.kind==="example"?["cases.json","runtime.json","correction.json","negative-control.json"]:inv.json;
 return `<div class="field"><div class="spaced"><label for="${id}">${E(title)}</label><div class="row">${allow&&list?.length&&!file?link("preset","Load JSON",id):""}${link("format","Format",id)}${link("reset","Reset",id)}</div></div><textarea data-save="1" id="${id}" rows="${rows}" spellcheck="false" wrap="off">${E(text)}</textarea></div>`;
}
// Preserve literal numbers and let the same strict JSON parser used by
// the CLI validate these fields. JavaScript alone cannot round trip an
// integer above 2^53 or distinguish 1 from 1.0.
const inputText=new WeakMap();
function encodeFields(args) {
 const result={...args},fields={};
 for (const key of ["panel","inputs","plan","runtime","settings","design","recipes"]) {
   const item=result[key],source=inputText.get(item);
   if(!source)continue;
   if(JSON.stringify(item)!==source.shape)throw Error("This form changed. Review the JSON and try again.");
   fields[key]=source.text;
   delete result[key];
 }
 if(Object.keys(fields).length)result.json_fields=fields;
 return result;
}
function formControl(form,key,value){
 const source=inputText.get(form);
 if(source){
   if(Object.hasOwn(form,key))throw Error("Remove "+key+" from the JSON before using this control.");
   const body=source.text.trim();
   source.text=body.slice(0,-1)+(Object.keys(form).length?",":"")+JSON.stringify(key)+":"+JSON.stringify(value)+"}";
 }
 form[key]=value;
 if(source)source.shape=JSON.stringify(form);
}
function rememberForm(obj,text){inputText.set(obj,{text,shape:JSON.stringify(obj)});}
function obj(id) {
 const value=val(id);
 try {
   const data=JSON.parse(value);
   if(!data||Array.isArray(data)||typeof data!=="object")throw Error("Write one JSON object");
   rememberForm(data,value);
   return data;
 } catch(e){$(id).focus();throw Error((document.querySelector('label[for="'+id+'"]')?.textContent||id)+" · "+e.message);}
}
let adapterMatch=null;
const displayLabel=v=>String(v).replace(/\b([a-f0-9]{10})[a-f0-9]{54}\b/g,"$1…");
const revLabel=r=>r==="base"?"Original model":displayLabel(data.history.find(x=>x.id===r)?.label||"Snapshot")+" · "+short(r);
const revMenu=()=>[["base","Original model"],...data.history.map(x=>[x.id,revLabel(x.id)])];
const fresh=(name,keys)=>{let i=2,r=name;while(keys.includes(r))r=name+" "+(i++);return r;};
const freshProject=n=>fresh(n,inv.projects.map(p=>p.name));
const dateName=n=>fresh(n,data.children[n]||[]);
const liveHint=()=>file?callout("This preview contains saved results from a real example run. "+link("launch","Start a local session")+" to change weights, grade answers or create exports.","warn"):"";
const isArchive=()=>data?.config.kind==="archive";
const status=s=>s.eligible&&s.passed?tag("Passed","pass"):s.passed?tag("Validation only","blue"):tag("Blocked","bad");
let timeout;
function notice(msg,bad=false) {
  clearTimeout(timeout);
  $("notice").innerHTML=msg?callout(`<div class="row nowrap"><div style="flex:1">${E(msg)}</div><button class="plain x" aria-label="Dismiss" ${action("dismiss")}>${icon("close")}</button></div>`,bad?"error":""):"";
  if(msg&&!bad)timeout=setTimeout(()=>notice(""),5000);
}
function show(title,content,buttons="",wide=false){
  modal.style.width=wide?"min(870px,94vw)":"";
  modal.innerHTML=pad(`<div class="spaced"><h2 id="title">${E(title)}</h2><button aria-label="Close" ${action("cancel")} class="plain x">${icon("close")}</button></div>${content}${buttons?`<div class="actions">${buttons}</div>`:""}`);
  if(!modal.open)modal.showModal();
 modal.scrollTop=0;
}
function close(){modal.close();modal.innerHTML="";drive?.release();}
function result(title,response) {
 show(title,`${response.output?path(response.output):""}<pre>${E(js(response))}</pre>`,btn("cancel","Done","check"),true);
}
function launch(){
 show("Run the full Workshop",`<ol class="steps"><li>Extract the whole ZIP into a writable folder. Keep the folders together.</li><li>On Windows, open <code>Open Workshop.cmd</code>. On Linux or macOS run <code>./open-workshop.sh</code>. All three CPU bundles include Python. The source edition uses your Python environment.</li><li>The launcher opens a local tab. Leave the terminal running while you work. Choose End session when you finish.</li></ol><h3>Browser only</h3><p>Open <a href="Pocket%20Workshop.html" target="_blank" rel="noopener noreferrer">Pocket Workshop</a> for direct, offline edits to a single file. Bring the notebook back into New project when you have the full runtime.</p><h3>From your own Python environment</h3>${path("python workshop.py studio")}<p class="muted">Run this in the folder containing workshop.py. Open the complete session link printed in your terminal if your browser did not open.</p>`,btn("cancel","Got it","check"));
}
async function api(k,args={}) {
 args=encodeFields(args);
 if(drive)return drive.api({action:k,project:current,revision,...args});
 if(file) {
   if(k==="inventory")return {projects:offline?[{name:offline.info.name,...offline.info.config}]:[],inputs:[],json:[],trusted:false};
   if(k==="open"&&offline)return offline.info;
   if(k==="evidence"&&offline?.reports[args.report])return offline.reports[args.report];
   if(k==="inspect"&&offline?.tensors[revision]?.[args.against||"base"])return offline.tensors[revision][args.against||"base"];
   if(k==="density"&&offline?.layers?.[revision]?.[args.against])return offline.layers[revision][args.against];
   if(k==="diff"&&offline?.diff[revision]?.[args.against])return offline.diff[revision][args.against];
   throw Error("Open a local Workshop session to run this operation.");
 }
 if(!token||closed)throw Error("Use the complete link printed in the running Workshop window.");
 let r;
 try { r=await fetch("/api",{method:"POST",cache:"no-store",credentials:"omit",redirect:"error",headers:{"Content-Type":"application/json","X-Workshop-Session":token},body:JSON.stringify({action:k,project:current,revision,...args})}); }
 catch { throw Error("The local Workshop is unreachable. Restart the launcher and open its new session link."); }
 const json=await r.json();
 if(!r.ok||json.error)throw Error(json.error||"Request failed");
 return json.result;
}
async function run(label,task,pausable=false) {
 if(working)return;
 working=true;
 const start=Date.now();
 notice("");
 $("busy").hidden=false;
 $("page").inert=$("rail").inert=true;
 $("busy").innerHTML=`<div class="row"><span class="spin"></span><span id="busyName">${E(label)}</span><small id="elapsed" style="color:#c5d9d9"></small>${pausable?`<button class="plain" ${action("pause")}>Pause after trial</button>`:""}</div>`;
 const display=document.createElement("div");
 display.className="io-state";display.hidden=true;$("busy").append(display);
 let polling=false;
 const tick=setInterval(async()=>{
   if($("elapsed"))$("elapsed").textContent=Math.floor((Date.now()-start)/1000)+" s";
   if(file||closed||polling)return;
   polling=true;
   try{
     const p=await api("status");
     if(!display.isConnected)return;
     if(pausable&&p.active.startsWith("Measured ")&&$("busyName"))$("busyName").textContent=p.active;
     const io=p.transfer;
     display.hidden=!(io?.total>=8*1024**2);
     if(!display.hidden){
       const pct=Math.min(100,io.bytes*100/io.total);
       display.innerHTML=`<div class="row"><span>${E(io.phase)}</span><strong>${pct.toFixed(1)}%</strong></div><progress aria-label="${E(io.phase)}" max="100" value="${pct}"></progress><div class="row"><span>${bytes(io.bytes)} / ${bytes(io.total)}</span><span>${io.mib_per_s?num(io.mib_per_s)+" MiB/s":""}</span></div>`;
     }
   }catch{display.hidden=true;}finally{polling=false;}
 },1000);
 try{return await task();}
 catch(e){notice(e.message||String(e),true);}
 finally{clearInterval(tick);$("busy").hidden=true;$("busy").innerHTML="";$("page").inert=$("rail").inert=false;working=false;}
}
function chrome() {
 const views=Object.keys(sections).filter(k=>!workspace.includes(k)||(current&&(!detached||k==="finalize")));
 $("nav").innerHTML=views.map(k=>`${["projects","overview","library"].includes(k)?`<div class="label">${k==="projects"?"Workspace":k==="overview"?"Experiment":"Reference"}</div>`:""}<button ${action("go",k)} ${page===k?'aria-current="page"':""}>${icon(k)}${sections[k]}</button>`).join("");
 $("session").innerHTML=drive?`<div class="where"><span class="dot"></span>In this tab</div><button ${action("driveQuit")}>${icon("stop")} End session</button>`:file?`<div class="where"><span class="dot offline"></span>Offline preview</div><button ${action("launch")}>${icon("play")} Run Workshop</button>`:`<div class="where"><span class="dot"></span>Local session</div><button ${action("quit")}>${icon("stop")} End session</button>`;
 $("top").innerHTML=`<div class="crumb"><button ${action("go","projects")} class="plain">Workshop</button>${workspace.includes(page)?`<span> / </span><button ${action("go","overview")} class="plain truncate">${E(current)}</button>`:""}<span> / </span><strong>${sections[page]}</strong></div>${workspace.includes(page)?select("checkpoint",revMenu(),revision,"",true):`<div class="offline-tag"><span class="dot"></span>${drive?"On this device":file?"Saved example":"On this computer"}</div>`}`;
 if(drive)$("drive-host").innerHTML=drive.toolbar();
 document.title=sections[page]+" · "+(workspace.includes(page)?current+" · ":"")+"Neuron Workshop";
}
function render(scroll=false){
 if(!current&&workspace.includes(page))page="projects";
 chrome();
 el.innerHTML=({projects,checkpoints:checkpointPage,overview,tensors,surgery,research:researchPage,campaigns,evidence,finalize:()=>finalize(detached),library:libraryPage,guide})[page]();
 if(page==="library")updateLibrary(true);
 if(scroll){window.scrollTo(0,0);el.focus({preventScroll:true});$("nav").querySelector('[aria-current="page"]')?.scrollIntoView({block:"nearest",inline:"nearest"});}
}
function choose(ref) {
 resetLayer();
 revision=ref;heat=null;compareTo="base";method=isArchive()?"capture":data?.layout?"shared":"stage";mode="reports";
 reportName=data.results.find(r=>r.revision===ref)?.name||"";report=null;gradeFilter=caseSearch="";
}
async function loadProject(name,ref="") {
 const next=await api("open",{project:name});
 current=name;data=next;detached=false;campaignMode=isArchive()?"harvest":"campaign";
 target=(data.model.items.find(x=>x.editable)||data.model.items[0])?.name||"";
 filter="";recent=null;studyStats=null;studied="";
 choose(ref||data.results.find(r=>r.summary.eligible)?.revision||data.history.at(-1)?.id||"base");
 page="overview";render(true);
}
async function refresh(){
 if(current)data=await api("open");
 inv=await api("inventory");
}
async function loadReport(name) {
 if(!name)return;
 const info=await api("evidence",{report:name});
 if(info.revision!==revision)choose(info.revision);
 reportName=name; report=info;gradeFilter=caseSearch="";page="evidence";mode="reports";
}
async function loadMap(mode="auto",index=0){
 if(!target||isArchive())return;
 const info=data.model.items.find(x=>x.name===target);
 const large=info&&(info.bytes>67108864||info.shape.reduce((a,b)=>a*b,1)>8388608);
 const partial=!file&&(mode==="window"||(large&&mode==="auto"));
 const obj=await api(partial?"window":"inspect",{tensor:target,against:compareTo,...(partial?{index,count:32}:{})});
 heat=obj;
}
function readLocation(){
 const txt=val("weight-start");
 if(/^\d+$/.test(txt)&&Number.isSafeInteger(Number(txt)))return Number(txt);
 let coord;
 try{coord=JSON.parse(txt.startsWith("[")?txt:"["+txt+"]");}catch{}
 const shape=data.model.items.find(x=>x.name===target)?.shape;
 if(!Array.isArray(coord)||!shape||coord.length!==shape.length||coord.some((x,i)=>!Number.isSafeInteger(x)||x<0||x>=shape[i]))
    throw Error("Enter a zero-based position or one valid index per dimension, separated by commas.");
 return coord;
}
async function go(k,scroll=true) {
 if(k==="checkpoints")checkpointData=await api("checkpoint_list");
 if(!Object.hasOwn(sections,k))return;
 if(k==="evidence"&&reportName&&!report&&mode==="reports")await loadReport(reportName);
 if(k==="tensors"&&!heat&&target&&!isArchive()&&data.model.items.find(x=>x.name===target)?.editable)await loadMap();
 page=detached&&workspace.includes(k)?"finalize":k;render(scroll);
}


function diagram() {
 const cols=[[55,[80,133,186,239]],[157,[51,104,157,210,263]],[270,[29,81,133,185,237,289]],[376,[76,130,184,238]],[470,[132,185]]];
 const journey=[2,1,2,2,0];
 let edges="",nodes="",hot="",rings="";
 cols.forEach(([x,col],k)=>col.forEach((y,i)=>{
    const active=i===journey[k],fill=active?(k===2?"#f6c780":"#7ef3cd"):["#458e84","#5aa69c","#44887f"][(k+i)%3];
    if(k<cols.length-1)cols[k+1][1].forEach((b,j)=>{
      const d=cols[k+1][0],lit=active&&journey[k+1]===j;
      if(!lit&&Math.abs(y-b)>132)return;
      const p=`<path d="M${x} ${y} C${x+52} ${y} ${d-52} ${b} ${d} ${b}" fill="none" stroke="${lit?"url(#wire)":"#83cfc1"}" stroke-width="${lit?2.7:1.1}" opacity="${lit?1:.16+(i+j+k)%3*.05}"/>`;
      if(lit)hot+=p;else edges+=p;
    });
    if(active)rings+=`<circle cx="${x}" cy="${y}" r="${k===2?31:18}" fill="${fill}" opacity=".10"/><circle cx="${x}" cy="${y}" r="${k===2?22:14}" fill="none" stroke="${fill}" opacity=".53"/>`;
    nodes+=`<circle cx="${x}" cy="${y}" r="${active?k===2?11:7:5}" stroke="${fill}" stroke-width="${active?2:1.6}" fill="${active?fill:"#144847"}"/>`;
 }));
 return `<svg aria-hidden="true" viewBox="0 0 536 322"><defs><pattern width="17" height="17" id="dots" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="1" fill="#438579" opacity=".35"/></pattern><linearGradient id="wire"><stop stop-color="#7ef3cd"/><stop offset="1" stop-color="#fece85"/></linearGradient></defs><rect width="536" height="322" fill="url(#dots)"/>${edges}${hot}${rings}${nodes}</svg>`;
}
function tile(k,h,t) {
 return `<button class="panel blocklink" ${action("go",k)}><span class="tile">${icon(k)}</span><span><strong>${E(h)}</strong><small>${E(t)}</small></span><span class="trail">${icon("arrow")}</span></button>`;
}
function projects() {
 const body=`<section class="hero"><div><div class="eyebrow">Weight-space programming</div><h2>Experiment freely.<br>Keep every checkpoint.</h2><p>Change a connection, measure what improved and trace where a regression began. Bake the weights when you’re ready.</p><div class="row">${file?btn("open","Explore example","play","",offline?.info.name,!offline)+`<button class="plain" ${action("launch")}>Start editing →</button>`:btn("new","New project","plus")+`<button class="plain" ${action("example")}>Run example →</button>`}</div></div>${diagram()}</section>`;
 const list=inv.projects.length?table(["Project","Source","Type",""],inv.projects.map(p=>[
   `<strong>${E(p.name)}</strong>`,`<code>${E(p.model)}</code>`,tag(({tensor:"Tensors",example:"Example",archive:"Structural"})[p.kind]||"Project",p.kind==="example"?"blue":""),'<div class="row nowrap">'+(!file?btn("recovery","Recovery","","ghost small",p.name):"")+btn("open","Open","arrow","alt small",p.name)+"</div>"
 ])):empty("No projects yet","Create a project with your model or run the small local classifier example.");
 return body+(drive?drive.summary():"")+panel(file?"Included example":"Your projects",list,file?tag("Read-only","warn"):`<div class="row">${btn("restoreKit","Restore original files","reload","alt small")}${btn("reload","Refresh","reload","ghost small")}</div>`)+
 `<section class="grid two">${tile("library","Tool library",num(library.modules.length)+" modules, API notes and migration details.")}${tile("guide","Quick guide","Start with your model, run tests and recover an earlier version.")}</section>`+
 (drive?"":file?`<section>${panel("Edit in this browser",pad(`<p>Open a single SafeTensors, NumPy or mapped binary file. Save a notebook to continue in desktop Workshop.</p><a class="pocket-link" href="Pocket%20Workshop.html" target="_blank" rel="noopener noreferrer">Open Pocket Workshop ↗</a>`),tag("No Python needed","pass"))}</section><section>${liveHint()}</section>`:panel("Local folders",pad(`<div class="grid two"><div><h3>Model and data inputs</h3>${path(inv.input_folder)}<p class="helper">Add files here, then refresh. Keep separate tools and private data outside this folder.</p></div><div><h3>Working folder</h3>${path(inv.folder)}<p class="helper">Projects, histories and finished models live here. Keep this folder when changing Workshop versions.</p></div></div>`),tag(inv.trusted?"Trusted inputs enabled":"Safe loaders",inv.trusted?"warn":"pass")));
}
function newProject() {
 const picker=[...inv.inputs,...inv.json.map(name=>({name,kind:"JSON"}))].map(x=>`<option value="${E(x.name)}">${E(x.kind)}</option>`).join("");
 show("New project",`${input("project-name","Project name",freshProject("My experiment"),"","maxlength=64")}${field("project-kind",[["tensor","Tensor edits · change weights in place on a copy"],["archive","Structural · change shapes, graphs or whole files"],["weave","Combined network · connect separate weight blocks"],["transfer","Resume a transfer · restore a portable project"],["pocket","Pocket Workshop · reopen a browser notebook"]],"tensor","Project type")}<div><h3>Choose a local input</h3>${drive?`<p class="helper">Cancel this dialog and use <strong>Files &amp; downloads</strong> to add input files or model folders first.</p>`:path(inv.input_folder)}<p class="helper">Choose a model or Workshop transfer from Inputs. For a transfer, choose the folder containing transfer.json. To combine models, select a design JSON file or enter a design below.</p></div>${input("model-name","Relative file or folder","","model.safetensors",'list="available"')}<datalist id="available">${picker}</datalist><div id="pocket-panel" hidden><p>Select your original model above. Put its notebook under Inputs and select it here to restore every branch.</p>${input("pocket-file","Notebook path","","session.pocket.json",'list="pocket-files"')}<datalist id="pocket-files">${(inv.json||[]).map(x=>`<option value="${E(x)}"></option>`).join("")}</datalist></div><div id="design-panel" hidden><p>Use a design file above or leave the path empty to edit this plan. Model paths start in Inputs. Each stream needs the same number of stages and matching operations.</p><label class="field">Network design · JSON<textarea id="design-plan" rows="9" spellcheck="false">${E(js(designStarter()))}</textarea></label></div><div class="spaced"><small>${num(inv.inputs.length)+(inv.inputs.length===1?" entry":" entries")}${inv.truncated?" · type a longer path if needed":""}</small>${link("rescan","Scan folder again")}</div>${callout("Keep original models in Inputs to reopen them. Resuming a transfer makes an independent copy. Bring your own test cases to grade it here.")}`,btn("cancel","Cancel","","ghost")+btn("create","Create project","plus"));
}
function historyPanel(){
 const nodes=[{id:"base",label:"Original model",depth:0},...data.history];
 return panel("Checkpoints",`<div class="limit">${nodes.map(x=>`<button class="tree ${x.id===revision?"selected":""}" ${action("selectRev",x.id)} style="padding-left:${18+Math.min(5,x.depth)*17}px"><span class="node ${x.parent?"":"root"} ${x.id===revision?"active":""}"></span><div><strong>${E(displayLabel(x.label))}</strong><small>${x.parent?E(short(x.id)+" · from "+short(x.parent)+(x.changed==null?"":" · "+num(x.changed)+" changed")+(x.reserved?" · "+singular(x.reserved,"reserved input"):"")):E(short(data.base)+" · read-only")}</small></div></button>`).join("")}</div>`,tag(singular(data.history.length,"edit")),revision==="base"?"Pick an edit to inspect its history.":link("compare","Compare checkpoints")+` &nbsp;·&nbsp; ${link("revInfo","Details")}`);
}
function rows(r) {
 const {questions:q,baseline:b,candidate:c,gains:g,losses:l}=r;
 const bar=(name,count,win,gain=0,loss=0)=>`<div class="chartrow"><span>${name}</span><span class="track">${[[win,"win"],[gain,"gain"],[loss,"loss"]].map(([n,k])=>`<i class="${k}" style="width:${Math.max(0,Math.min(100,n/q*100))}%"></i>`).join("")}</span><span>${num(count)} / ${num(q)}</span></div>`;
 return bar("Original",b,b)+bar("Selected",c,c-g.length,g.length,l.length)+`<div class="legend"><span><i class="key win"></i>Correct</span><span><i class="key gain"></i>${singular(g.length,"gain")}</span><span><i class="key loss"></i>${singular(l.length,"loss","es")}</span></div>`;
}
function reportTable(list) {
 return table(["Report","Checkpoint","Correct","Gains","Losses","Grade",""],list.map(r=>[`<strong>${E(r.name)}</strong>`,E(revLabel(r.revision)),num(r.summary.candidate)+" / "+num(r.summary.questions),`<b class="pos">+${num(r.summary.gains.length)}</b>`,`<b class="${r.summary.losses.length?"neg":""}">${num(r.summary.losses.length)}</b>`,(r.conflicts?.length?tag("Other tests failed","bad"):status(r.summary)),btn("report","Inspect","arrow","alt small",r.name)]));
}
function overview(){
 const row=data.results.find(x=>x.name===reportName&&x.revision===revision);
 const m=data.model,archive=isArchive();
 const changes=archive?[["Source files",num(m.files),bytes(m.bytes)],["Model type","Archive","Complete files"]]:[["Tensors",num(m.tensors),num(m.editable)+" editable"],["Model size",bytes(m.bytes),m.format]];
 const item=row?pad(`<div class="spaced"><h3>${E(row.name)}</h3>${row.conflicts?.length?tag("Other tests failed","bad"):status(row.summary)}</div>${rows(row.summary)}<div class="spaced"><small>${singular(row.summary.passes_per_revision,"pass","es")} per model</small>${btn("report","Inspect answers","arrow","alt small",row.name)}</div>`):
 empty(revision==="base"?"Original model selected":"No scored report","Compare an edit against the original and all its ancestors.",revision==="base"?goBtn("surgery","Stage an edit","plus"):btn("gradePage","Set up tests","play","alt"));
 return head(current,data.config.model,(!archive&&!file?btn("trialSetup","Check compatibility","check","alt"):"")+goBtn("tensors",archive?"View files":"Inspect weights","tensors")+goBtn("surgery","Stage an edit","plus",""),"Project overview")+
 stat([...changes,["Checkpoints",num(data.history.length),"Original preserved"],["Finished models",num(data.children.exports.length),"Saved separately"]])+
 `<section class="grid split">${panel("Measured performance",item,row?tag("Base vs selected","blue"):"",data.config.kind==="example"?"Small trained classifier on synthetic data. The second branch is a deliberate failure control.":"Scores use the examples and pass criteria in each report.")}${historyPanel()}</section>`+
 (data.results.length?panel("All reports",reportTable(data.results),btn("gradePage","New test","plus","ghost small")):"")+
 (file?`<section>${liveHint()}</section>`:panel("Project folders",pad(`<div class="grid two"><div><h3>History and outputs</h3>${path(data.folder)}</div><div><h3>Input root for model and recipes</h3>${path(data.assets)}</div></div>`)))+
 `<section class="grid two">${tile("campaigns","Compare combinations","Run grouped trials and select candidates on a validation set.")}${tile("finalize","Bake or restore","Write a new model or roll a finished copy back through its history.")}</section>`;
}
const shape=x=>x?.shape?.length?x.shape.map(num).join(" × "):"scalar";
function tensorList(){
 const list=data.model.items.filter(x=>(x.name+" "+x.storage+" "+x.file).toLowerCase().includes(filter.toLowerCase()));
 return (list.slice(0,500).map(x=>`<button class="choose ${target===x.name?"selected":""}" ${action("tensor",x.name)}><strong class="mono">${E(x.name)}</strong><small>${E(shape(x))} · ${E(x.storage)} · ${bytes(x.bytes)} ${x.editable?"":tag("Locked","warn")}</small></button>`).join("")||empty("No matching tensors","Try a shorter search."))+
 (list.length>500?`<div class="note">Showing 500 of ${num(list.length)}. Refine the search.</div>`:"");
}
function swatches(){
 const a=heat.grid[mapType]||heat.grid.mean,rows=a.length,cols=a[0].length;
 const extent=mapType==="density"?1:Math.max(1e-25,...a.flat().map(Math.abs));
 return `<div class="swatches" style="grid-template-columns:repeat(${cols},minmax(0,1fr))">${a.map((r,i)=>r.map((x,j)=>{
   const u=Math.abs(x)/extent,base=x<0?[190,90,43]:[5,111,100],bg=base.map(t=>Math.round(t*u+241*(1-u)));
   return `<i style="background:rgb(${bg.join(",")})" title="Row block ${i} · column block ${j} · ${decimal(x)}"></i>`;
 }).join("")).join("")}</div><div class="spaced"><span class="gold">${mapType==="mean"?decimal(-extent):"0"}</span><small>${rows} × ${cols} blocks</small><span class="pos">${decimal(extent)}</span></div>`;
}
function packingInfo(info){
 if(!info?.codec)return "";
 if(!Array.isArray(info.physical_shape)){
   const detail=info.vector_width>1?`Only vectors of ${num(info.vector_width)} coefficients are representable. Unselected coefficients are protected.`:
     info.block_width?`Each block stores ${num(info.block_width)} coefficients.`:"Use the stored axis order.";
   return `<details><summary>${E(info.codec)} · ${E(info.storage)} · fixed scale</summary><p>${E(detail)} Small changes may round away.</p></details>`;
 }
 const grid=info.block?`${info.block[0]} × ${info.block[1]} blocks`:info.group_size?`groups of ${num(info.group_size)}`:info.channels>1?`channels on axis ${num(info.axis)}`:"per-tensor scale";
 const order=info.input_first?"Input × output":info.shape.length===2?"Output × input":"Stored axis order";
 return `<details open><summary>${E(order)} · ${E(info.bits)} bits · ${E(grid)}</summary><p>The file stores ${E(info.physical_shape.join(" × "))} packed entries. Use the decoded dimensions above for edits. ${info.input_first?"For a dense forward pass set <code>transpose</code> to true.":""} Shared scales and formats stay fixed. A small change may round away.</p><small>Frozen arrays</small><pre>${E(info.frozen.join("\n"))}</pre></details>`;
}
function tensorWindow(info,h){
 const last=h.start+h.count;
 const status=`${num(h.start)}–${num(last-1)} of ${num(h.total)}`;
 const text=h.access==="direct"?`${bytes(h.source_bytes)} of source weight data read`:`${bytes(h.source_bytes)} container member decoded`;
 const value=n=>`<span title="${E(n)}">${decimal(n)}</span>`;
 const results=table(["Index","Before","Selected","Change",""],h.rows.map(p=>[
   `<code>${E(JSON.stringify(p.index))}</code>`,value(p.before),value(p.value),p.value!==p.before?`<strong class="pos">${value(p.delta)}</strong>`:em,`<div class="row">${link("editAt","Edit",JSON.stringify(p.index))}${link("forecastAt","Forecast",JSON.stringify(p.index))}</div>`]));
 return pad(`<div class="spaced"><div><h3 class="mono">${E(target)}</h3><small>${E(shape(info))} · ${E(info.storage)} · ${num(h.total)} elements</small></div>${tag("Coordinate preview","blue")}</div>
 ${packingInfo(info)}
 <div class="grid two">${input("weight-start","Position or coordinates",h.start,"0 or [2, 10]")}${field("against",revMenu(),compareTo,"Compare with")}</div>
 <div class="spaced"><div class="actions">${btn("jumpWeight","Go to position","arrow","small")}${btn("weightPage","Previous","","alt small",Math.max(0,h.start-32),h.start===0)}${btn("weightPage","Next","","alt small",last,last>=h.total)}</div>${btn("scanTensor","Scan whole tensor","play","flat small")}</div>
 <div class="spaced"><strong>${E(status)}</strong>${tag(num(h.changed)+" changed in view",h.changed?"blue":"")}</div>
 <small>${E(text)}${h.patches.streamed?" · streamed patch":""}${h.patches.sparse?" · sparse patch":""}. This preview checks the selected range. Verify the full checkpoint before using it.</small>`)+results;
}
function tensorDetail(){
 const info=data.model.items.find(x=>x.name===target);
 if(!info)return empty("Choose a tensor");
 if(!info.editable)return pad(callout(E(info.locked)||"Inspection only for this storage type.","warn")+`<p>${E(info.file)}</p>`);
 if(!heat||heat.name!==target)return pad(btn("inspect","Calculate statistics","play"));
 const h=heat;
 if(Array.isArray(h.rows))return tensorWindow(info,h);
 return pad(`<div class="spaced"><div><h3 class="mono">${E(target)}</h3><small>${E(shape(info))} · ${E(h.storage)} · ${num(h.elements)} elements</small></div><div class="actions">${file?"":btn("weightPage","Coordinates","","flat small",0)}${btn("editTensor","Edit","surgery","alt small")}</div></div>${packingInfo(info)}<div class="grid two">${field("against",revMenu(),compareTo,"Compare with")}${field("measure",[["mean","Mean value"],["rms","RMS magnitude"],["density","Nonzero fraction"],["change_rms","RMS difference"],["changed","Changed entries"]],mapType,"Map")}</div><div id="swatch">${swatches()}</div>
 <div class="grid two"><div><small>Nonzero weights</small><h2>${Number((100*h.density).toFixed(4))}%</h2><small>${num(h.nonzero)} / ${num(h.elements)}</small></div><div><small>Changed entries</small><h2>${num(h.changed)}</h2><small>${num(h.became_zero)} became zero · ${num(h.became_nonzero)} became nonzero</small></div></div>
 <details><summary>Distribution and empty rows</summary>${table(["Min","Max","Mean","RMS"],[[h.minimum,h.maximum,h.mean,h.rms].map(decimal)])}<p class="helper">${num(h.rows?.all_zero)} empty rows, ${num(h.columns?.all_zero)} empty columns. Additional dimensions are flattened for the grid.</p></details>`)
 + (h.peaks.length?table(["Index","Before","Selected","|Δ|",""],h.peaks.map(p=>[`<code>${E(JSON.stringify(p.index))}</code>`,decimal(p.before),decimal(p.value),decimal(Math.abs(p.value-p.before)),link("editAt","Edit",JSON.stringify(p.index))])):"");
}
let mapOpen=false, layerResult=null, layerQuery="", layerView="groups", layerOrder="changed", layerOffset=0, layerGroup=null;
function resetLayer(){
 mapOpen=false;layerResult=null;layerGroup=null;layerOffset=0;layerQuery="";
}
const ratio=x=>Number.isFinite(x)?(100*x).toLocaleString("en-US",{maximumFractionDigits:4})+"%":em;
function trialDialog(x){
 const done=x.executed;
 const heading=done?"Compatibility results":"Check model compatibility";
 const scope=`<p><strong>${E(x.format)} · ${bytes(x.size)}</strong> · ${singular(x.files,"file")} · ${num(x.locked)} locked tensors</p>`;
 const rows=x.probes.map(w=>[E(w.storage),`<code>${E(w.tensor)}</code><br><small>${E(JSON.stringify(w.index))}</small>`,decimal(w.before),decimal(w.stored)]);
 const coverage=`<p>${singular(x.probes.length,"probe")} · ${E(x.scope)}. This check covers the selected coordinates. Other tensors, tasks and runtimes need their own tests.</p>${rows.length?table(["Storage","Tensor and index","Before",done?"Reopened":"Proposed"],rows):""}`;
 const excluded=x.skipped.length?callout(`<strong>${num(x.skipped.length)} untested groups</strong>${x.skipped.map(y=>`<p>${E(y.group)} · ${E(y.reason)}</p>`).join("")}`,"warn"):"";
 if(done){
   const n=x.native_check;
   const runtime=n?`<h3>Runtime check</h3><p>${singular(n.cases,"input")} × ${num(n.repeats)} passes on each copy. ${num(n.incomplete)} incomplete, ${num(n.unstable)} unstable, ${num(n.different_first_pass)} changed answers in the first pass.</p>`:`<p>Storage checked. No model inference was requested.</p>`;
   return show(heading,`${scope}${callout(`<strong>${x.passed?"Selected checks passed":"Partial result"}</strong><p>${num(x.verified_changes)} isolated changes reopened. The original files recovered byte for byte. The project stayed unchanged.</p>`,x.passed?"":"warn")}${runtime}<small>This test does not measure answer quality or approve a release.</small>${coverage}${excluded}`,btn("cancel","Done","check"),true);
 }
 const inputs=data.panel?.cases?.slice(0,2).map(k=>k.input)??[[1,0],[0,1]];
 const runtime=x.probes.length?`<label class="check"><input id="test-runtime" type="checkbox"> Also test a local runtime on both copies</label>
 <div id="test-runtime-options" hidden>${runtimeBox()}${area("compat-inputs","Example inputs",{inputs,batch_size:1,repeats:2},6,false)}</div>`:"";
 show(heading,`${scope}<p>Try an isolated change in a disposable copy of the original model. Reopen the native export, restore the source files, and compare their hashes. This does not change your project or run the selected branch.</p>${coverage}${excluded}
 ${callout(`Allow about <strong>${bytes(x.temporary_estimate)}</strong> of temporary space in this workspace. Rewriting compressed files may take more. Large models can take several minutes.`,"warn")}${runtime}`,btn("cancel","Cancel","","alt")+btn("trialRun","Run disposable check","play","", "",!x.probes.length),true);
}
function layerMap(){
 const a=layerResult;
 const controls=btn("exitLayers","Tensor inspector","tensors","alt")+btn("layerSetup",a?"Compare again":"Choose reference","fork");
 let body=head("Layer map","Where did stored weights change across the model?",controls,"Weights");
 if(!a)return body+panel("Inspect the model",pad(`<p>Scan numeric weights and compare with any checkpoint. Large models can take several minutes. Both base checks include every file.</p>${btn("layerSetup","Choose reference","fork")}`));
 const h=a.totals;
 const stats=stat([
   ["Nonzero weights",ratio(h.after.density),ratio(h.before.density)+" before"],
   ["Changed values",num(h.changed),num(h.reversed_sign)+" reversed sign"],
   ["Newly empty rows",num(h.lost_rows),num(h.became_zero)+" values became zero"],
   ["Newly occupied rows",num(h.gained_rows),num(h.became_nonzero)+" values became nonzero"]
 ]);
 const issues=[...a.invalid,...a.skipped];
 const details=issues.length?callout(`<details><summary>${singular(issues.length,"tensor")} excluded · ${num(a.invalid.length)} invalid · ${num(a.skipped.length)} locked</summary>${table(["Tensor","Reason"],issues.slice(0,100).map(w=>[E(w.name),E(w.reason)]))}${issues.length>100?"<small>Showing the first 100. Download the report for the full list.</small>":""}</details>`,a.invalid.length?"error":"warn"):"";
 const bar=`<div class="spaced"><div><div class="eyebrow">Reference → selected</div><h3>${E(revLabel(a.against))} → ${E(revLabel(a.revision))}</h3></div>${btn("layerSave","Save report","","alt small")}</div>
 <div class="spaced"><div class="row">${tag(singular(h.tensors,"tensor"),"blue")}${tag(num(h.elements)+" values")}${a.match?tag("Contains “"+a.match+"”"):""}</div><small>${file?"Saved example · ":""}${bytes(a.measured_bytes)} measured · ${bytes(a.reused_bytes)} reused</small></div>`;
 const filters=`<div class="layer-filters">
 ${input("layer-query","Filter results",layerQuery,"Name, group or storage")}
 ${field("layer-order",[["changed","Most changes"],["lost","Most empty rows added"],["active","Lowest density"],["size","Most weights"],["label","Name"]],layerOrder,"Sort by")}
 ${tabs("layerTab",layerView,[["groups","Layers"],["weights","Tensors"]])}</div>
 <div id="layer-rows">${layerRows()}</div>`;
 return body+`<div class="stack">${bar}${stats}${details}
 <section class="panel"><div class="pad stack">${filters}</div></section>
 <details class="panel pad"><summary>How to read the map</summary><p>The upper gray line shows reference density. The lower line shows selected density. Both use the fraction of decoded values that are nonzero. Layer labels group related tensor names for display. Select a layer to see its members.</p><p>A row is one slice of the first dimension. Scalars and vectors each count as a single row. An empty row alone does not establish whether a neuron affects an answer. Run a test or a causal intervention to check that.</p><p>Energy support is the square of the sum of squared weights divided by the number of weights times the sum of their fourth powers. Equal magnitudes give 100%. We report 0% for an all-zero tensor.</p><p>Cached summaries require a matching model and both ordered edit histories. Progress reports weight bytes measured during this scan separately from integrity checks. The original files are rechecked before and after each scan.</p></details></div>`;
}
function layerRows(){
 const a=layerResult;if(!a)return "";
 const groups=layerView==="groups";
 const q=layerQuery.toLowerCase().trim();
 const list=a[layerView].filter(w=>(groups||layerGroup===null||w.group===layerGroup)&&(!q||[w.group,w.name,w.storage].some(x=>x?.toLowerCase().includes(q))));
 const natural=new Intl.Collator("en",{numeric:true,sensitivity:"base"});
 const order=(x,y)=>natural.compare(x.name??x.group,y.name??y.group);
 const sort={changed:(x,y)=>y.changed-x.changed||y.lost_rows-x.lost_rows,
  lost:(x,y)=>y.lost_rows-x.lost_rows||y.became_zero-x.became_zero,
  active:(x,y)=>x.after.density-y.after.density,
  size:(x,y)=>y.elements-x.elements,label:order}[layerOrder];
 list.sort((x,y)=>sort(x,y)||order(x,y));
 const p=layerOffset, count=24;
 const nav=(groups||layerGroup===null)?"":`<div class="spaced"><strong class="mono">${E(layerGroup)}</strong>${link("layerTab","All tensors","weights")}</div>`;
 const title=`<div class="spaced"><small>${num(list.length)} results${list.length>count?" · "+num(p+1)+"–"+num(Math.min(p+count,list.length)):""}</small><div class="row"><span class="layer-key">Reference</span><span class="layer-key selected">Selected</span></div></div>`;
 const page=list.slice(p,p+count).map(w=>{
  const label=groups?w.group:w.name;
  const text=groups?singular(w.tensors,"tensor"):w.storage+" · "+(w.shape.length?w.shape.join(" × "):"scalar");
  const details=groups?singular(w.elements,"value"):"Energy support "+ratio(w.after.energy_support);
  const bar=(d,ref)=>`<div class="density-bar${ref?" ref":""}"><span style="width:${100*d}%"></span></div>`;
  const spot=groups?"":`<details><summary>Rows</summary><small>${num(w.changed_rows)} changed of ${num(w.rows)} rows</small>${[["Newly empty",w.first_lost],["Newly occupied",w.first_gained],["Changed",w.first_changed]].map(([k,v])=>v.length?`<div class="helper">${k} · ${v.map(n=>file||w.shape.length<2?num(n):link("layerRow",num(n),JSON.stringify([label,n]))).join(", ")}</div>`:"").join("")}<small>First eight row indices in each group, starting from zero.</small></details>`;
  return `<div class="layer-entry">
   <div class="layer-name">${link(groups?"layerDrill":"layerTensor",label,label)}<small>${E(text)} · ${E(details)}</small></div>
   <div class="layer-meter"><div class="spaced"><small>${ratio(w.before.density)}</small><strong>${ratio(w.after.density)}</strong></div>
   ${bar(w.before.density,true)}${bar(w.after.density,false)}</div>
   <div class="layer-count"><strong>${num(w.changed)}</strong><small>changed · ${singular(w.reversed_sign,"sign flip")}</small></div>
   <div class="layer-loss"><span class="${w.lost_rows?"layer-alert":""}">${num(w.lost_rows)} newly empty</span><small>${num(w.gained_rows)} newly occupied</small>${spot}</div>
  </div>`;
 }).join("");
 const pager=list.length>count?`<div class="spaced mt">${btn("layerMove","Previous","","alt small",p-count,p<1)}${btn("layerMove","Next","","alt small",p+count,p+count>=list.length)}</div>`:"";
 return nav+title+(page||empty("No matching layers","Clear the filter or compare a different selection."))+pager;
}
function layerUpdate(p=0){
 layerOffset=p;
 if($("layer-rows"))$("layer-rows").innerHTML=layerRows();
}
function layerSetup(){
 const compare=layerResult?.against??compareTo;
 const size=data.model.items.reduce((v,x)=>v+(x.editable?x.bytes:0),0);
 show("Map layer changes",`<p>Compare stored values with <strong>${E(revLabel(revision))}</strong> selected. Each item with a numeric decoder is measured. Unavailable storage is listed separately.</p>
 ${field("layer-compare",revMenu(),compare,"Reference checkpoint")}
 ${file?"":input("layer-match","Only include names containing",layerResult?.match||"","All tensors")}
 <small>${file?"Open a saved comparison from the example.":"Up to "+bytes(size)+" of numeric storage, plus file checks. Large models can take several minutes."}</small>`,btn("cancel","Cancel","","alt")+btn("layerRun",file?"View comparison":"Scan weights","play"));
}
async function layerInspect(name,row){
 const old=target, previous=compareTo;
 target=name;compareTo=layerResult.against;
 try{
  if(row===undefined)await loadMap();
  else {
   const info=data.model.items.find(x=>x.name===name);
   await loadMap("window",[row,...info.shape.slice(1).map(()=>0)]);
  }
 }catch(e){target=old;compareTo=previous;throw e;}
 filter="";mapOpen=false;render(true);
}

function tensors(){
 if(mapOpen&&layerResult&&!isArchive())return layerMap();
 if(isArchive())return head("Structural archive","This project tracks whole files and can change model shapes.",goBtn("surgery","Capture a model","plus",""))+stat([["Files",num(data.model.files)],["Source size",bytes(data.model.bytes)],["Checkpoints",num(data.history.length)],["Exports",num(data.children.exports.length)]])+`<section class="grid two">${historyPanel()}${panel("Source",pad(`<p>${E(data.config.model)}</p><p class="muted">Open a second tensor project from a supported file for per-weight inspection.</p>`))}</section>`;
 return head("Weights","Explore density and movement at the selected checkpoint.",btn("compare","Compare checkpoints","fork","alt")+btn("layers","Layer map","overview"))+
 `<section class="grid browse">${panel("Tensors",pad(input("tensor-search","Filter by name, storage or file",filter,"Search weights"))+`<div id="tensors" class="tall">${tensorList()}</div>`,tag(num(data.model.tensors)))}${panel("Tensor inspector",`<div id="tensor-detail">${tensorDetail()}</div>`,tag(short(revision),"blue"))}</section>`;
}


function previewPane(){
 const inputs=data.panel?data.panel.cases.slice(0,2).map(x=>x.input):[[1,0],[0,1]];
 return `<div class="grid split">${panel("Watch an input change",pad(`<p class="muted">Compare a prompt, signal or batch with a saved checkpoint. The second pass reverses input order. This preview does not grade answers.</p>${field("watch-against",revMenu(),"base","Compare with")}${runtimeBox()}${area("watch-inputs","Inputs · JSON",{inputs,batch_size:1,repeats:2},9)}${btn("probe","Run both versions","play")}`))}<div class="stack" id="watch-output">${panel("Live comparison",empty("Ready for input","Provide one entry per case in the inputs list. For a language model, supply strings. For dense layers, supply vectors."))}${historyPanel()}</div></div>`;
}
function probeResult(data){
 const compact=value=>typeof value==="string"?value:JSON.stringify(value);
 const blocks=data.rows.map((r,i)=>panel("Input "+(i+1),pad(`<h3>Earlier</h3><pre>${E(compact(r.before[0].answer))}</pre><h3>Selected</h3><pre>${E(compact(r.after[0].answer))}</pre>
 ${r.complete?"":callout("An answer ended before a stop token.","warn")}
 ${r.repeated_same===false?callout("The repeated outputs differ. Review all passes.","warn"):""}
 ${r.first==null?"":`<p>First differing ${E(r.unit)} · ${E(r.first)}</p>`}
 ${r.layers.length?table(["Layer","Changed","Max |Δ|"],r.layers.map(x=>[E(x.layer),num(x.count),decimal(x.max_abs)])):""}
 <details><summary>All passes and first token scores</summary><pre>${E(js(r))}</pre></details>`),tag(r.different?"Changed":"Same output","blue"))).join("");
 $("watch-output").innerHTML=callout("Preview only. Use "+link("gradePage","Evidence")+" to measure correctness.")+blocks+
 (data.cache?panel("Weight reuse",pad(`<p>${num(data.cache.hits)} cache hits · ${bytes(data.cache.decoded_bytes)} decoded</p><small>Unchanged tensors are shared across these passes.</small>`)):"");
}

const modes={
 forecast:["Storage forecast","Find out which weight changes the file can actually store."],
 strength:["Test strengths","Screen a direction on a named path."],
 pathgain:["Trace path","Measure the signal through a matrix product."],
 preview:["Live preview","Compare inputs."],
 pack:["Mixed precision","Choose named ONNX constants and a byte budget. Check the proposed storage against native model outputs before delivery."],
 signals:["Record layers","Record independently matched events and test connections across projects."],
 shared:["Shared network","Inspect and train physical cross-stream weights."],
 batch:["Stage batch","Compare several weight changes from one parent without chaining them together."],
 stage:["Direct weights","Change individual coordinates, ranges or whole matrices. Chain multiple operations into one checkpoint."],
 lora:["Merge adapter","Choose a PEFT folder for LoRA, rsLoRA, DoRA, IA³, LoHa or LoKr. You can also use paired Workshop factors. Review the target weights before staging. A completed bake runs without the adapter."],
 wire:["Find connections","Match channel responses on calibration examples and independent paired checks. Shuffle controls filter weak matches. Review proposed edits in Campaigns before testing."],
 graft:["Wire donor","Blend incoming rows and outgoing columns together. For gated blocks add the gate matrix to both sides. Verify the effect after rounding."],
 bias:["Bias","Enter index and delta pairs for one named vector. Each requested shift must survive rounding."],
 merge:["Merge models","Choose matching weights from two or more files. Each model contributes a change relative to the original host or a specified reference. Use names to map keys, and guards to preserve responses."],
 preference:["Preferences","Teach a single choice between two output rows. Supply features, chosen and rejected arrays plus matching fields with the _val suffix for independent validation. Add anchors to protect prior responses."],
 projection:["Fit projection","Estimate a low-rank edit from X and Y_delta. Validate with independent X_val and Y_val. Protected feature rows go in protect. The guard measures the actual stored change."],
 fit:["Fit readout","Train a correction on local features. The NPZ must contain features and classes. Add anchors for directions you want to protect."],
 capture:["Capture files","Record a new version of the whole model, including structural changes. Select a file or dedicated folder in the inputs."],
 grow:["Grow block","Insert donor channels inside a SafeTensors feed-forward block. For a directory, map each block and supply width_field with count_field or block_count."]
};
function scalar(op="add",index=[]) {
 const name=data.model.items.find(x=>x.name===target&&x.editable)?.name||data.model.items.find(x=>x.editable)?.name||"your.weight";
 const tensor=data.model.items.find(x=>x.name===name);
 return {target:name,op,slice:index.length?index:(tensor?.shape||[1,1]).map(()=>0),value:0.01};
}
function template(m) {
 const edit=scalar(),block={up:"ffn.up.weight",down:"ffn.down.weight",activation:"relu"};
 return ({stage:{label:"Weight trial",edits:[edit],limits:{collateral:0,erased:0}},lora:{strength:1},wire:{sites:[{host:block,donor:block,strength:0.1,match:{count:1,minimum:0.7},...Object.fromEntries(["fit_host","fit_donor","check_host","check_donor"].map(key=>[key,{file:"captures.npz",key}]))}]},graft:{label:"Blend first channel",pairs:[{host:block,donor:block,sources:[0],targets:[0],strength:0.1}]},bias:{target:data.model.items.find(x=>x.editable&&x.shape.length===1)?.name||"head.bias",deltas:"0:0.01,1:-0.01"},merge:{label:"Merge directions",targets:[edit.target],sources:[{model:"donor-a.npz",weight:1},{model:"donor-b.npz",weight:1}],method:"ties",density:0.5,scale:0.25},preference:{label:"Preference fit",target:edit.target,max_norm:1,beta:0.1,steps:64},projection:{label:"Protected fit",target:edit.target,rank:4,ridge:0.01,max_drift:0.00001,max_worsened:0},fit:{label:"Head correction",target:edit.target,passes:4},pack:{weights:{matrix:{choices:["F32","F16","INT8"],axis:1}},budget:1024},grow:{label:"Append first channel",pairs:[{host:block,donor:block,sources:[0],gain:0.1}]}})[m];
}
function setupEdit(index){
 method="stage";
 const e=template(method);if(index)e.edits[0].slice=JSON.parse(index);
 const previous=draft("plan-stage",null);
 if(previous&&previous!==js(e)&&!confirm("Start a new draft for the selected weight? This replaces the unsaved recipe in this tab."))return;
 drafts.set(keyFor("plan-stage"),js(e));page="surgery";render(true);
}
function guided(){
 const pick=data.model.items.filter(x=>x.editable);
 const current=pick.find(x=>x.name===target)||pick[0];
 if(!current)return callout("No editable floating point tensors in this model. A structural project can still capture a new version.","warn");
 let first;
 try {first=JSON.parse(draft("plan-stage","{}")).edits?.at(-1);}catch{}
 const idx=first?.target===current.name&&first.slice?first.slice:current.shape.map(()=>0);
 return `<details open><summary>Build a weight operation</summary><div class="stack">
 ${input("direct-target","Tensor name",current.name,"",'list="editable"')}<datalist id="editable">${pick.slice(0,3500).map(x=>`<option value="${E(x.name)}">${E(shape(x))}</option>`).join("")}</datalist><small id="target-shape">${E(shape(current))} · ${E(current.storage)} · zero-based indices</small>
 <div class="grid two">${field("direct-op",[["add","Add"],["scale","Multiply"],["set","Set value"]],"add","Operation")}${input("direct-value","Number","0.01","","type=number step=any")}</div>
 ${input("direct-slice","Coordinate or slice",JSON.stringify(idx),"[0, 3]")}<p class="helper">One item per axis. Use <code>null</code> for all entries or <code>[start, stop]</code> for a range. Stop is exclusive.</p>
 <div class="row">${btn("direct","Use as only edit","surgery","alt small","only")}${btn("direct","Append to recipe","plus","ghost small","add")}</div></div></details>`;
}
function direct(which) {
 const name=val("direct-target"),op=val("direct-op"),entry=data.model.items.find(x=>x.name===name&&x.editable);
 if(!entry)throw Error("Select an editable tensor in this model.");
 const v=Number(val("direct-value"));if(!Number.isFinite(v)||!val("direct-value"))throw Error("Enter a finite value.");
 let slice;try{slice=JSON.parse(val("direct-slice"));}catch{throw Error("Enter an index list such as [0, 2].");}
 if(!Array.isArray(slice)||slice.length!==entry.shape.length)throw Error("Supply one item per tensor axis.");
 const edit={target:name,op,slice,[op==="scale"?"scale":"value"]:v};
 if(op!=="scale"&&slice.some(x=>Array.isArray(x)||x===null))edit.broadcast=true;
 const recipe=obj("plan-stage");
 if(which==="add"){if(!Array.isArray(recipe.edits))throw Error("Add an edits array to the recipe.");recipe.edits.push(edit);}
 else recipe.edits=[edit];
 target=name;heat=null;$("plan-stage").value=js(recipe);remember("plan-stage");notice("Recipe updated. Stage the checkpoint to apply it.");
}
function signalPane(){
 const block={up:"ffn.up.weight",down:"ffn.down.weight",activation:"relu"};
 const defaults={layers:["@input"],batches:[1,4],repeats:2,cases:Array.from({length:16},(_,i)=>({id:"event-"+i,split:i<8?"fit":"check",input:[i,Math.round(Math.sin(i)*10)]}))};
 const sample={sites:[{host:block,donor:block,host_layer:"@input",donor_layer:"@input",strength:.1,match:{count:2}}]};
 const local=data.children.signals||[];
 const donors=inv.projects.filter(p=>p.kind!=="archive").flatMap(p=>(p.signals||[]).map(s=>[JSON.stringify([p.name,s]),p.name+" · "+s]));
 return `<div class="grid two">${panel("Capture responses",pad(`
 <p>Collect the states entering the block you plan to edit. Supply at least four independent events per split and reuse the same IDs on the other model.</p>
 ${input("signal-name","New recording",fresh("Signals "+short(revision),local))}
 ${runtimeBox()}
 ${area("signal-settings","Events and layer names",defaults,12)}
 <small>Use your own inputs. Give related events a shared source ID. Keep every source in one split. Each check needs an independent source.</small>
 ${btn("record","Record layers","play")}`),tag(short(revision),"blue"))}
 <div class="stack">${panel("Match two recordings",local.length&&donors.length?pad(`
 ${field("host-signal",local,local.at(-1),"Host recording on this checkpoint")}
 ${field("donor-recording",donors,"","Donor project and original recording")}
 <label class="check"><input type="checkbox" id="other-senses"> Allow different inputs for the same event, such as audio and an image</label>
 ${area("measured-pair","Layer and tensor mapping",sample,10,false)}
 ${btn("pair","Find connections","play")}`):empty("No recordings yet","Record the host and the original donor in their own projects, then return here to match them."))}
 ${panel("What to measure",pad(`<p><code>@input</code> and <code>@output</code> use numerical values directly. For an intermediate layer, enable tracing in the runtime and select the trace name.</p><p>A dense layer emits a name such as <code>0.embed</code>. ONNX, OpenVINO and Transformers accept a <code>layers</code> list. For a text model use <code>encoder.1</code> or <code>decoder.-1</code>.</p><p>Keep both sets of events out of later tests. A correlation alone cannot certify a change.</p>`))}</div></div>`;
}
function designStarter(){
 const channels=(name)=>({name,model:name+".npz",layers:[{weight:"0.weight",bias:"0.bias"},{weight:"2.weight",bias:"2.bias"}]});
 return {format:"onnx",streams:["left","right"].map(channels),layers:[{activation:"relu"},{}]};
}
function showMatrix(value) {
 const names=value.streams;
 const grid=value.stages.map(s=>{
   const cells=s.cells;
   const rows=names.map(tag=>[`<strong>${E(tag)}</strong>`,...names.map(source=>{
     const x=cells.find(c=>c.target===tag&&c.source===source);
     const type=source===tag?"own":x.active?"live":"none";
     return `<div class="weightbox ${type}"><strong>${num(x.active)} / ${num(x.total)}</strong><small>${num(x.changed)} changed</small><small>RMS ${decimal(x.rms)}</small></div>`;
   })]);
   return `<div class="spaced"><h3>${E(s.weight)} · ${E(s.shape.join(" × "))}</h3>${tag(E(s.activation))}</div>`+table(["To ↓   From →",...names],rows);
 }).join("");
 show("Physical connections",`<p>Each cell shows the nonzero coefficients and total slots for one direction. Diagonal blocks hold the original weights. Green blocks carry signals between streams.</p>${grid}`,
     (value.stages[0].stage>0?btn("matrix","Earlier","","alt",Math.max(0,value.stages[0].stage-8)):"")+
     (value.next!==null?btn("matrix","More depths","arrow","alt",value.next):"")+btn("cancel","Done","check"),true);
}
function linksPane(){
 const l=data.layout,streams=l.streams,stages=l.stages;
 const first=stages[0],sample={name:"One connection",stage:0,source:streams[0],target:streams[1],inputs:[0,1],outputs:[0,1],value:[[0.01]]};
 if(first.shape.length!==2)sample.value={file:"kernel.npy"};
 const npz=inv.inputs.filter(x=>x.name.toLowerCase().endsWith(".npz"));
 const edit=(id,label)=>input(id,label,draft(id,""),"Relative path in Inputs",'data-save="1" list="batches"');
 return `<div class="grid split"><div class="stack">
 ${panel("Shared weight blocks",pad(`<div class="row">${streams.map(k=>tag(E(k),"blue")).join("")}</div>
 <p>Each stage uses one matrix or kernel. You can connect any two of the marked streams by editing the space between their original weight blocks.</p>
 ${table(["Stage","Operation","Weight shape"],stages.map((s,i)=>[num(i),E(s.activation),E(s.shape.join(" × "))]))}
 <div class="spaced"><small>${E(short(revision))}</small>${btn("matrix","View stored connections","tensors","alt","0")}</div>`),tag(singular(streams.length,"stream")))}
 ${panel("Connect by hand",pad(`<p>Use stage numbers starting at zero. Ranges select local channels. Leave out both ranges to fill a whole block.</p>
 ${area("link-plan","Connections · JSON",{label:"New path",links:[sample]},11)}
 ${btn("connect","Stage connections","fork")}`))}
 </div><div class="stack">
 ${panel("Learn connections",pad(`<p>Train the new paths while keeping the original weights fixed. Use separate NPZ files with input and target arrays.</p>
 <details><summary>Required array names</summary><p>Use one row per example. Supply every input plus integer class IDs for at least one output. Include <code>sources</code> for related observations that must stay on one side of the split.</p>
 ${table(["Stream","Input","Class IDs"],streams.map(k=>[E(k),E("input."+k),E("target."+k)]))}</details>
 <datalist id="batches">${npz.map(x=>`<option value="${E(x.name)}"></option>`).join("")}</datalist>
 ${edit("link-fit","Training data") }
 ${edit("link-val","Independent validation data")}
 ${input("link-run","Experiment name",fresh("New connections",data.children.training||[]))}
 ${area("link-options","Training settings · JSON",{epochs:20,step:0.003,batch:128,limit:0.75,loss_cost:2},7)}
 ${btn("crossfit","Fit and stage","play")}`),"","Review the validation losses. Only an independent test can approve the checkpoint.")}
 ${panel("Measure influence",pad(`<p>Rotate one input across the examples and measure how other outputs move. Use a batch of at least three different examples.</p>
 ${edit("link-probe","Inputs for the probe · NPZ")}
 ${btn("influence","Compare with original","play","alt")}`),"","Dependence alone does not establish better answers.")}
 </div></div>`;
}
function connectionSummary(value){
 const rows=value.after.map((x,i)=>[E(x.source),E(x.target),decimal(value.before[i].rms),decimal(x.rms),x.affected.map(num).join(" · ")]);
 show("Measured influence",`<p>For each rotation, count responses that moved beyond the tolerance. The two middle columns show the RMS change in scores.</p>
 ${table(["Input","Output","Original","Selected","Affected"],rows)}<p>${num(value.examples)} examples · shifts ${E(value.shifts.join(", "))} · tolerance ${E(value.epsilon)}</p>`,btn("cancel","Done","check"),true);
}

function pathLayers(){
 const given=data.runtime?.layers;
 if(given?.length)return given;
 const first=data.model.items.find(x=>x.name===target&&x.shape.length===2)||data.model.items.find(x=>x.shape.length===2);
 return [{weight:first?.name||"head.weight",...(first?.input_first?{transpose:true}:{})}];
}

let forecastResult=null;
function sampleForecast(index){
 const p=scalar(),point=index?JSON.parse(index):p.slice;
 return {direction:[{target:p.target,index:point,delta:0.1}],scales:[0,0.05,0.1,0.2,0.4,0.6,0.8,1,1.25,1.5,2]};
}

function readForecastDraft(fallback){
 try{
  const value=JSON.parse(draft("forecast-plan",js(fallback||sampleForecast())));
  if(!Array.isArray(value.direction)||!Array.isArray(value.scales)||
     value.direction.length>128||!value.direction.length||value.direction.some(d=>!Array.isArray(d?.index)))return null;
  return value;
 }catch{return null;}
}
function forecastForm(p){
 if(!p)return callout("Check the JSON plan or reset it to restore the coordinate editor.","warn");
 const list=data.model.items.filter(t=>t.editable).slice(0,3000);
 return `<datalist id="fc-tensors">${list.map(x=>`<option value="${E(x.name)}">${E(shape(x))}</option>`).join("")}</datalist>
 ${p.direction.map((d,i)=>`<div class="fc-entry"><div class="spaced"><strong>Weight ${num(i+1)}</strong>${p.direction.length>1?link("fcDrop","Remove",i):""}</div>
 ${input("fc-target-"+i,"Tensor",d.target,"",'list="fc-tensors"')}
 <div class="fc-controls">${input("fc-pos-"+i,"Index",d.index.join(", "),"0, 1") }${input("fc-delta-"+i,"Delta",d.delta,"0.1")}</div></div>`).join("")}
 <div class="spaced">${link("fcAppend","+ Add weight")}<small>Zero-based positions</small></div>
 ${input("fc-scales","Strengths",p.scales.join(", "))}
 <div id="fc-help" role="status"><small>Separate strengths with commas.</small></div>`;
}
function invalidateForecast(){
 forecastResult=null;
 if($("forecast-detail"))$("forecast-detail").innerHTML=callout("The direction changed. Preview storage again.");
}
function writeForecastForm(){
 const entries=document.querySelectorAll("#fc-editor .fc-entry");
 if(!entries.length)return true;
 const help=$("fc-help");
 try{
    const numeric=x=>{if(!x.trim()||!Number.isFinite(Number(x)))throw Error("Enter complete numbers.");return Number(x);};
    const plan={direction:Array.from(entries,(_,i)=>{
     const target=val("fc-target-"+i),tensor=data.model.items.find(x=>x.name===target&&x.editable);
     if(!tensor)throw Error("Select a writable tensor for weight "+(i+1)+".");
     const raw=val("fc-pos-"+i),index=raw?raw.replace(/^\[|\]$/g,"").split(",").map(numeric):[];
     if(index.length!==tensor.shape.length||index.some((k,c)=>!Number.isInteger(k)||k<0||k>=tensor.shape[c]))throw Error("Choose indices within "+shape(tensor)+" for weight "+(i+1)+".");
     const delta=numeric(val("fc-delta-"+i));
     if(delta===0)throw Error("Choose a nonzero delta.");
     return {target,index,delta};
    }),scales:val("fc-scales").split(",").map(numeric)};
    setInput("forecast-plan",plan);
    help.innerHTML=`<small>${singular(plan.scales.length,"strength")} · ${singular(plan.direction.length,"weight")}</small>`;
    help.dataset.invalid="";
    return true;
 }catch(e){
    help.innerHTML=`<small class="neg">${E(e.message)}</small>`;
    help.dataset.invalid="true";
    return false;
 }
}
function forecastEdit(v){
 const current=$("fc-help");
 if(current?.dataset.invalid)throw Error(current.innerText);
 const plan=obj("forecast-plan");
 if(v===null){
   if(plan.direction.length>=128)throw Error("Choose up to 128 weights.");
   const last=plan.direction.at(-1),info=data.model.items.find(x=>x.name===last.target);
   if(!info)throw Error("Select an editable tensor.");
   let next=last.index.slice();
   for(let j=next.length-1;j>=0;--j){next[j]++;if(next[j]<info.shape[j])break;next[j]=0;}
   plan.direction.push({...last,index:next});
 }else plan.direction.splice(v,1);
 setInput("forecast-plan",plan);
 $("fc-editor").innerHTML=forecastForm(plan);
 invalidateForecast();
}

function forecastPane(){
 const saved=forecastResult?.key===keyFor("fc")?forecastResult:null;
 const plan=readForecastDraft(saved?.plan);
 return `<div class="grid fc-split">
  <div class="stack">
  ${panel("Proposed direction",pad(`<p>Compare strengths on <b>${E(revLabel(revision))}</b>. Every coordinate moves by its delta times the same strength. Other weights stay fixed.</p>
    <div class="stack" id="fc-editor">${forecastForm(plan)}</div>
    <details id="forecast-advanced" ${plan?"":"open"}><summary>Edit JSON plan</summary>${area("forecast-plan","Coordinates and strengths",saved?.plan||sampleForecast(),10,false)}</details>
    <div class="actions">${btn("forecastRun","Preview storage","play") }${btn("forecastAt","Reset to selection","","flat small")}</div>
    <details><summary>Choose a specific weight</summary><p>Open Weights and select Coordinates. Each position has a Forecast link. Add entries to the direction list to try a group together.</p></details>`))}
  </div>
  <section id="forecast-detail" class="stack">${saved?forecastBody(saved):panel("Stored outcomes",pad(`<p>Preview the values before testing answers. Shared quantization blocks may drop a requested change or make several strengths equivalent.</p>
   <p>Check the forecast, then stage a strength. Staging writes a checkpoint only after every changed value agrees.</p>`))}</section>
 </div>`;
}
function forecastGraph(list,channel,start){
 const points=list.filter(x=>x.valid&&x.stored).sort((a,b)=>a.strength-b.strength||a.index-b.index);
 if(!points.length)return "";
 const left=42,right=474,top=21,bottom=164,vals=[start,...points.flatMap(x=>[x.stored[channel],x.requested[channel]])];
 const low=Math.min(...vals),high=Math.max(...vals);
 function scale(n,lo,hi){
    if(lo===hi)return .5;
    if(Number.isFinite(hi-lo))return (n-lo)/(hi-lo);
    return ((n/2)-(lo/2))/((hi/2)-(lo/2));
 }
 const X=r=>left+scale(r.strength,points[0].strength,points.at(-1).strength)*(right-left);
 const Y=y=>bottom-scale(y,low,high)*(bottom-top);
 const line=k=>points.map(p=>X(p)+","+Y(p[k][channel])).join(" ");
 return `<div class="fc-graph"><svg viewBox="0 0 510 201" role="img" aria-label="Requested and stored values at each sampled strength. Exact values follow in the table.">
   ${[0,.25,.5,.75,1].map(f=>`<path d="M${left} ${top+f*(bottom-top)}H${right}" stroke="#dee8e5" />`).join("")}
   <path d="M${left} ${Y(start)}H${right}" stroke="#a8bdb6" stroke-dasharray="4 6"/>
   <polyline points="${line("requested")}" fill="none" stroke="#466fc3" stroke-width="2.4" stroke-dasharray="6 5" />
   <polyline points="${line("stored")}" fill="none" stroke="#00775e" stroke-width="2.4"/>
   ${points.map(x=>`<circle cx="${X(x)}" cy="${Y(x.stored[channel])}" r="4.2" fill="#00775e" stroke="#fff" stroke-width="1.2"><title>Strength ${decimal(x.strength)} · stored ${E(x.stored[channel])}</title></circle>`).join("")}
   <g fill="#456260" font-family="monospace" font-size="12" text-anchor="middle">
     <text x="48" y="190">${decimal(points[0].strength)}</text>
     <text x="260" y="190">Strength</text>
     <text x="466" y="190">${decimal(points.at(-1).strength)}</text>
   </g></svg></div>
 <div class="spaced"><div class="row"><span class="fc-wanted">Requested</span><span class="fc-stored">Stored</span></div><small>From ${decimal(low)} to ${decimal(high)}</small></div>`;
}
function forecastBody(result){
 const x=result.report,channel=result.channel,source=x.columns[channel];
 const options=x.columns.map((c,i)=>[String(i),c.target+" ["+c.index.join(", ")+"] · "+c.storage]);
 const grid=x.rows.map(p=>{
   const pick=btn("forecastPick","Stage","","alt small",p.index);
   if(!p.valid)return [decimal(p.strength),em,em,tag("Rejected","bad"),`<small>${E(p.reason)}</small>`];
   const value=p.stored[channel],goal=p.requested[channel];
   const desc=value===goal?"Exact":value===source.before?"Erased":"Rounded";
   const repeated=p.representative>=0&&p.representative!==p.index;
   const number=n=>`<code title="${E(n)}">${decimal(n)}</code>`;
   return [`<b>${decimal(p.strength)}</b>`,number(goal),number(value),
    `${tag(desc,desc==="Exact"?"pass":desc==="Rounded"?"blue":"")}${repeated?`<br><small>Same as ${decimal(x.rows[p.representative].strength)}</small>`:""}`,
    p.changed?pick:tag("Unchanged")];
 });
 return `${panel("Storage forecast",pad(`<div class="spaced"><div><h2>${num(x.distinct)} distinct changes</h2><small>${num(x.unchanged)} unchanged · ${num(x.duplicates)} duplicates · ${num(x.rejected)} rejected</small></div>${tag("Preview","blue")}</div>
   ${field("forecast-axis",options,String(channel),"Inspect one coordinate")}
   <div class="spaced"><small>Before <code>${decimal(source.before)}</code></small><small>${num(source.levels)} stored values</small></div>
   ${forecastGraph(x.rows,channel,source.before)}
   <small>Points show tested strengths. Staging applies all ${singular(x.columns.length,"coordinate")} together. ${x.shared_blocks?`${singular(x.shared_blocks,"block")} checked jointly.`:""}</small>`)+
   `<div class="fc-list">${grid.map(row=>`<div class="fc-outcome">${row.map((x,i)=>`<div><small>${["Strength","Requested","Stored","Value","Group"][i]}</small><div>${x}</div></div>`).join("")}</div>`).join("")}</div>`+pad(`<details><summary>Exact values and decisions</summary><pre>${E(js(x))}</pre></details>`))}`;
}
function currentForecast(){
 const data=forecastResult;
 if(!data||data.key!==keyFor("fc")||js(obj("forecast-plan"))!==js(data.plan))throw Error("The plan changed. Preview storage again.");
 return data;
}
function focusForecast(v){
 if(draft("forecast-plan",null)&&!confirm("Replace the current forecast plan in this tab?"))return;
 drafts.set(keyFor("forecast-plan"),js(sampleForecast(v)));
 forecastResult=null;page="surgery";method="forecast";render(true);
}

function strengthPane(){
 const layers=pathLayers(), edit=scalar();
 const plan={layers,scales:[0.1,0.25,0.5,0.75,0.9,1,1.2,1.4,1.75,2]};
 const picks=revMenu().filter(([id])=>id!==revision);
 const sample=data.history.find(x=>x.label==="correction");
 const reference=(data.config.kind==="example"&&sample&&sample.id!==revision)?sample.id:picks[0]?.[0];
 const manual={target:edit.target,index:edit.slice,delta:0.01};
 if(!reference)plan.direction=[manual];
 return `<div class="grid split"><div class="stack">
 ${panel("Choose a direction",pad(`<p>From <b>${E(revLabel(revision))}</b>, scale a change to one or more weights of a dense classifier. Each candidate goes through storage rounding.</p>
 ${data.config.kind==="example"&&revision!=="base"?callout(`Try the sample from the original weights. ${link("sweepStart","Select original model")}`):""}
 ${field("screen-toward",[["","Enter coordinates in the plan"],...picks],reference||"","Move toward")}
 <p class="helper">Choose another revision to take the difference on the listed layers. A strength of 1 reaches that checkpoint on this path.</p>
 ${area("screen-plan","Dense path and strengths",plan,12)}
 <details><summary>Enter coordinates yourself</summary><p>Choose “Enter coordinates” and add this field to your plan. Each index is a position in the stored tensor. Each delta is multiplied by the same strength.</p><pre>${E(js({direction:[manual]}))}</pre><p>Bias and transpose are optional layer fields. Supported activations are linear, relu, tanh, silu and gelu.</p></details>`))}
 </div><div class="stack">
 ${panel("Check on validation examples",pad(`<p>Keep every correct answer on this branch. Multiple accepted labels count. Choose new data for the final test.</p>
 ${area("screen-panel","Validation questions",data.selection||basicPanel("validation"),10)}
 <label class="check"><input type="checkbox" id="screen-full"> Replay every candidate independently</label>
 <div class="row">${btn("sweep","Compare strengths","play")}${btn("sweep","Stage verified winner","fork","alt","stage")}</div>`),"","Staging repeats every batch size and order for the winner before and after storage.")}
 ${panel("What this measures",pad(`<p>Shared calculations predict which strengths are promising. Close decisions run again. Full checks use a dense NumPy path on the chosen layers.</p><p>Use Evidence for independent tests with the intended runtime. The screen cannot approve a bake.</p>`))}
 </div></div>`;
}
function sweepReport(v){
 const best=v.rows[v.selected]||null;
 const order=v.rows.slice().sort((a,b)=>a.strength-b.strength||a.index-b.index);
 const view=order.length>80?[...(best?[best]:[]),...order.filter(x=>x!==best).slice(0,79)]:order;
 const rows=view.map(x=>[`<b>${decimal(x.strength)}</b>`,num(x.gains.length),
   x.losses.length?tag(num(x.losses.length),"bad"):"0",num(x.correct),num(x.changed),num(x.rewrites.length),
   x.rejection?`<span title="${E(x.rejection)}">${tag("Out of range","bad")}</span>`:x===best?tag(v.revision?"Staged":"Best","pass"):x.full_schedule?tag("Replayed"):x.passes?tag("Candidate","blue"):"—"]);
 const details=best?`<p>New correct answers &nbsp; <code>${E(best.gains.slice(0,12).join(", "))}</code>${best.gains.length>12?" …":""}</p>`:"";
 show(v.revision?"Winner staged":"Strength comparison",`<p>${num(v.panel_size)} validation examples · ${num(v.parent_correct)} correct at start · ${num(v.protected)} protected · ${num(v.coordinates)} coordinates</p>
 ${best?callout(`Strength <b>${decimal(best.strength)}</b> gained <b>${num(best.gains.length)}</b> with no protected losses. ${v.revision?"Run independent tests before approval.":"Full schedule checked. No weights saved."}`):callout("No candidate passed with a gain and no protected losses. No checkpoint was written.","warn")}
 ${v.storage?`<p>${num(v.storage.distinct)} distinct stored changes · ${num(v.storage.unchanged)} unchanged · ${num(v.storage.rejected)} rejected · ${num(v.storage.shared_blocks)} shared blocks</p>`:""}
 ${table(["Strength","Gains","Losses","Correct","Changed","Rewrites","Selection"],rows)}
 ${view.length!==order.length?`<p>Showing ${num(view.length)} of ${num(order.length)} strengths.</p>`:""}${details}
 <p>${num(v.profile.repeated_in_full)} of ${num(v.profile.candidates*v.panel_size)} candidate answers replayed individually. ${best?`The selected strength also ran ${num(v.repeats)} times per batch size (${E(v.batches.join(", "))}).`:""}</p>
 <small>Rewrites keep an accepted answer. A dash indicates a failed or unchanged trial. Review individual IDs and estimates below.</small>
 <details><summary>All trials and checks</summary><pre>${E(js(v))}</pre></details>`,btn("cancel","Done","check"),true);
}
function pathPane(){
 const layers=pathLayers();
 const map=Object.fromEntries(layers.map((r,i)=>["L"+i,{weight:r.weight,...(r.transpose?{transpose:true}:{})}]));
 const order=Object.keys(map);
 return `<div class="grid split">${panel("Trace a matrix product",pad(`<p>Follow how a linear signal survives each step. Choose the earlier weights and compare with <b>${E(revLabel(revision))}</b>.</p>
 ${field("path-before",revMenu(),"base","Compare with")}
 ${area("product-plan","Named maps and traversal order",{maps:map,routes:[order]},15)}
 ${btn("measurePath","Measure path","play")}`))}
 <div class="stack">${panel("Interpret a loss",pad(`<p>A pair of layers can appear well connected while the complete sequence passes no signal. Compare the full prefix gain with the alignment of each pair.</p>
 <p>The gain is the Frobenius norm of the product through that depth. Pair energy compares the last two steps with the strongest possible local response. A zero means the measured product vanished.</p>
 <p>This calculation omits nonlinearities, residual connections, biases and actual inputs. Compare the real network in Live preview and Evidence.</p>`))}
 ${panel("Use thin factors",pad(`<p>To avoid forming a large matrix, give a factored change as <code>B × A</code>. A map may also include a gain and a transpose flag.</p><pre>${E(js({update:{B:"up.weight",A:"down.weight",gain:0.5}}))}</pre>`))}
 </div></div>`;
}
function pathReport(v){
 const gain=x=>x.zero_on_path?tag("Zero","bad"):x.prefix_frobenius==null||Math.abs(x.log2_frobenius)>18?`2<sup>${decimal(x.log2_frobenius)}</sup>`:decimal(x.prefix_frobenius);
 const blocks=v.after.routes.map((p,i)=>{
   const prior=v.before.routes[i];
   const rows=p.steps.map((x,j)=>[num(j+1),E(x.operator),gain(prior.steps[j]),gain(x),x.pair?decimal(x.pair.energy_fraction*100)+"%":"—",decimal(x.fraction_of_bound*100)+"%"]);
   return `<h3>Path ${num(i+1)} · ${num(p.input_width)} inputs to ${num(p.output_width)} outputs</h3>${table(["Step","Map","Earlier gain","Current gain","Pair energy","Path / bound"],rows)}`;
 });
 show("Transmission by depth",`<p>${E(revLabel(v.before.revision))} → ${E(revLabel(v.after.revision))}</p>${blocks.join("")}<p>Each gain includes all preceding steps. Percentages describe local energy and the fraction of a norm bound. Test an actual input to measure behavior.</p><details><summary>Raw results</summary><pre>${E(js(v))}</pre></details>`,btn("cancel","Done","check"),true);
}
function batchPane(){
 const vals=draft("batch-values","-0.02, -0.01, 0.01, 0.02");
 const source=scalar();
 const recipe={recipes:[-0.01,0.01].map(value=>({label:"Offset "+value,edits:[{...source,value}],limits:{collateral:0,erased:0}}))};
 return `<div class="grid split">${panel("Independent checkpoints",pad(`<p>Each entry starts at <strong>${E(revLabel(revision))}</strong>. Change the recipes yourself or generate a list from one coordinate.</p>
 ${area("batch-plan","Recipes to stage · JSON",recipe,18)}
 <div class="spaced"><small>A failed storage guard blocks this batch.</small>${btn("batchStage","Stage batch","fork")}</div>`))}
 <section class="stack">${panel("Vary one coordinate",pad(`<p>Use the tensor selected in Weights, or enter another editable name.</p>
 ${input("batch-target","Tensor name",draft("batch-target",source.target),"",'data-save=1 list="batch-names"')}<datalist id="batch-names">${data.model.items.filter(s=>s.editable).slice(0,3500).map(s=>`<option value="${E(s.name)}">${E(shape(s))}</option>`).join("")}</datalist>
 ${input("batch-index","Zero-based index",draft("batch-index",JSON.stringify(source.slice)),"",'data-save=1')}
 ${field("batch-kind",[["add","Add"],["set","Set value"],["scale","Multiply"]],"add","Operation")}
 ${input("batch-values","One number per candidate",vals,"",'data-save=1')}
 ${btn("batchBuild","Fill the recipe list","plus","alt")}`))}
 ${panel("Use an existing recipe",pad(`<p>Load the current Direct weights recipe once per operation. This keeps the limits and data reservations. Review linked changes before separating them.</p>
 ${btn("batchSplit","Separate the operations","surgery","alt")}<p class="helper">Saved trials are ungraded. Compare them on validation data. Reserve separate questions for a final test.</p>`))}
 </section></div>`;
}
function fillBatch(split){
 let recipes;
 if(split){
   const raw=draft("plan-stage","");
   if(!raw)throw Error("Save a recipe in Direct weights first by adding a coordinate or editing the JSON.");
   const plan=JSON.parse(raw);
   if(!Array.isArray(plan.edits)||!plan.edits.length)throw Error("Add at least one weight operation first.");
   recipes=plan.edits.map((e,i)=>({...plan,label:(plan.label||"Trial")+" · "+(i+1),edits:[e]}));
 }else{
   const target=val("batch-target"),entry=data.model.items.find(x=>x.name===target&&x.editable);
   if(!entry)throw Error("Choose an editable tensor.");
   let slice;
   try{slice=JSON.parse(val("batch-index"));}catch{throw Error("Use an index list such as [1, 0].");}
   if(!Array.isArray(slice)||slice.length!==entry.shape.length||slice.some((v,i)=>!Number.isSafeInteger(v)||v<0||v>=entry.shape[i]))throw Error("Use one in-range index per axis.");
   const op=val("batch-kind"),nums=val("batch-values").trim().split(/[\s,]+/).map(s=>s?Number(s):NaN);
   if(!nums.length||nums.some(n=>!Number.isFinite(n))||new Set(nums).size!==nums.length)throw Error("Enter different finite values separated by commas.");
   recipes=nums.map(v=>({label:op+" "+v,edits:[{target,op,slice,[op==="scale"?"scale":"value"]:v}],limits:{collateral:0,erased:0}}));
 }
 setInput("batch-plan",{recipes});notice("Review the list. Stage batch saves a separate checkpoint for each recipe.");
}
function batchResults(value){
 const rows=value.revisions.map(r=>[E(r.label),num(r.changed),num(r.erased),num(r.collateral),decimal(r.rounding),link("batchGo",short(r.id),r.id)]);
 show("Independent checkpoints saved",`<p>${num(value.distinct)} distinct checkpoints from ${E(revLabel(value.parent))}. Open one to inspect or grade it.</p>${table(["Trial","Changed","Erased","Collateral","Max rounding","Open"],rows)}
 <p>These are measured weight changes. Test the answers separately on a validation panel before choosing a candidate.</p>`,btn("cancel","Done","check"),true);
}
function surgery(){
 const [title,description]=modes[method], archive=isArchive();
 const pick=archive?["capture","grow","pack","preview"]:["stage","batch","forecast","strength","pathgain","bias","lora","merge","signals","wire","graft","fit","projection","preference","preview"];
 if(data.layout)pick.unshift("shared");
 if(method==="forecast")return head("Live Surgery",description)+`<section class="stack">${liveHint()}${tabs("method",method,pick.map(k=>[k,modes[k][0]]))}${forecastPane()}</section>`;
 if(method==="batch")return head("Live Surgery",description)+`<section class="stack">${liveHint()}${tabs("method",method,pick.map(k=>[k,modes[k][0]]))}${batchPane()}</section>`;
 if(method==="strength"||method==="pathgain")return head("Live Surgery",description)+`<section class="stack">${liveHint()}${tabs("method",method,pick.map(k=>[k,modes[k][0]]))}${method==="strength"?strengthPane():pathPane()}</section>`;
 if(method==="shared")return head("Shared network","Connect streams at one or several depths inside the model.")+`<section class="stack">${liveHint()}${tabs("method",method,pick.map(k=>[k,modes[k][0]]))}${linksPane()}</section>`;
 if(method==="signals")return head("Live Surgery","Record the same events on two models and match internal channels.")+`<section class="stack">${liveHint()}${tabs("method",method,pick.map(k=>[k,modes[k][0]]))}${signalPane()}</section>`;
 if(method==="preview")return head("Live Surgery","Inspect ungraded outputs across revisions.")+`<section class="stack">${liveHint()}${tabs("method",method,pick.map(k=>[k,modes[k][0]]))}${previewPane()}</section>`;
 const files=data.config.kind==="example"?["difference.npz","example.wsp.json","features.npz"]:inv.inputs.map(x=>x.name);
 const hints=`<datalist id="local-models">${files.map(v=>`<option value="${E(v)}"></option>`).join("")}</datalist>`;
 const settings=method==="capture"?input("capture-label","Checkpoint name",draft("capture-label","Structural trial"),"",'data-save="1"')+input("candidate","Candidate model",draft("candidate",""),"folder or file",'data-save="1" list="local-models"'):
 (["pack","bias","merge"].includes(method)?"":method==="stage"?guided():input(method+"-source",method==="lora"?"Adapter folder":["fit","preference"].includes(method)?"Training NPZ":method==="projection"?"Paired features · NPZ or SafeTensors":"Donor model",draft(method+"-source",""),"Relative path inside inputs",'data-save="1" list="local-models"'))+
 area("plan-"+method,method==="stage"?"Recipe to stage · JSON":"Settings · JSON",template(method),method==="stage"?14:12);
 return head("Live Surgery","Stage reversible edits. The selection above becomes the parent of your next checkpoint.",goBtn("tensors",archive?"Archive":"Inspect weights","tensors"))+
 `<section class="stack">${liveHint()}${tabs("method",method,pick.map(k=>[k,modes[k][0]]))}<div class="grid split">${panel(title,pad(`<p class="muted">${E(description)}</p>${hints}${settings}<div class="spaced"><small>From ${E(revLabel(revision))}</small>${method==="lora"?btn("adapterPlan","Review mapping","tensors","alt"):""}${method==="wire"?btn("apply","Find connections","play"):btn("apply","Stage checkpoint","fork")}</div>`))}<div class="stack">${historyPanel()}${panel("How to stage safely",pad(`<p>Each checkpoint records the stored change after rounding. Review the resulting weights and run behavioral tests before baking.</p>${method==="stage"?`<p>Use the builder to update the recipe below it. Only the recipe is applied. For a full tensor, omit <code>slice</code>.</p><details><summary>More operations</summary><p>Use <code>add</code>, <code>set</code>, <code>scale</code>, <code>clamp</code>, <code>scatter</code>, <code>blend</code>, <code>low_rank</code>, <code>fold</code>, <code>channels</code>, <code>rotate</code>, <code>task</code> or <code>project_out</code> in the edits list. Supply a file reference to keep large arrays out of JSON.</p><pre>${E(js({file:"donor.npz",key:"layer"}))}</pre></details>`:""}<p class="muted">Plans use paths relative to the input root. Templates contain placeholders. Check all tensor names.</p>${file?"":path(data.assets)}${data.recipe&&method==="stage"?link("exampleRecipe","Load the classifier correction"):""}${goBtn("guide","Read the guide","guide","alt small")}`))}</div></div></section>`;
}
function runtimeInit(){
 if(drive&&data.runtime?.type==="onnx"){const {output,task,layers}=data.runtime;return {type:"onnx-web",output,task,layers}}
 if(data.runtime)return data.runtime;
 if(drive&&data.model.format==="onnx")return {type:"onnx-web"};
 if(drive)return {type:"dense",layers:pathLayers(),trace:true};
 if(data.model.format==="openvino-ir")return {type:"openvino"};
 if(data.model.format==="tflite")return {type:"tflite"};
 if(data.model.format.toLowerCase().includes("onnx"))return {type:"onnx"};
 return {type:"dense",layers:pathLayers(),trace:true};
}
function basicPanel(split="test"){
 return {split,batches:[1,2],repeats:2,cases:[{id:"case-1",input:[1,0],accept:[0]},{id:"case-2",input:[0,1],accept:[1]}]};
}
function runtimeBox(){
 if(drive)return area("runtime","Runtime configuration",runtimeInit(),6)+`<div class="chips"><button ${action("runtime","dense")}>dense</button><button ${action("runtime","onnx-web")}>onnx-web</button></div><small>The browser runs explicit dense layers and supported ONNX graphs. Use a browser with WebAssembly stack switching for ONNX inference. Replay ONNX Web reports in this edition.</small>`;
 const sessions=inv?.engines||[];
 const external=sessions.length?`<div class="chips">${sessions.map((s,i)=>`<button ${action("useEngine",String(i))}>${E(s.name)} · session</button>`).join("")}</div><small>A session engine runs the program selected at launch. It receives model paths and inputs. Repeat the same launch for graded replay.</small>`:"";
 return area("runtime","Runtime configuration",runtimeInit(),6)+`<div class="chips">${["dense","onnx","openvino","tflite","transformers"].map(n=>`<button ${action("runtime",n)}>${E(n)}</button>`).join("")}</div>${external||'<small>Built-ins run locally. To use your own inference program, launch Studio with <code>--engine NAME --process PROGRAM</code>.</small>'}`;
}
function challengeButton(id){
 return file?"":`<div class="row">${btn("challenge","Load language challenge","plus","ghost small",id)}<small>Code, math, memory and planning</small></div>`;
}
function setupTests(){
 const name=fresh("Test "+short(revision),data.results.map(r=>r.name));
 return `<div class="grid split">${panel("Score this checkpoint",pad(`${input("report-label","Report name",draft("report-label",name),"",'data-save="1"')}${runtimeBox()}${area("test-panel","Questions and accepted answers",data.panel||basicPanel(),14)}${challengeButton("test-panel")}<div class="spaced"><small>${E(revLabel(revision))}</small>${btn("grade","Run tests","play","",null,revision==="base")}</div>`))}<div class="stack">${revision==="base"?callout("Select an edited checkpoint from the top menu before testing.","warn"):""}${panel("How grading works",pad(`<p>Tests run on the original, every parent and the selected edit. Repeated passes include changes to batch order.</p><p>List valid alternatives in <code>accept</code>. A correct rewrite counts as correct. A changed answer with no reliable grade needs review.</p><p>Choose a grade for each question. Available modes include exact matching, text, case folding, numeric tolerance, item lists, restricted function tests and error metrics for speech, OCR, vectors and boxes.</p><p>The training, validation and test splits have different roles. Reserve fresh test cases for a finished change. Only an eligible test report can support a graded bake.</p><p class="muted">Replace template inputs with cases from your model. Use the command line for panels above the browser limits.</p>${goBtn("guide","Read test notes","guide","alt small")}`))}${historyPanel()}</div></div>`;
}
const kindCase=x=>x.review?"review":x.loss?"loss":x.gain?"gain":x.after?"ok":"miss";
const caseStatus=x=>x.review?tag("Review","warn"):x.loss?tag("Loss","bad"):x.gain?tag("Gain","pass"):x.rewrite&&x.after?tag("Rewrite","blue"):x.after?tag("Kept","pass"):tag("Miss");
function caseTable(){
 const q=caseSearch.toLowerCase(),list=report.cases.filter(x=>(!gradeFilter||kindCase(x)===gradeFilter||(gradeFilter==="rewrite"&&x.rewrite)||(gradeFilter==="fork"&&x.first_loss))&&[x.id,x.group,x.input,x.original,x.final].some(v=>String(v).toLowerCase().includes(q)));
 if(!list.length)return empty("No matching cases","Clear the filter to see other results.");
 return table(["Question","Group","Base","Selected","Outcome","First change",""],list.slice(0,400).map(x=>[
 `<code>${E(x.id)}</code>`,E(x.group),`<span class="clip-answer">${E(x.original)}</span>`,`<span class="clip-answer">${E(x.final)}</span>`,caseStatus(x),x.first==null?em:E((x.tokens?"Token ":"Unit ")+(Number.isInteger(x.first)?x.first:JSON.stringify(x.first))),link("case","Trace",x.id)]))+
 (list.length>400?`<p class="note">Showing 400 of ${num(list.length)} matching cases. Filter to find more.</p>`:"");
}
function caseDetails(id){
 const x=report.cases.find(y=>y.id===id);
 const order=x.first_loss;
 show("Trace · "+id,`<div class="spaced">${caseStatus(x)}${tag(x.group)}</div><div><h3>Input</h3><pre>${E(x.input)}</pre></div><div class="grid two"><div><h3>Original · ${x.before?"pass":"incomplete"}</h3><pre>${E(x.original)}</pre></div><div><h3>Selected · ${x.after?"pass":"incomplete"}</h3><pre>${E(x.final)}</pre></div></div>
 ${x.first==null?"":callout("First differing "+(x.tokens?"token":"unit")+" at index "+E(JSON.stringify(x.first))+".")}
 ${order?callout("First observed loss between <strong>"+E(order.last_good?revLabel(order.last_good):"No earlier pass")+"</strong> and <strong>"+E(revLabel(order.first_observed_bad))+"</strong>. An earlier change in the chain can still contribute.","warn"):""}
 ${x.quality?`<h3>Error by checkpoint · ${E(x.quality.metric)}</h3>${table(["Checkpoint","Worst error"],x.quality.history.map(v=>[E(revLabel(v.revision)),decimal(v.worst)]))}
 ${x.quality.blocked?callout("The error rose beyond the allowed drift, even if the answer met the absolute threshold.","warn"):""}`:""}
 ${x.subcases.length?callout("Failing subcases · "+E(JSON.stringify(x.subcases)),"warn"):""}${x.changes?.length?`<h3>Recorded activations that changed</h3>${table(["Layer","Changed","Max |Δ|","Peak index"],x.changes.map(a=>[E(a.layer),num(a.count),decimal(a.max_abs),E(JSON.stringify(a.peak_index))]))}`:""}<p class="helper">Answers show the first pass, truncated to 512 characters. Grades use every pass. Explore the saved evidence for full traces.</p>`,(file?"":btn("passes","All passes","fork","",x.id))+btn("cancel","Close","","alt"),true);
}
function reportDetails(){
 if(!report)return empty("Select a report","Open a saved test or run a new one.",btn("gradePage","New test","play"));
 const s=report.summary,c=report.cases;
 return `<div class="stack">${data.results.find(r=>r.name===reportName)?.conflicts?.length?callout("This panel has a grade of its own. A different test blocked these same weights. Check "+E(data.results.find(r=>r.name===reportName).conflicts.join(", "))+" before baking.","warn"):""}${stat([["Correct",num(s.candidate)+" / "+num(s.questions),"Base · "+num(s.baseline)],["Gains","+"+num(s.gains.length),"New correct answers","pos"],["Losses",num(s.losses.length),"Includes protected cases",s.losses.length?"neg":""],["Need review",num(s.review.length),singular(s.rewrites.length,"accepted rewrite"),s.review.length?"gold":""]])}
 <div class="grid split">${panel("Question map",pad(`<div class="cells">${c.slice(0,1536).map(x=>`<i class="${kindCase(x)}" data-action="case" data-value="${E(x.id)}" title="${E(x.id)} · ${E(kindCase(x))}"></i>`).join("")}</div><div class="legend"><span><i class="key win"></i>Kept</span><span><i class="key gain"></i>Gained</span><span><i class="key loss"></i>Lost</span><span><i class="key" style="background:#edbb6c"></i>Review</span><span><i class="key" style="background:#dde7ea"></i>Missed</span></div>`),tag(short(revision),"blue"),c.length>1536?"First 1,536 cases. Search the table for all results.":"Each square is one case. Select it for the first difference and layer trace.")}${panel("Repeated checks",pad(rows(s)+`<p class="helper">${num(s.repetitions)} repeats · batches ${E(s.batches.join(", "))} · ${num(s.passes_per_revision)} passes per checkpoint</p>`),status(s),s.eligible&&s.passed?link("go","Continue to Finalize →","finalize"):"Review the cases below before proceeding.")}</div>
 ${panel("Case history",`<div class="pad grid two">${input("search-case","Search questions or answers",caseSearch,"Search by ID, group or text")}${field("filter-case",[["","All cases"],["gain","Gains"],["loss","Losses"],["rewrite","Accepted rewrites"],["fork","Any loss in history"],["review","Needs review"],["ok","Kept"],["miss","Misses"]],gradeFilter,"Outcome")}</div><div class="tall" id="case-table">${caseTable()}</div>`,btn("reportInfo","Report details","","ghost small"))}</div>`;
}
function reviewWording(rules,review){
 const buttons=btn("cancel","Close","","ghost")+(review&&review.added_forms?btn("reviewDraft","Create validation draft","reload","alt",review.policy_id):"")+btn("reviewRun",review?"Check again":"Review answers","evidence");
 const title="Review grading";
 const inputRules=`<div class="field"><label for="wording">Accepted wording to try</label><textarea spellcheck="false" wrap="off" id="wording" rows="5">${E(rules)}</textarea>
  <small>Each form wraps an existing answer. Use a single <code>{answer}</code> marker. These English examples are suggestions. Adapt them to your task.</small></div>`;
 const help=`<details><summary>Limit the review to groups or individual questions</summary>
 <p>Use exact group names and case IDs. Only text, folded text and exact string cases can take more answers. Set an empty object <code>{}</code> to check only completeness and related cases.</p>
 <pre>${E(js({forms:["Reply {answer}"],groups:["support"],alternatives:{ticket7:["the accounts team"]}}))}</pre>
 <p>The review checks complete answers at each checkpoint, batch size and repeat. A wording match is a reason to inspect a case. Check meaning yourself. Rephrasing can change the answer.</p></details>`;
 let body=`<p>Try alternative grading rules on <strong>${E(reportName)}</strong> without changing the saved grades. These results cannot authorize an export.</p>`;
 if(review){
  const r=review, a=r.recorded, b=r.alternative, p=r.families.recorded, q=r.families.alternative;
  const label=x=>x.loss?"Loss":x.review?"Review":x.gain?"Gain":x.after?"Retained":"Miss";
  const sample=x=>x?`<span class="clip-answer">${E(x.answer)}${x.truncated?"…":""}</span><div class="helper">${x.depth?"Step "+num(x.depth):"Original"} · Batch ${num(x.batch)} · Pass ${num(x.repeat)}</div>`:"";
  const ids=arr=>arr.length?arr.slice(0,48).map(E).join(", ")+(arr.length>48?" …":""):em;
  const later=x=>x?`<span class="clip-answer">${E(x.answer??em)}${x.truncated?"…":""}</span>
      <div class="helper">${x.stop==="stop"?"":"Incomplete · "}Batch ${num(x.batch)} · Pass ${num(x.repeat)}</div>`:em;
  const rows=r.details.map(x=>[link("case",x.id,x.id),E(label(x.recorded)),E(label(x.alternative)),
       sample(x.earlier)||sample(x.selected)||em,later(x.outcome)]);
  const summary=[
    ["Original correct",a.baseline,b.baseline],["Selected correct",a.candidate,b.candidate],
    ["Gains",a.gains.length,b.gains.length],["Losses",a.losses.length,b.losses.length],
    ["For review",a.review.length,b.review.length],
    ["All variants correct on original",p.baseline_all,q.baseline_all],
    ["All variants correct on selected",p.candidate_all,q.candidate_all],
    ["Families with any loss",p.lost,q.lost]
  ];
  body+=stat([["New losses",num(r.new_losses.length),"under these rules"],["Gains removed",num(r.removed_gains.length)],["Incomplete",num(r.incomplete_cases.length),"distinct cases"],["Matched",num(r.matched_cases),"distinct cases"]]);
  if(r.new_losses.length)body+=callout(`<strong>Check earlier answers.</strong> These cases lose a previously accepted answer under the additional wording rules. <br>${ids(r.new_losses)}`,"warn");
  if(r.incomplete_cases.length)body+=`<p>Incomplete answers stay unresolved. Inspect the stopping conditions for ${ids(r.incomplete_cases)}.</p>`;
  if(!r.added_forms)body+=callout("No extra wording applied. Check the selected groups and answer types.");
  if(rows.length)body+=`<h3>Changed grades</h3><div class="review-list">`+table(["Question","Recorded","With additions","Example match","Selected answer"],rows)+`</div><small>Showing ${num(rows.length)} of ${num(r.changed_cases.length)} affected questions. Open a case to examine the saved answers.</small>`;
  else body+=`<p>No question changed grade under these rules.</p>`;
  body+=`<details><summary>Totals across ${num(p.count)} source families</summary>
   <p>${num(p.variants)} families contain related cases. Workshop links shared family identifiers and pinned assets. Unmarked inputs count separately.</p>
   ${table(["Measure","Recorded","With additions"],summary.map(([name,x,y])=>[E(name),num(x),num(y)]))}
   <p>Other possible gains · ${ids(r.new_gains)}<br>Other losses removed · ${ids(r.removed_losses)}</p></details>`;
 }
 show(title,body+inputRules+help,buttons,true);
}
function runCompare(){
 if(!report||file||isArchive())return "";
 const others=data.results.filter(r=>r.revision===report.revision&&r.name!==reportName).map(r=>[r.name,r.name]);
 return `<div class="spaced row">
  <div class="row">${btn("repeatSetup","Repeat this test","reload","alt small")}${btn("reviewOpen","Review grading","evidence","alt small")}</div>
  ${others.length?`<div class="row">${select("trial-name",others,others[0][0],"Compare with",true)}${btn("parity","Compare runs","evidence","alt small")}</div>`:"<small>Run the same questions again to compare two reports.</small>"}
 </div>`;
}
function comparisonView(r,trial){
 const s=r.counts,ids=v=>v.length?v.slice(0,12).map(E).join(", ")+(v.length>12?" …":""):"—";
 const status=r.same_answers_and_stops?"Identical answers and stops":r.same_grades&&r.same_outcome_sets?"Answers differed with the same grades":"Outcomes changed";
 const explain=s.incomplete?callout("At least one answer was incomplete. Review those cases before drawing a conclusion.","warn"):"";
 const change=[["Gains","gains"],["Losses","losses"],["Review","review"]].map(([title,k])=>[title,num(r.changes[k].shared),ids(r.changes[k].removed),ids(r.changes[k].added)]);
 const events=[
  ["Accepted rewrites","accepted_rewrites"],["Previously correct answers lost","new_failures"],
  ["Previously incorrect or incomplete answers recovered","recoveries"],["Incomplete in either run","incomplete"],
  ["Lost individual checks","lost_checks"],["Different prompt IDs","prompt_changes"],
  ["Different generated IDs","token_changes"],["Different layer values","different_traces"],["Missing or mismatched layer recordings","missing_trace"]
 ].filter(([_,k])=>s[k]).map(([title,k])=>[title,num(s[k]),ids(r.affected[k]||[])]);
 const samples=r.examples.map(x=>[E(x.id),E(revLabel(x.revision)),num(x.batch)+" / "+num(x.repeat+1),
 x.was_correct===true&&x.is_correct!==true?"Lost":x.was_correct!==true&&x.is_correct===true?"Recovered":x.lost_checks?"Lost a check":x.answer_changed&&x.is_correct?"Accepted rewrite":x.answer_changed?"Changed":x.stop_changed?"Stop changed":"Recorded signal",
 x.first_token===undefined?"—":num(x.first_token+1),E(x.first_trace?.layer|| (x.first_trace?.unmatched?"No matching trace":"—"))]);
 const largest=r.largest_aligned_score_delta;
 show("Compare runs",`<p><strong>${E(reportName)} → ${E(trial)}</strong> · ${r.same_runtime?"Same runtime identity":"Different runtime identities"}</p>
 <h3>${status}</h3>
 <p>${singular(r.questions,"case")} · ${singular(r.checkpoints,"checkpoint")} · ${singular(r.passes,"pass","es")} per checkpoint. Each observation counts one case in one pass at one checkpoint.</p>
 ${stat([["Observations",num(s.observations)],["Changed answers",num(s.answer_changes)],["Changed grades",num(s.grade_changes)],["Lost checks",num(s.lost_checks)]])}
 ${explain}<h3>Distinct cases at the selected checkpoint</h3>${table(["Outcome","Both","Reference only","Trial only"],change)}
 ${events.length?`<h3>Across the full history</h3>${table(["Event","Count","Affected case IDs"],events)}`:""}
 ${samples.length?`<h3>Where to look first</h3>${table(["Case","Checkpoint","Batch / pass","Difference","First token","First layer"],samples)}`:""}
 <p class="helper">${num(s.compared_scores)} aligned score pairs. ${num(s.unaligned_scores)} unaligned.${largest?" Largest absolute difference "+E(Number(largest.max_abs).toPrecision(5))+" on "+E(largest.id)+".":""} Compare token IDs only if the vocabulary is the same. A match here cannot certify an export.</p>
 <details><summary>IDs and counts for each batch and repeat</summary><pre>${E(js(r))}</pre></details>`,btn("cancel","Done","check"),true);
}
function evidence(){
 const experiments=data.results.map(r=>[r.name,r.name+" · "+short(r.revision)]);
 return head("Evidence","Distinguish correct rewrites from regressions. Inspect each answer and the path to it.",tabs("evidenceMode",mode,[["reports","Saved reports"],["grade","New test"]]))+
 `<section class="stack">${mode==="grade"?liveHint()+setupTests():experiments.length?`<div class="spaced">${select("selected-report",reportName?experiments:[["","Choose a report"],...experiments],reportName,"",true)}<small>Opening a report selects its checkpoint.</small></div>${runCompare()}${reportDetails()}`:panel("Saved reports",empty("No reports yet","Score at least one staged checkpoint.",btn("gradePage","New test","play")))}</section>`;
}


function causeControls(s){
 if(!s.cases?.length||!s.ranking.length||campaignMode==="harvest")return "";
 const zero="0".repeat(s.labels.length), masks=s.ranking.map(r=>r.mask);
 const trial=s.ranking.find(r=>r.losses.length)||s.ranking[0];
 const cases=s.cases.map(c=>[c.id,c.id+" · "+c.group]);
 const selected=trial.losses[0]||trial.gains[0]||cases[0][0];
 return pad(`<h3>Explain one result</h3>
   ${field("cause-case",cases,selected,"Validation question")}
   <div class="grid two">${field("cause-base",[zero,...masks],zero,"Compare from")}${field("cause-focus",[...masks,zero],trial.mask,"To mask")}</div>
   <details><summary>Score or individual check</summary>
      ${field("cause-level",[["correct","Correct answer"],["metric","Negative worst error"],["part","Item or code check"]],"correct","Use this score")}
      ${input("cause-index","Check index from zero","0")}
   </details>
   <div class="row">${btn("diagnose","Explain result","evidence","alt")}<small>Uses saved trials</small></div>`);
}
function explainResult(v){
 const rows=v.trace.observations,one=rows[0];
 const allocation=v.complete?"Allocation":"Observed mean";
 const explain=v.complete?"All combinations were measured. The allocation averages each group's contribution over every activation order. Contributions sum to the difference from all off to all on.":"Only matched on and off pairs count here. Missing combinations prevent a full allocation.";
 const text=v.part==null?v.score:"Check "+v.part;
 const sign=z=>z==null?em:(z>0?"+":"")+num(z);
 const intervals=!v.complete&&v.groups.some(g=>g.bounds);
 const meaningful=v.groups.filter(g=>g.helped||g.hurt||intervals);
 const direction=g=>g.reversal?tag("Reverses","warn"):g.hurt?tag("Negative","bad"):g.helped?tag("Positive","pass"):tag("Unseen");
 const interval=g=>g.bounds?`<span title="${E(g.bounds.low_units)} / ${E(g.bounds.units)} through ${E(g.bounds.high_units)} / ${E(g.bounds.units)}">${sign(g.bounds.low)} to ${sign(g.bounds.high)}</span>`:em;
 const movements=rows.map(x=>x.change.first==null?em:num(x.change.first));
 const point=z=>z?.piece==null?em:String(z.piece).slice(0,45);
 return show("Why the result changed",`<div class="spaced"><h3>${E(v.case)}</h3>${tag("Validation only","blue")}</div>
 <p class="muted"><code>${E(v.against)} → ${E(v.focus)}</code> &nbsp; ${E(text)} &nbsp; ${num(v.from_score)} → ${num(v.to_score)} · ${E(v.trace.switches.join(", "))}</p>
 ${callout(`${num(v.measured)} of ${E(v.total)} combinations available. ${E(explain)}`,v.complete?"":"warn")}
 <h3>Group effects</h3>
 ${meaningful.length?table(["Group","Helped","Hurt",allocation,intervals?"Possible credit":"Direction"],meaningful.slice(0,40).map(g=>[E(g.name),num(g.helped),num(g.hurt),sign(v.complete?g.allocation:g.mean),intervals?interval(g):direction(g)])):`<p>No group changed the selected score in the matched comparisons.</p>`}
 ${intervals?`<p class="helper">The range covers every possible pass or fail on the missing combinations. A range that crosses zero means the final contribution could have either sign. Hover for exact fractions.</p>`:""}
 ${v.next_credit?.length?`<div class="callout">Next informative trial &nbsp; <code>${E(v.next_credit[0].mask)}</code><br><small>A stable result would narrow the total range by ${num(v.next_credit[0].width_reduction)}. This measures information, without predicting quality.</small></div>`:""}
 ${v.interactions.length?`<h3>Pair interactions</h3>${table(["Groups","Contexts","Interaction","Largest at"],v.interactions.slice(0,12).map(r=>[E(r.first+" + "+r.second),num(r.observed),sign(v.complete?r.allocation:r.mean),E(r.context)]))}<p class="helper">The interaction is the change in one group's effect when the other is enabled.</p>`:""}
 <h3>Alternatives that retain prior wins</h3>
 ${v.options.length?table(["Mask","Changed groups","Added cases","Correct"],v.options.slice(0,10).map(r=>[`<code>${E(r.mask)}</code>`,E(r.switches.join(", ")),num(r.added.length),num(r.correct)])):`<p>No other measured combination cleared the validation requirements and retained these successes.</p>`}
 <h3>First observed changes</h3>
 <p class="helper">Output positions start at zero. An activation change locates a difference. It cannot establish the underlying mechanism.</p>
 ${table(["Batch","Repeat",one.unit==="tokens"?"Token index":"JSON byte index","Output","First layer"],rows.slice(0,12).map((x,i)=>[num(x.batch),num(x.repeat+1),movements[i],E(x.change.first==null?x.change.verdict:point(x.change.left)+" → "+point(x.change.right)),E(x.activations[0]?.layer||em)]))}
 <details><summary>All measurements and repeat traces</summary><pre>${E(js(v))}</pre></details>`,"",true);
}
function campaignResults(){
 const s=studyStats;
 if(!s)return "";
 return panel("Measured combinations",`<div class="pad stack"><div class="spaced"><h3>${E(studied)}</h3>${s.winner?tag("Validation winner","pass"):tag("No eligible winner","warn")}</div><p class="muted">${s.labels.map((k,i)=>E((i+1)+" · "+k)).join(" &nbsp; ")}. Each 1 in a mask enables that group.</p>${s.reason?`<small>${E(s.reason)}</small>`:""}</div>`+
 table(["Mask","Correct","Gains","Losses","Status"],s.ranking.slice(0,50).map(x=>[`<code>${E(x.mask)}</code>`,num(x.score),num(x.gains.length),num(x.losses.length),tag(x.eligible?"Eligible":"Blocked",x.eligible?"pass":"bad")]))+
 causeControls(s)+pad(`<details><summary>All trials, blocked masks and effects</summary><pre>${E(js(s))}</pre></details>`),tag(singular(s.measured,"trial"),"blue"));
}
function campaigns(){
 const teacher=campaignMode==="harvest",existing=data.children.campaigns;
 const name=draft("study-name",studied||existing[0]||"Experiment 1");
 const actionMenu=isArchive()?[["harvest","Teacher"]]:[["campaign","Search"],["progress","Review & freeze"],["confirm","Confirm"],["harvest","Teacher"]];
 const single=scalar(),plan={groups:[{name:"First group",edits:[single]},{name:"Second group",edits:[{...single,value:0.02}]}]};
 const controls={
 campaign:()=>`${input("trial-count","Additional trials",draft("trial-count","3"),"",'data-save="1" type="number" min="1" max="4096"')}${select("trial-strategy",[["search","Search for quality gains"],["credit","Narrow contribution ranges"]],draft("trial-strategy","search"),"After the reference and single-group trials").replace("<select ","<select data-save=\"1\" ")}${area("group-plan","Groups and protection settings",plan,10)}${area("validation","Validation panel",basicPanel("validation"),10)}${challengeButton("validation")}${btn("campaign","Run or resume","play")}`,
 progress:()=>`<p>Review every measured combination. A frozen campaign cannot accept new edits or a different final panel.</p><div class="row">${btn("progress","Review progress","reload","alt")}${btn("freezeConfirm","Freeze winner","check","",null,!studyStats?.winner||studied!==name)}</div>`,
 confirm:()=>`${area("holdout","New, disjoint test panel",basicPanel("test"),10)}${challengeButton("holdout")}${input("confirm-name","Report name",draft("confirm-name",fresh(("Test "+name).slice(0,58),data.results.map(r=>r.name))),"",'data-save="1"')}${btn("confirm","Score frozen winner","play")}`,
 harvest:()=>`${input("training-name","New lesson folder",fresh("Lessons",data.children.training))}<div><h3>Teacher checkpoints</h3>${revMenu().map(([id,title])=>`<label class="check"><input type="checkbox" name="teachers" value="${E(id)}" ${revision===id||id==="base"?"checked":""}>${E(title)}</label>`).join("")}</div>${area("training","Training panel",basicPanel("train"),9)}${challengeButton("training")}${btn("harvest","Collect lessons","play")}`
 };
 const demo=data.config.kind==="example"&&!file;
 return head("Campaigns","Try groups of changes, keep prior wins and check the result on unseen inputs.")+
 `<section class="stack">${liveHint()}${tabs("campaignMode",campaignMode,actionMenu)}
 <div class="grid split">${panel(teacher?"Collect training examples":"Campaign setup",pad(`${teacher?"":input("study-name","Campaign name",name,"",'data-save="1" list="study-list"')+`<datalist id="study-list">${existing.map(k=>`<option value="${E(k)}"></option>`).join("")}</datalist>`}
 ${demo?callout(`${link("studyDemo","Load sample inputs")} for this step. Use the original model to start a new search. The sample uses separate training, validation and final draws.`):""}${runtimeBox()}${controls[campaignMode]()}`))}<div class="stack">${campaignResults()}
 ${panel(teacher?"Teacher notes":"From trial to test",pad(teacher?`<p>Use training cases only. The teacher keeps confirmed correct answers and contrastive pairs, separates unstable items and records input hashes for future exclusion.</p><p>Inspect the saved lessons before training. These examples do not modify the model automatically.</p>`:`<ol class="steps"><li>Choose a parent checkpoint and group related edits. To keep gains from earlier combinations, set <code>references</code> to their binary masks.</li><li>Run a bounded search. Use the same campaign name, parent, inputs and configuration to resume. Pause after a completed trial.</li><li>Review predictions against measured results. Freeze the chosen combination before opening your final panel.</li><li>Confirm on a separate test set. The report tracks protected wins and subcases from reference masks.</li></ol><p class="helper">For independent tests beyond a campaign, go to Evidence.</p>`))}
 ${existing.length?panel("Saved campaigns",pad(`<div class="chips">${existing.map(n=>`<button ${action("studyPick",n)}>${E(n)}</button>`).join("")}</div>`)):""}</div></div></section>`;
}
function finalize(detached=false){
 const available=data.results.filter(r=>r.revision===revision&&r.summary.passed&&r.summary.eligible);
 const eligible=available.filter(r=>!r.conflicts?.length);
 const blocked=available.flatMap(r=>r.conflicts||[]);
 const exports=data.children.exports,restoreNames=data.children.restored,branches=data.children.branches;
 const bakeForm=panel("Bake a new model",pad(`<p>Write the selected weights into a fresh model. Use its native runtime without Workshop, the donor or an adapter.</p>
 ${input("export-name","New output folder",fresh("Model "+short(revision),exports))}
 ${eligible.length?field("export-report",eligible.map(r=>[r.name,r.name+" · "+r.summary.candidate+" / "+r.summary.questions]),reportName,"Passing report")+
 callout("The exported model will be reopened and checked against every saved final test of the same weights."):
 callout(blocked.length?"The same weights failed the final test criteria in "+E([...new Set(blocked)].join(", "))+".":"This checkpoint has no eligible test report. "+link("gradePage","Run a test"),"warn")}
 <label class="check"><input type="checkbox" id="private-copy"> Include private recovery data</label>
 <small>Restore all original files without the project history. This may need as much space as another copy. Share only the <code>model</code> folder if you want to keep the original private.</small>
 <label class="check"><input type="checkbox" id="ungraded"> Export weights only, with no behavioral approval</label>
 <div id="bake-warning" class="hide">${callout("The receipt will mark this as ungraded, even if tests failed. Use it for evaluation or recovery.","warn")}</div>
 <div class="spaced"><small>From ${E(revLabel(revision))}</small>${btn("bake","Bake model","finalize","",null,!eligible.length||revision==="base")}</div>`),tag(short(revision),"blue"),"Every export has its own receipt. Keep the history for reversal.");
 const carry=detached?"":panel("Move the experiment",pad(`
 <p>Make a self-contained folder with this branch and the model. Copy it to Inputs on another computer, then choose New project and Resume a transfer.</p>
 ${field("carry-type",[["","Original model with edits pending"],...exports.map(n=>[n,"Finished model · "+n])],"","Contents")}
 ${input("carry-name","New transfer folder",fresh("Project "+short(revision),data.children.transfers||[]))}
 ${btn("carry","Save transfer","fork","alt","",revision==="base")}
 ${isArchive()?"":`<h3>Pocket Workshop</h3><p>Take this branch to the single-file browser editor. Use the same original SafeTensors, NPY or mapped binary file. Up to 8,192 edited coordinates.</p><label class="row"><input type="checkbox" id="pocket-all"> Include other branches</label>${btn("pocket","Download notebook","fork","alt","",revision==="base")}`}`),"","Finished models must match this checkpoint. Tests and unrelated branches stay here. Share only with permission to distribute the weights.");
 const update=detached||!exports.length?"":panel("Deploy a smaller update",pad(`<p>Send the differences to someone with an identical base. Choose the matching export for this revision. A single file can also be patched in Java, Node.js or C++.</p>
 ${field("update-export",exports,recent?.name||exports.at(-1),"Verified bake")}
 ${input("update-name","New update folder",fresh("Update "+short(revision),data.children.updates||[]))}
 ${btn("seal","Create update","fork","alt","",revision==="base")}`),"","Keep the original model and verify the checksum separately. Patches may contain recoverable model data.");
 const share=panel("Save a branch",pad(`<p>Copy this checkpoint and its ancestors to a new folder. Use it with the identical source model on another machine.</p>${input("branch-name","New branch folder",fresh("Branch "+short(revision),branches))}${btn("branch","Export branch","fork","alt","",revision==="base")}`),"","A branch contains recoverable weight differences and metadata. Share only with authorized recipients.");
 const recover=panel("Verify or restore",exports.length?pad(`${field("export-pick",exports,recent?.name||exports.at(-1),"Finished model")}${btn("verify","Verify saved model","check","alt")}<hr><p>Choose the original or an ancestor of the exported checkpoint. Recovery writes a separate copy.</p>${field("restore-to",revMenu(),"base","Restore to")}${input("restore-name","New recovery folder",fresh("Recovered",restoreNames))}${btn("undo","Restore copy","reload","alt")}`):empty("No finished models","An export will be listed here after a successful bake."),tag(num(exports)),restoreNames.length?"Restored copies · "+E(restoreNames.join(", ")):"");
 return head(detached?"Recovery":"Finalize",detached?"Use saved history and finished exports, even when the original source is unavailable.":"Bake a standalone model, export a reversible branch or verify an earlier release.",detached?goBtn("projects","Projects","projects"):goBtn("evidence","Review tests","evidence"))+
 `<section class="stack">${liveHint()}${recent?.value?panel(recent.title,pad(`${drive?btn("drive","Download files","tensors","alt"):recent.value.output?path(recent.value.output):""}${recent.value.recovery?`<div class="eyebrow">Private recovery · ${bytes(recent.value.recovery.patch_bytes)}</div><strong>Save this SHA-256 separately.</strong>${path(recent.value.recovery.sha256)}<small>This pin checks the recovery data before restoring original files. Keep the export folder intact.</small><div class="actions">${btn("restoreKit","Restore original files","reload","alt small",recent.name)}</div>`:""}${recent.value.sha256?`<p>Update index SHA-256</p>${path(recent.value.sha256)}${recent.value.single?`<p>Patch for ${E(recent.value.single.name)} · ${E(recent.value.single.patch)}</p>${path(recent.value.single.sha256)}`:""}`:""}<details><summary>Receipt details</summary><pre>${E(js(recent.value))}</pre></details>`),tag("Complete","pass")):""}
 <div class="grid two"><div class="stack">${detached?historyPanel():bakeForm}${carry}${share}</div><div class="stack">${recover}${update}${file?"":panel("Project folder",pad(path(data.folder)+`<small>Finished models are under exports. Recovery uses restored, and saved branches use branches.</small>`))}</div></div></section>`;
}
let toolStatus="",libraryStack=[];
let commandFormat="powershell",commandMode="bundle";
const commandDrafts=new Map();
function commandField(a,x){
 const id="argument-"+a.key;
 const step=a.flag||a.key;
 const current=commandDrafts.get(x.name)?.[a.key]??"";
 const help=[a.hint,a.kind==="append"||a.kind==="many"?"One value per line":a.kind==="tail"?"Place each argument on its own line. Trusted programs only.":""].filter(Boolean).join(" · ");
 const placeholder=a.default===null?a.dtype==="path"?"File or folder":a.dtype==="integer"?"Integer":a.dtype==="number"?"Number":"":`Default · ${a.default}`;
 const caption=`${E(step)}${a.required?" *":""}`;
 let body;
 if(a.kind==="switch")body=`<label for="${id}" class="check"><input id="${id}" type="checkbox" ${current?"checked":""}> <code>${caption}</code></label>`;
 else {
   const control=["append","many","tail"].includes(a.kind)?`<textarea rows="3" wrap="off" spellcheck="false" id="${id}" placeholder="${E(a.choices.length?a.choices.join(", "):placeholder)}">${E(current)}</textarea>`
    :a.choices.length?`<select id="${id}">${options([["",placeholder||"Choose…"],...a.choices.map(k=>String(k))],current)}</select>`
    :`<input autocomplete="off" id="${id}" placeholder="${E(placeholder)}" value="${E(current)}" spellcheck="false">`;
   body=`<label for="${id}"><code>${caption}</code></label>${control}`;
 }
 return `<div class="field command-field">${body}${help?`<small class="helper">${E(help)}</small>`:""}</div>`;
}
function commandPanel(x){
 const required=new Set(x.exclusive.filter(g=>g.required).flatMap(t=>t.keys));
 const main=x.arguments.filter(a=>a.required||required.has(a.key));
 const optional=x.arguments.filter(a=>!main.includes(a));
 const list=arr=>arr.map(a=>commandField(a,x)).join("");
 const restrictions=x.exclusive.map(g=>`<p class="helper">${g.required?"Choose one":"Choose at most one"} of ${g.keys.map(k=>"<code>"+E(x.arguments.find(a=>a.key===k).flag||k)+"</code>").join(" or ")}.</p>`).join("");
 return `<div class="spaced"><h3 class="mono">${E(x.name)}</h3>${tag("Local command","blue")}</div>
 <p>${E(x.description[0].toUpperCase()+x.description.slice(1).replace(/\.$/,"")+".")}</p>
 ${x.notes?callout(E(x.notes)):""}
 <div class="grid two">${field("command-mode",[["bundle","Portable bundle"],["source","Source folder"],["wheel","Installed wheel"]],commandMode,"Edition")}
 ${field("command-format",[["powershell","PowerShell"],["posix","macOS / Linux shell"],["argv","Argument list · JSON"]],commandFormat,"Copy for")}</div>
 <div id="command-inputs">
 ${restrictions}${list(main)}
 ${optional.length?`<details class="mt"><summary>Optional arguments (${optional.length})</summary>${list(optional)}</details>`:""}
 </div>
 <div class="spaced"><strong>Command</strong>${link("commandReset","Reset fields")}</div>
 <div id="command-output" aria-live="polite"></div>
 <small>Review the command before running it in your terminal. Workshop only formats text here. Entries stay in memory in this tab.</small>
 <details><summary>Syntax from Workshop</summary><pre>${E(x.usage)}</pre></details>`;
}
function updateCommand(){
 const x=library.commands[toolIndex];if(!x||!$("command-output"))return;
 const mode=commandMode=val("command-mode"),format=commandFormat=val("command-format");
 const errors=[],values={},params=[],options=[],tail=[];
 const filled=new Set();
 for(const a of x.arguments){
   const f=$("argument-"+a.key), label=a.flag??a.key;
   const v=values[a.key]=a.kind==="switch"?f.checked:f.value;
   if(v===false||!String(v).trim()){if(a.required)errors.push("Enter "+label);continue;}
   filled.add(a.key);
   if(a.kind==="switch"){options.push(a.flag);continue;}
   const parts=String(v).split(/\r?\n/).filter(k=>k.trim()).map(t=>t.trim());
   const many=["append","many","tail"].includes(a.kind);
   if(!many&&parts.length!==1)errors.push("Use one value for "+label);
   for(const s of parts){
     if(/[\x00-\x1f\x7f]/.test(s))errors.push("Remove control characters in "+label);
     if(a.kind!=="tail"&&/^-(?![\d.])/.test(s))errors.push("Avoid flag-like values in "+label);
     if(a.dtype==="integer"&&!/^[+-]?\d+$/.test(s))errors.push("Use an integer for "+label);
     if(a.dtype==="number"&&(!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?$/.test(s)||!Number.isFinite(Number(s))))errors.push("Use a finite number for "+label);
     if(a.choices.length&&!a.choices.some(k=>String(k)===s))errors.push("Choose an available value for "+label);
   }
   if(a.kind==="tail"){
     if(parts[0].startsWith("-"))errors.push("Supply the executable first for "+label);
     tail.push(a.flag,...parts);
   }else if(!a.flag)params.push(...parts);
   else if(a.kind==="append")for(const s of parts)options.push(a.flag,s);
   else options.push(a.flag,...parts);
 }
 commandDrafts.set(x.name,values);
 for(const g of x.exclusive){
   const n=g.keys.filter(y=>filled.has(y)).length;
   if((g.required&&!n)||n>1)errors.push((g.required?"Choose exactly one of ":"Choose at most one of ")+g.keys.join(", "));
 }
 const runtime=filled.has("runner")||filled.has("process");
 if(x.name==="bake"&&(filled.has("evidence")!==runtime||filled.has("guard")&&!runtime))errors.push("Use a runtime with test evidence. Omit both for weights only.");
 if(x.name==="check-model"&&(runtime!==filled.has("inputs")||!filled.has("run")&&(runtime||filled.has("scratch"))))errors.push("Enable --run for scratch checks. Use runtime and inputs together.");
 const win=format==="powershell"||format==="argv"&&navigator.platform.startsWith("Win");
 const prefix=mode==="wheel"?["neuron-workshop"]:mode==="bundle"?win?
      [".\\Runtime\\python.exe","-I","-B","-X","utf8",".\\NeuronWorkshop\\workshop.py"]:["./workshop.sh"]:
      [win?"python":"python3","workshop.py"];
 const args=[...prefix,...x.words,...params,...options,...tail];
 if(format==="powershell"&&args.some(s=>/["\u2018-\u201F]/.test(s)))errors.push("Use JSON for arguments containing literal double or typographic quotes.");
 const quote=s=>/^[a-zA-Z0-9_.\\\/-]+$/.test(s)?s:"'"+s.replaceAll("'",format==="powershell"?"''":"'\"'\"'")+"'";
 const cmd=format==="argv"?JSON.stringify(args,null,2):args.map(quote).join(" ");
 const notes=filled.has("trusted")||filled.has("process")||filled.has("codec")||filled.has("allow_tools")?callout("This command may load trusted files or run code with your local permissions. Inspect each source first.","warn"):"";
 $("command-output").innerHTML=errors.length?callout([...new Set(errors)].map(E).join("<br>"),"warn"):`${notes}<div class="command-preview"><pre id="command-text">${E(cmd)}</pre>${btn("copy","Copy","copy","alt small",cmd)}</div>`;
}

function libraryPage(){
 const list=library[tab]||[],earlier=tab==="ports",cmd=tab==="commands";
 return head("Tool library","Find a function, check its inputs or see where an earlier tool fits.",tabs("catalog",tab,[["modules","Modules"],["commands","Commands"],["ports","Earlier tools"]]))+
 `<section class="panel"><div class="pad filters">${input("tool-query",cmd?"Search commands and options":earlier?"Search earlier files and replacements":"Search modules and functions",toolQ,"Try surgery, layer density or teacher") }${field("tool-group",[["","All groups"],...[...new Set(list.map(x=>x.group))].sort()],toolGroup,"Group")}${field("tool-status",[["",cmd?"Any inputs":earlier?"All categories":"All observations"],...(tab==="modules"?[["in-browser","Example passed in browser"],["on-desktop","Example needs desktop"]]:[]),...[...new Set(list.map(x=>x.status))].sort()],toolStatus,cmd?"Inputs":earlier?"Migration":"Test evidence")}</div></section>
 <section class="grid browse library">${panel("Results",`<div id="tool-results" class="tall"></div>`,'<span id="tool-count" class="tag" aria-live="polite"></span>')}${panel(cmd?"Command builder":earlier?"Migration notes":"Module guide",`<div class="pad stack tool-section" id="tool-detail"></div>`,libraryStack.length?link("toolback","Back to selection"):"",cmd?"Run from the extracted bundle or source folder. Fields marked * are required. See COMMANDS.md for the full reference.":earlier?"Matching names describe an interface. A workflow link points to a suggested starting place. Earlier private checkpoints, data and machine-specific launchers are excluded.":"Paths are relative to the extracted source folder. Test observations refer to the release checks. Rerun them on your own system.")}</section>`;
}
function toolRank(x,terms,key){
 const name=x.name.toLowerCase(),short=(x.alias||"").toLowerCase(),stem=name.split(".").pop();
 const api=(x.symbols||[]).map(s=>s.name.toLowerCase()),match=api.join(" ");
 const tokens=[name,short,stem,name.replace(/\.py$/,"")];
 const spec=[x.path,x.target,x.group,x.aliases,x.package,x.status,x.words?x.usage+" "+x.notes:"",...(x.matched||[]),...(x.other||[]),...(x.dependencies||[])].join(" ").toLowerCase();
 const desc=x.description.toLowerCase();
 let points=tokens.includes(key)?100:api.some(s=>s===key||s.split(".").pop()===key)?35:0;
 for(const t of terms){
   const n=stem.includes(t)?14:short.includes(t)?12:name.includes(t)?9:match.includes(t)?7:spec.includes(t)?4:desc.includes(t)?1:0;
   if(!n)return -1;
   points+=n;
 }
 return points;
}
function updateLibrary(scroll=false){
 const list=library[tab],key=toolQ.toLowerCase().trim();
 const terms=key.split(/[\s.\/\\]+/).filter(Boolean).map(t=>({neron:"neuron",nerons:"neuron",whight:"weight",whights:"weight",frankenstein:"frankenstin",wight:"weight",regration:"regression",weights:"weight"})[t]||t);
 const filtered=[];
 list.forEach((x,i)=>{
    if(toolGroup&&x.group!==toolGroup)return;
     if(toolStatus==="in-browser"){if(x.web_sample!=="passed")return;}
     else if(toolStatus==="on-desktop"){if(!x.web_sample||["passed","unknown"].includes(x.web_sample))return;}
     else if(toolStatus&&x.status!==toolStatus)return;
    const score=terms.length?toolRank(x,terms,key):0;
    if(score>=0)filtered.push([x,i,score]);
 });
 if(terms.length)filtered.sort((a,b)=>b[2]-a[2]);
 if(!filtered.some(([,i])=>i===toolIndex))toolIndex=filtered[0]?.[1]??-1;
 $("tool-count").textContent=num(filtered.length)+" of "+num(list.length);
 $("tool-results").innerHTML=filtered.map(([x,i])=>`<button class="choose ${i===toolIndex?"selected":""}" aria-pressed="${i===toolIndex}" ${action("tool",i)}><strong class="mono">${E(x.name)}</strong><small>${E(x.group)} · ${E(x.status||x.package||"API")}${x.web_sample==="passed"?" · Browser example":drive&&x.web_sample&&x.web_sample!=="unknown"?" · Desktop example":""}</small></button>`).join("")||empty("No matches","Try a different term, group or evidence filter.");
 const sel=$("tool-results").querySelector(".selected");
 if(scroll&&sel)$("tool-results").scrollTop=sel.offsetTop;
 const x=list[toolIndex];
 if(!x){$("tool-detail").innerHTML="<p>Select an item from the list.</p>";return;}
 if(tab==="commands"){$("tool-detail").innerHTML=commandPanel(x);updateCommand();return;}
 const links=(x.links||[]).map(k=>`<button ${action("module",k)}>${E(k)}</button>`).join("");
 const chosen=library.examples?.[x.example_id];
 const inBrowser=x.web_sample==="passed";
 const needsHost=x.web_sample&&!inBrowser&&x.web_sample!=="unknown";
 const webNote=inBrowser?tag("Example passed in the offline browser","pass"):
  needsHost?tag("Desktop example","blue"):"";
 const webReason=needsHost?`<p class="helper">This example needs ${E(x.web_sample)}. Use the full CPU edition or install the corresponding packages. Other functions in this module may have different requirements.</p>`:"";
 const example=chosen?`<div class="sample">
 <h3>${x.via?"Linked test":"Observed test"}</h3>
 <p>${x.via?"A function in "+E(x.via)+" ran during this test.":"This test entered at least one function in the module."} Run it from the source folder with its dependencies.</p>
 ${webNote}${webReason}
 ${drive&&needsHost?"":`<div class="row">${btn("exercise","Run this example","play","alt",x.name)}<small>Uses sample data in a fresh copy</small></div>`}
 ${path("python workshop.py try-tool "+x.alias)}
 <details><summary>Run the individual source test</summary>${path(chosen.run)}</details>
 <details><summary>View test · ${E(chosen.path)} · line ${num(chosen.line)}</summary>
 <pre>${E(chosen.code)}</pre><p class="helper">The full file includes imports and setup.</p></details></div>`:"";
 const headnote=x.internal?"Internal helpers":x.package||"";
 const priority=s=>terms.length&&terms.every(z=>s.name.toLowerCase().includes(z));
 const symbols=(x.symbols||[]).slice().sort((a,b)=> Number(priority(b))-Number(priority(a)));
 const sym=s=>`<details><summary>${E(s.name)}</summary><pre>${E(s.signature||s.name)}</pre>${s.description?`<p>${E(s.description)}</p>`:""}
 ${s.source_kind==="public"?`<small>Workbench name</small>${path(x.alias+"."+s.name)}`:""}
 ${s.origin?`<p>Defined in ${link("module",s.origin,s.origin)}</p>`:""}${s.reached?`<small>Observed in <code>${E(s.reached)}</code></small>`:""}</details>`;
 const fold=(arr,label)=>arr?.length?`<details><summary>${E(label)} · ${num(arr.length)}</summary><p class="mono">${arr.map(E).join(", ")}</p></details>`:"";
 $("tool-detail").innerHTML=`<div class="row">${tag(x.group,"blue")}${tag(x.status||"API",x.status==="Test reached"?"pass":"")}${inBrowser?tag("Browser example"):needsHost?tag("Desktop example"):""}${x.internal?tag(headnote):""}</div>
 <div><h2 class="mono">${E(x.name)}</h2>${x.path?`<small class="mono">${E(x.path)}</small>`:""}</div><p>${E(x.description)}</p>
 ${x.target?`<h3>Current module</h3><div class="chips"><button ${action("module",x.target)}>${E(x.target)}</button></div>`:""}
 ${x.dependencies?.length?`<small>Referenced libraries · ${x.dependencies.map(E).join(", ")}. Some are optional or only used by specific commands.</small>`:""}
 ${x.usage?`<div><h3>Inspect in Python</h3>${path(x.usage)}</div>`:""}
 ${x.notes?`<p class="helper">${E(x.notes)}</p>`:""}
 ${fold(x.matched,"Matching names") }${fold(x.other,"Other original names") }${fold(x.copies,"Files with identical source")}
 ${example}
 ${symbols.length?`<div><h3>Functions and classes · ${num(symbols.length)}</h3><div class="limit">${symbols.map(sym).join("")}</div></div>`:"" }
 ${links?`<div><h3>Connected modules · ${num(x.links.length)}</h3><div class="chips limit">${links}</div></div>`:""}
 ${x.example?`<div><h3>Explore the topic</h3><p class="helper">This command covers the wider topic. Examples can write a new folder.</p>${path(x.example)}</div>`:""}
 ${fold(x.tests,"Related test files")}`;
}
function guide(){
 return head("Quick guide","Work locally with your own weights. Keep the source and its history until you have verified recovery.",file?btn("launch","Start Workshop","play"):btn("example","Run example","play"))+
 `<section class="grid split"><div class="stack">${panel("A first experiment",pad(`<ol class="steps"><li>Open Projects and run the included example. Inspect the negative control alongside the correction. Both gain answers, only one passes the original panel.</li><li>For your model, put a dedicated copy under Inputs. Choose New project and point to its relative file or folder.</li><li>In Weights, search for a parameter and inspect its distribution. Live Surgery lets you choose coordinates, append changes and stage the JSON recipe.</li><li>In Evidence, choose a runtime and supply questions with acceptable outcomes. Repeat across batch sizes. Check first losses, rewritten answers and layer changes.</li><li>Use Finalize to write a fresh model folder, verify the saved model, then recover an earlier checkpoint to test your rollback. Recovery is also available from Projects.</li></ol>`))}
 ${panel("Choose an editing path",pad(`<h3>Tensor projects</h3><p>SafeTensors, supported sharded layouts, NPZ or NPY, mapped raw buffers, Flax MessagePack, TensorFlow.js, supported GGUF and Strata storage, TFLite, ONNX, OpenVINO IR and optional framework readers. Locked types appear in Weights. Trusted loaders require explicit startup permission.</p><h3>Structural projects</h3><p>Capture a separately edited candidate in any file format, or grow supported SafeTensors blocks. Structural history tracks files and bytes. Native evaluation still requires the correct engine.</p><h3>Training and searches</h3><p>Harvest training examples using Teacher. Prepare groups of edits in Campaigns, test on validation cases and freeze before testing on new inputs.</p>`))}
 </div><div class="stack">${panel("Command line",pad(`<p>Run inside the source folder with Python 3.10 or newer and NumPy. The Windows and Linux bundles include Python.</p>${["python workshop.py doctor","python workshop.py studio","python workshop.py first-run exercise","python workshop.py --help"].map(path).join("")}<p class="helper">See README.md and the included guides for installation, supported formats, the worker protocol and advanced examples.</p>`))}${panel("What stays local",pad(`<p>The browser uses a loopback server with a per-session token. Keep the launch link private. Close the server with End session.</p><p>Use trusted model files. Keep input folders free of unrelated files. Project history and reports can contain sensitive weights, questions and outputs.</p><p>Steady grades on a fixed panel do not guarantee performance on all inputs. Retest finished models in their intended environment.</p>`))}
 ${tile("library","Explore tools","Find APIs, commands and migration notes.")}</div></section>`;
}


function setInput(id,content){
 const t=$(id); if(!t)throw Error("This field is no longer on screen.");
 t.value=typeof content==="string"?content:js(content);remember(id);
 if(id==="forecast-plan"&&$("fc-editor")&&document.activeElement?.closest("#forecast-advanced")){$("fc-editor").innerHTML=forecastForm(readForecastDraft());invalidateForecast();}
}
async function saved(actionName){
 const args={};
 if(["undo","verify"].includes(actionName))args.export=val("export-pick");
 if(actionName==="undo"){args.name=val("restore-name");args.revision=val("restore-to");}
 if(actionName==="branch")args.name=val("branch-name");
 if(actionName==="seal"){args.name=val("update-name");args.export=val("update-export");}
 if(actionName==="carry"){args.name=val("carry-name");args.export=val("carry-type");}
 if(actionName==="bake"){
   args.name=val("export-name");args.with_recovery=$("private-copy").checked;
   if($("ungraded").checked)args.weights_only=true;
   else args.report=val("export-report");
 }
 const value=await api(actionName,args);
 recent={title:({bake:"Model saved",undo:"Copy restored",verify:"Saved model verified",branch:"Branch exported",carry:"Transfer ready",seal:"Update ready"})[actionName],value,name:args.export||(actionName==="bake"?args.name:null)};
 data=await api(detached?"recovery":"open");render(true);notice(recent.title);
}
async function runCampaign(k) {
 const name=val("study-name");
 const args={name,runtime:obj("runtime")};
 if(k==="campaign"){args.steps=Number(val("trial-count"));args.strategy=val("trial-strategy");args.plan=obj("group-plan");args.panel=obj("validation");}
 if(k==="confirm"){args.panel=obj("holdout");args.report=val("confirm-name");}
 if(k==="harvest"){
   args.name=val("training-name");args.panel=obj("training");
   args.revisions=[...document.querySelectorAll('input[name="teachers"]:checked')].map(x=>x.value);
 }
 const value=await api(k,args);
 if(k==="progress"||k==="campaign") {
   studied=name;studyStats=value;
   if(k==="campaign")data=await api("open");
   campaignMode="progress";render(true);
   notice(num(value.measured)+" measured. "+(value.winner?"A validation winner is available.":"No eligible winner yet."));
 } else if(k==="harvest") {data=await api("open");render();result("Training observations saved",value);}
 else if(k==="freeze"){studied=name;campaignMode="confirm";render(true);notice("Frozen mask "+value.mask+". Prepare your final test panel.");}
 else if(k==="confirm"){data=await api("open");choose(value.revision);reportName=args.report;report=value;page="evidence";render(true);}
}
const labels={reviewRun:"Rechecking every saved answer",reviewDraft:"Checking the proposed wording",reviewUse:"Creating a validation draft",parity:"Rechecking both reports and comparing passes",repeatReady:"Checking the original test",forecastRun:"Encoding proposed strengths",forecastStage:"Verifying each stored coordinate",trialSetup:"Checking available storage families",trialRun:"Testing export, reload and exact recovery on temporary copies",rescue:"Reconstructing and verifying the original files",rescue_check:"Verifying private recovery data",layerRun:"Mapping stored connections and checking files",layerTensor:"Inspecting stored weights",batchStage:"Staging independent checkpoints",exercise:"Verifying the example and running it on local sample data",sweep:"Evaluating strengths and replaying eligible changes",measurePath:"Measuring linear path gains",diagnose:"Checking matched trials",matrix:"Reading stored connections",crossfit:"Learning cross-stream weights",connect:"Connecting streams",influence:"Measuring output responses",seal:"Checking source and packaging changes",carry:"Verifying model transfer",record:"Measuring repeated activations",pair:"Matching recorded channels",challenge:"Preparing questions",create:"Indexing the model",example:"Training and scoring both branches",probe:"Comparing live outputs",apply:"Staging changes",tensor:"Inspecting stored weights",grade:"Scoring all checkpoints",report:"Checking the report",bake:"Writing and checking the model",undo:"Restoring a separate copy",campaign:"Measuring trials",harvest:"Collecting training examples",confirm:"Testing frozen weights",branch:"Verifying branch",verify:"Checking saved files",open:"Reading the project",diff:"Comparing checkpoints"};
async function handle(k,v,node){
 if(k.startsWith("cp-"))return checkpointAction(k);
 if(drive&&k.startsWith("drive"))return drive.handle(k,v);
 switch(k){
 case "go":return go(v);
 case "lab-preview":return executeLab(false);
 case "lab-stage":return executeLab(true);
 case "lab-reset":labIdentity="";render();return;
 case "lab-catalog":return searchLab();
 case "dismiss":return notice("");
 case "cancel":return close();
 case "launch":return launch();
 case "quit":return show("End local session?","<p>All saved checkpoints, tests and exports stay on disk. Unsaved form changes will close with this tab.</p>",btn("cancel","Keep open","","alt")+btn("shutdown","End session","stop"));
 case "shutdown":
   close();await api("shutdown");closed=true;try{sessionStorage.removeItem("workshop-session");}catch{}
   $("rail").style.display="none";$("top").style.display="none";$("page").style.marginLeft="0";if(drive)$("drive-host").hidden=true;
   el.innerHTML=empty("Session ended",drive?"You can close this tab. Open this document again to load a saved workspace.":"You can close this tab. Run the launcher again to continue editing.");return;
 case "copy":
   try{await navigator.clipboard.writeText(v);node.textContent="Copied";}catch{prompt("Copy this text",v);}
   return;
 case "new":if(file)return launch();return newProject();
 case "rescan":{const prev=["project-name","project-kind","model-name","pocket-file"].map(id=>[id,val(id)]);inv=await api("inventory");newProject();for(const [id,value]of prev)$(id).value=value;$("design-panel").hidden=val("project-kind")!=="weave";$("pocket-panel").hidden=val("project-kind")!=="pocket";return;}
 case "open":return loadProject(v);
 case "recovery":{
   const meta=await api("recovery",{project:v});
   data=meta;current=v;detached=true;recent=null;revision="base";page="finalize";render(true);return;
 }
 case "reload":inv=await api("inventory");render();return;
 case "example":
 case "create":{
   if(file)return launch();
   const payload=k==="example"?{kind:"example",project:freshProject("Classifier lab")}:{kind:val("project-kind"),project:val("project-name"),model:val("model-name")};
   if(payload.kind==="pocket")payload.notebook=val("pocket-file");
   if(payload.kind==="weave"&&!payload.model)payload.design=obj("design-plan");
   if(!payload.project||(k==="create"&&!payload.model&&payload.kind!=="weave"))throw Error("Enter both a project name and a relative model path.");
   close();
   const item=await api("create",payload);
   inv=await api("inventory");await loadProject(item.project,item.revision);return;
 }
 case "selectRev":choose(v);return go(page,false);
 case "revInfo":return result("Checkpoint details",data.history.find(x=>x.id===revision));
 case "compare":return show("Compare checkpoints",field("compare-select",revMenu(),data.history.find(x=>x.id===revision)?.parent||"base","From")+`<p>Compare with ${E(revLabel(revision))}.</p>`,btn("cancel","Cancel","","alt")+btn("diff","Compare","fork"));
 case "diff":{
   const against=val("compare-select");close();
   const difference=await api("diff",{against});
   if(!difference.tensors)return result("File changes",difference);
   show("Stored weight changes",`<p>${E(revLabel(against))} → ${E(revLabel(revision))}</p>`+(difference.tensors.length?table(["Tensor","Changed","Max |Δ|","Index",""],difference.tensors.map(x=>[`<code>${E(x.name)}</code>`,num(x.changed),decimal(x.max_abs),E(JSON.stringify(x.index)),link("tensor","Inspect",x.name)])):"<p>No change in stored values.</p>"),btn("cancel","Done","","alt"),true);
   compareTo=against;heat=null;return;
 }
 case "trialSetup":return trialDialog(await api("compatibility"));
 case "trialRun":{
   const opts=$("test-runtime")?.checked?{runtime:obj("runtime"),inputs:obj("compat-inputs")}:{};
   close();const item=await api("compatibility",{run:true,...opts});
   if(!item.executed)return result("No change available",item);
   return trialDialog(item);
 }
 case "restoreKit":{
    const from=v?`<p>Restore the original files using only the export <strong>${E(v)}</strong>.</p>`:
      `<p>Place the export folder with its model, recovery data and receipt in Inputs.</p>${path(inv.input_folder)}
      ${input("rescue-folder","Export folder within Inputs","","My export",'list="export-options"')}<datalist id="export-options">${inv.inputs.filter(x=>x.kind==="folder").map(p=>`<option value="${E(p.name)}"></option>`).join("")}</datalist>`;
    show("Restore original files",`${from}${input("rescue-pin","Recovery SHA-256 saved when baking","","64 characters",'maxlength="64" autocomplete="off"')}
      ${input("rescue-name","New folder in Recovered","Restored original")}<small>The model stays unchanged. Restoration writes only to a new folder. An old project or model loader is unnecessary.</small>`,
      btn("cancel","Cancel","","flat")+btn("rescue_check","Check files","check","alt",v)+btn("rescue","Restore copy","reload","",v));return;
 }
 case "rescue_check":case "rescue":{
    const args={sha256:val("rescue-pin").toLowerCase(),name:val("rescue-name"),...(v?{export:v}:{folder:val("rescue-folder")})};
    if(!/^[a-f0-9]{64}$/.test(args.sha256)||(!v&&!args.folder)||!args.name) {
      const f=modal.querySelector(".callout");if(f)f.remove();
      modal.querySelector(".pad").insertAdjacentHTML("beforeend",callout("Enter both folder names and the full 64-character recovery SHA-256.","warn"));return;
    }
    close();
    try{
      const done=await api(k,args);
      show(k==="rescue"?"Original files restored":"Recovery verified",`<p>${singular(done.original_files,"original file")} · ${bytes(done.original_bytes)}</p>${done.output?path(done.output):"<p>All reconstructed hashes match. No copy was written.</p>"}<p class="helper">Recovery SHA-256</p>${path(done.sha256)}`,btn("cancel","Done","check")+(k==="rescue"?"":btn("resumeRecovery","Restore files…","reload","alt",JSON.stringify(args))));return;
    }catch(err){
      await handle("restoreKit",v,null);$("rescue-name").value=args.name;$("rescue-pin").value=args.sha256;if(!v)$("rescue-folder").value=args.folder;
      modal.querySelector(".pad").insertAdjacentHTML("beforeend",callout(E(err.message||String(err)),"error"));return;
    }
 }
 case "resumeRecovery":{
   const a=JSON.parse(v);await handle("restoreKit",a.export||"",null);$("rescue-name").value=a.name;$("rescue-pin").value=a.sha256;if(a.folder)$("rescue-folder").value=a.folder;return;
 }
 case "layers":if(layerResult){mapOpen=true;return render(true);}return layerSetup();
 case "layerSetup":return layerSetup();
 case "layerRun":{
   const against=val("layer-compare"),match=val("layer-match");close();
   const measurement=await api("density",{against,match});
   layerResult=measurement;layerGroup=null;layerView="groups";layerQuery="";layerOrder="changed";layerOffset=0;
   mapOpen=true;render(true);return;
 }
 case "layerSave":{
   const url=URL.createObjectURL(new Blob([JSON.stringify(layerResult,null,2)+"\n"],{type:"application/json"}));
   const a=document.createElement("a");a.download="Layer map "+short(revision)+".json";a.href=url;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);return;
 }
 case "layerDrill":case "layerTab":
   layerView=k==="layerDrill"?"weights":v;layerGroup=k==="layerDrill"?v:null;layerQuery="";layerOffset=0;return render(true);
 case "layerMove":layerUpdate(Number(v));$("layer-rows").scrollIntoView({block:"start"});return;
 case "layerTensor":return layerInspect(v);
 case "layerRow":return layerInspect(...JSON.parse(v));
 case "exitLayers":mapOpen=false;return go("tensors");
 case "scanTensor":case "jumpWeight":case "weightPage":{
    const index=k==="jumpWeight"?readLocation():Number(v);
    await loadMap(k==="scanTensor"?"whole":"window",index);
    $("tensor-detail").innerHTML=tensorDetail();
    return;
 }
 case "inspect":case "tensor":{
   mapOpen=false;close();
   if(v!==""&&target!==v){target=v;heat=null;}
   if(data.model.items.find(x=>x.name===target)?.editable)await loadMap();
   if(page!=="tensors"){page="tensors";render(true);}
   else { $("tensor-detail").innerHTML=tensorDetail();$("tensors").innerHTML=tensorList(); }
   return;
 }
 case "editAt":case "editTensor":return setupEdit(v);
 case "method":method=v;render();return;
 case "direct":return direct(v);
 case "exampleRecipe":setInput("plan-stage",data.recipe);return;
 case "format":{const form=obj(v);setInput(v,file?form:await api("format_json",{plan:form}));return;}
 case "reset":drafts.delete(keyFor(v));if(v==="forecast-plan")forecastResult=null;render();return;
 case "preset":{
   const list=data.config.kind==="example"?["cases.json","runtime.json","correction.json","negative-control.json","groups.json","train.json","validation.json","test.json"]:inv.json;
   show("Load JSON from inputs",path(data.assets)+input("preset-file","Relative path",list[0]||"","sample.json",'list="preset-options"')+`<datalist id="preset-options">${list.map(p=>`<option value="${E(p)}"></option>`).join("")}</datalist>`,btn("cancel","Cancel","","ghost")+btn("read-preset","Load JSON","projects","",v));return;
 }
 case "read-preset":{const file=val("preset-file");close();setInput(v,await api("preset",{file,as_text:true}));return;}
 case "probe":{
   if(file)return launch();
   const result=await api("preview",{runtime:obj("runtime"),inputs:obj("watch-inputs"),against:val("watch-against")});
   probeResult(result);return;
 }
 case "challenge":{
   if(file)return launch();
   const split=({training:"train",validation:"validation",holdout:"test","test-panel":"test"})[v];
   if(!split||!$(v))return;
   if(drafts.has(keyFor(v))&&!confirm("Replace your current questions with the language challenge?"))return;
   const panel=await api("challenge",{settings:{split}});
   setInput(v,panel);notice(num(panel.cases.length)+" questions loaded. Check the runtime and token budget.");return;
 }
 case "fcAppend":return forecastEdit(null);
 case "fcDrop":return forecastEdit(Number(v));
 case "forecastAt":return focusForecast(v);
 case "forecastRun":{
   if(file)return launch();
   if($("fc-help")?.dataset.invalid)throw Error($("fc-help").innerText);
   const plan=obj("forecast-plan");
   const report=await api("forecast",{plan});
   forecastResult={key:keyFor("fc"),plan,report,channel:0};
   $("forecast-detail").innerHTML=forecastBody(forecastResult);
   if(innerWidth<920)$("forecast-detail").scrollIntoView({block:"start"});
   return;
 }
 case "forecastPick":{
   const {report:x}=currentForecast(),r=x.rows[Number(v)];
   if(!r?.valid||!r.changed)throw Error("Choose a changed strength.");
   const rows=x.columns.map((p,i)=>[`<code>${E(p.target)} [${E(p.index.join(", "))}]</code>`,decimal(p.before),decimal(r.requested[i]),decimal(r.stored[i])]);
   return show("Stage this strength?",`<p>At strength ${decimal(r.strength)}, ${num(r.changed)} of ${num(x.columns.length)} coordinates change. ${num(r.erased)} requests round back to the initial value.</p>${table(["Weight","Before","Requested","Stored"],rows)}<p>This creates an ungraded checkpoint. The source model stays unchanged.</p>`,
     btn("cancel","Cancel","","ghost")+btn("forecastStage","Verify and stage","fork","",v),true);
 }
 case "forecastStage":{
    const {plan}=currentForecast(),index=Number(v);
    close();
    const saved=await api("forecast",{plan,index});
    data=await api("open");choose(saved.staged);forecastResult=null;
    return go("overview",true);
 }
 case "sweepStart":choose("base");method="strength";render(true);return;
 case "sweep":{
   if(file)return launch();
   const plan=obj("screen-plan"),toward=val("screen-toward");
   if(toward){
     if(plan.direction)throw Error("Choose manual coordinates in Move toward or remove the direction field.");
     formControl(plan,"toward",toward);
   }
   const value=await api("screen_path",{plan,panel:obj("screen-panel"),stage:v==="stage",check_all:$("screen-full").checked});
   if(value.revision){data=await api("open");choose(value.revision);method="strength";render(true);}
   return sweepReport(value);
 }
 case "batchBuild":case "batchSplit":return fillBatch(k==="batchSplit");
 case "batchStage":{
    if(file)return launch();
    const plan=obj("batch-plan");
    if(Object.keys(plan).length!==1||!Array.isArray(plan.recipes))throw Error("Supply one recipes array.");
    rememberForm(plan.recipes,val("batch-plan"));
    const value=await api("stage_batch",{recipes:plan.recipes});
    data=await api("open");render();return batchResults(value);
 }
 case "batchGo":close();choose(v);return go("overview",true);
 case "measurePath":{
   if(file)return launch();
   return pathReport(await api("transmission",{plan:obj("product-plan"),against:val("path-before")}));
 }
 case "matrix":{
   if(file)return launch();
   const value=await api("matrix",{start:Number(v)||0});if(modal.open)close();return showMatrix(value);
 }
 case "influence":{
   if(file)return launch();
   if(!val("link-probe"))throw Error("Choose an input NPZ to measure influence.");
   return connectionSummary(await api("influence",{samples:val("link-probe")}));
 }
 case "crossfit":case "connect":{
   if(file)return launch();
   if(k==="crossfit"&&(!val("link-fit")||!val("link-val")))throw Error("Choose separate training and validation NPZ files.");
   const payload=k==="connect"?{plan:obj("link-plan")}:{name:val("link-run"),samples:val("link-fit"),validation:val("link-val"),settings:obj("link-options")};
   const value=await api(k,payload);
   data=await api("open");choose(value.revision);method="shared";render(true);
   if(value.validation){
     const rows=Object.entries(value.validation.streams).map(([name,m])=>[E(name),num(m.baseline),num(m.correct),num(m.gained),num(m.lost)]);
     show("Connections staged",`<p>Selected epoch ${num(value.validation.epoch)} · validation only</p>${table(["Output","Original","Selected","Gains","Losses"],rows)}
       ${value.retained?"":callout("Previously correct answers were lost. Inspect these changes before considering an export.","warn")}
       <p>Run final tests on new examples through the saved model.</p>${path(value.output)}`,btn("cancel","Done","check"),true);
   }else notice("Connections staged. Inspect the stored blocks or measure influence.");
   return;
 }
 case "record":{
   if(file)return launch();
   const value=await api("signals",{plan:obj("signal-settings"),runtime:obj("runtime"),name:val("signal-name")});
   await refresh();render();result("Recording verified",value);return;
 }
 case "pair":
 case "adapterPlan":
 case "apply":{
   if(file)return launch();
   const args=k==="pair"?{plan:obj("measured-pair"),host_signal:val("host-signal"),different_inputs:$("other-senses").checked}:method==="capture"?{candidate:val("candidate"),label:val("capture-label")}:{plan:obj("plan-"+method)};
   if(k==="pair")[args.donor,args.donor_signal]=JSON.parse(val("donor-recording"));
   else if(!["stage","capture","pack","merge","bias"].includes(method))args.donor=val(method+"-source");
   const adapterKey=method==="lora"?JSON.stringify([current,revision,encodeFields(args)]):"";
   if(k==="adapterPlan")formControl(args.plan,"preview",true);
   else if(adapterKey&&adapterMatch?.key===adapterKey)formControl(args.plan,"expect",adapterMatch.digest);
   const now=await api(k==="pair"?"pair":method,args);
   if(method==="lora"&&now.preview){
      adapterMatch={key:adapterKey,digest:now.plan_sha256};
      const rows=now.targets.map(p=>[E(p.source),E(p.target),E((p.rule||"low_rank").replaceAll("_"," ")),p.rank==null?"—":num(p.rank),p.scale==null?"—":decimal(p.scale),p.transpose?"Yes":"No",p.identity?tag("Identity"):tag("Mapped","pass")]);
      show("Adapter mapping",`<div class="spaced"><strong>${E(now.family)} · ${singular(now.changes,"proposed edit")}</strong><small>${singular(now.identities,"unchanged tensor")}</small></div><p>Source factors map to these weights on ${E(revLabel(revision))}. Staging will check what survives rounding.</p>${table(["Source","Target","Operation","Rank","Scale","Flip","Check"],rows)}<details><summary>Factor names and file checksums</summary><pre>${E(js(now))}</pre></details>`,btn("cancel","Return to settings","check"),true);return;
   }
   if(method==="wire"||k==="pair"){
     jobNow=now;
     const pairs=now.sites.flatMap(s=>s.matches.map(p=>[E(s.name),num(p.source),num(p.target),decimal(p.similarity),decimal(p.held_similarity),decimal(p.p_max),p.passes?(p.changes?tag("Candidate","pass"):tag("No change")):tag("Rejected","bad")]));
     show("Measured donor connections",`<p>${singular(now.campaign.groups.length,"group")} matched on the independent check and changed stored values. Run behavioral tests to measure actual capability.</p>${pairs.length?table(["Site","Donor","Host","Fit","Held","Shuffle p","Decision"],pairs):callout("No unambiguous channel passed the calibration criteria.","warn")}<details><summary>Measurement details</summary><pre>${E(js(now.sites))}</pre></details>`,btn("cancel","Close","","ghost")+btn("toStudy","Review as campaign","campaigns","","",!now.has_proposals),true);return;
   }
   data=await api("open");choose(now.revision);page="overview";render(true);
   if(now.family&&now.targets&&now.storage){
     adapterMatch=null;
     const rows=Object.entries(now.storage).map(([target,z])=>[E(target),num(z.changed),num(z.erased),num(z.collateral),decimal(z.max_rounding)]);
     show("Adapter checkpoint",`<p>${E(now.family)} · ${singular(rows.length,"updated tensor")} on ${E(revLabel(now.parent))}. The checkpoint now contains the stored result. Test it with the original model and the intended inference runtime.</p>${table(["Tensor","Changed","Erased","Collateral","Max rounding"],rows)}<details><summary>Mapping and precision details</summary><pre>${E(js(now))}</pre></details>`,btn("cancel","Done","check"),true);
   }
   else if(now.report)result("Precision schedule",now.report);
   else if(now.fit&&now.stored)result((now.rows?"Preference":"Projection")+" fit · validation after rounding",now.stored);
   else if(now.targets&&now.sources)result("Merged weights",now.targets);
   else if(Array.isArray(now.stored))result("Stored bias values",now.stored);
   notice("Checkpoint "+short(now.revision)+" saved. Inspect the change or run tests.");return;
 }
 case "report":await loadReport(v);render(true);return;
 case "evidenceMode":mode=v;return go("evidence",false);
 case "gradePage":mode="grade";return go("evidence");
 case "parity":{
   const trial=val("trial-name");
   const comparison=await api("parity",{report:reportName,trial});
   return comparisonView(comparison,trial);
 }
 case "reviewOpen":return reviewWording(js({forms:["Reply {answer}","Answer: {answer}","The answer is {answer}","{answer}."]}));
 case "reviewRun":{
   const raw=val("wording");
   const result=await api("audit_grades",{report:reportName,evidence_id:report.id,settings:obj("wording")});
   return reviewWording(raw,result);
 }
 case "reviewDraft":{
   const rules=val("wording");
   const args={report:reportName,evidence_id:report.id,settings:obj("wording"),draft:true};
   const result=await api("audit_grades",args);
   if(result.policy_id!==v)throw Error("The rules changed. Choose Check again before creating the draft.");
   const warn=drafts.has(keyFor("test-panel"))?" This replaces the current test draft.":"";
   return show("Create a validation draft?",`<p>Use these answers in a separate validation run.${warn} The original report stays intact. Use fresh cases for final confirmation.</p><details><summary>Wording rules</summary><pre>${E(rules)}</pre></details>`,
    btn("cancel","Cancel","","ghost")+btn("reviewUse","Use validation panel","reload", "",v)+`<textarea hidden id="wording">${E(rules)}</textarea>`);
 }
 case "repeatSetup":{
   const warn=drafts.has(keyFor("test-panel"))?" The panel and matching runtime settings in your draft will be replaced.":"";
   return show("Use the same questions?",`<p>Copy all inputs, grading rules, batch sizes, repeats and context from <strong>${E(reportName)}</strong>.${warn}</p>
     <p>Check the runtime settings in the new test. You can choose a different engine or device. Both reports remain available for comparison.</p>`,
     btn("cancel","Cancel","","ghost")+btn("repeatReady","Set up repeat","reload"));
 }
 case "reviewUse":
 case "repeatReady":{
   const review=k==="reviewUse"?await api("audit_grades",{report:reportName,evidence_id:report.id,settings:obj("wording"),draft:true}):null;
   if(review&&review.policy_id!==v)throw Error("Reopen the grading review to check this policy.");
   const repeat=await api("repeat_setup",{report:reportName});
   if(review)repeat.panel_json=review.panel_json;
   if(repeat.revision!==revision)throw Error("Select the original report again.");
   close();
   drafts.set(keyFor("test-panel"),repeat.panel_json);
   if(repeat.runtime_json){
       const type=JSON.parse(repeat.runtime_json).type;
       const swap=drive?type==="onnx":type==="onnx-web";
       drafts.set(keyFor("runtime"),swap?repeat.counterpart_json:repeat.runtime_json);
   }
   drafts.set(keyFor("report-label"),fresh((review?"Review ":"Repeat ")+short(revision),data.results.map(x=>x.name)));
   mode="grade";return go("evidence",false);
 }
 case "grade":{
   if(file)return launch();
   const name=val("report-label");
   const fresh=await api("grade",{runtime:obj("runtime"),panel:obj("test-panel"),name});
   drafts.delete(keyFor("report-label"));data=await api("open");report=fresh;reportName=name;gradeFilter=caseSearch="";mode="reports";render(true);return;
 }
 case "useEngine":setInput("runtime",inv.engines[Number(v)]);return;
 case "runtime":setInput("runtime",v==="dense"?{type:v,layers:[{weight:scalar().target}],trace:true}:v==="onnx"||v==="onnx-web"||v==="openvino"||v==="tflite"?{type:v}:{type:v,max_tokens:64});return;
 case "case":return caseDetails(v);
 case "passes":{
   const result=await api("chain",{report:reportName,case:v});
   if(result.evidence_id!==report.id)throw Error("The underlying evidence changed. Reopen the report.");
   show("All passes · "+v,'<div class="trace-ui">'+WorkshopTrace.detail(result,result.cases[0])+'</div>',btn("case","Summary","evidence","alt",v)+btn("cancel","Close"),true);
   return;
 }
 case "reportInfo":return result("Report details",{report:reportName,revision:report.revision,id:report.id,...report.summary});
 case "campaignMode":campaignMode=v;render();return;
 case "toStudy":{
    if(!jobNow||jobNow.parent!==revision||jobNow.base!==data.base)throw Error("Recompute the matches at this checkpoint.");
    if(drafts.has(keyFor("group-plan"))&&!confirm("Use these connections in place of the unsaved group plan?"))return;
    close();drafts.set(keyFor("group-plan"),js(jobNow.campaign));drafts.set(keyFor("study-name"),fresh("Connection trial",data.children.campaigns));
    studied="";studyStats=null;campaignMode="campaign";page="campaigns";render(true);
    notice("Group plan ready. Supply separate validation inputs and verify the runtime.");return;
 }
 case "studyPick":drafts.set(keyFor("study-name"),v);campaignMode="progress";render();return;
 case "studyDemo":{
   const setup=async(id,file)=>setInput(id,await api("preset",{file:file+".json",as_text:true}));
   await setup("runtime","runtime");
   if(campaignMode==="campaign"){await setup("group-plan","groups");await setup("validation","validation");}
   if(campaignMode==="confirm")await setup("holdout","test");
   if(campaignMode==="harvest")await setup("training","train");
   notice("Sample inputs loaded.");return;
 }
 case "diagnose":{
   if(file)return launch();
   if(!studied||studied!==val("study-name"))throw Error("Review this campaign first.");
   const level=val("cause-level"),idx=val("cause-index");
   if(level==="part"&&!/^\d+$/.test(idx))throw Error("Choose a whole check number from zero.");
   const payload={name:studied,runtime:obj("runtime"),case:$("cause-case").value,focus:val("cause-focus"),against:val("cause-base"),
                  part:level==="part"?Number(idx):null,metric:level==="metric"};
   return explainResult(await api(k,payload));
 }
 case "freezeConfirm":
   if(file)return launch();
   if(!studyStats?.winner||studied!==val("study-name"))throw Error("Review the current campaign first.");
   return show("Freeze this campaign?",`<p>Choose mask <code>${E(studyStats.winner.mask)}</code> permanently for ${E(studied)}. You can continue exploring in a new campaign.</p>`,btn("cancel","Back","","alt")+btn("freeze","Freeze","check"));
 case "freeze":close();
 case "campaign":case "progress":case "confirm":case "harvest":
   if(file)return launch();
   return runCampaign(k);
 case "pocket":{
   if(file)return launch();
   const record=await api("pocket",{project:current,revision,include_others:$("pocket-all").checked});
   const url=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)+"\n"],{type:"application/json"}));
   const link=document.createElement("a");link.href=url;link.download=current+"-"+short(revision)+".pocket.json";
   document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),60000);
   notice("Notebook prepared. Keep it with the original model.");return;
 }
 case "bake":case "branch":case "carry":case "seal":case "undo":case "verify":
   if(file)return launch();return saved(k);
 case "commandReset":commandDrafts.delete(library.commands[toolIndex].name);updateLibrary();return;
 case "catalog":tab=v;libraryStack=[];toolQ=toolGroup=toolStatus="";toolIndex=-1;render();return;
 case "toolback":{
    const prev=libraryStack.pop();if(!prev)return;
    [tab,toolQ,toolGroup,toolStatus,toolIndex]=prev;render(true);return;
 }
 case "exercise":{
   if(file)return launch();
   const r=await api("exercise",{module:v});
   const ok=r.status==="passed";
   show(ok?"Example passed":"Example result",`<p class="mono">${E(r.test)}</p>
   ${ok?callout("One example ran against the packaged code with its own inputs. Your project was left alone."):callout(E(r.status)+" "+E(r.message),"warn")}
   <p>Measured execution in <code>${E(r.target)}</code> · ${decimal(r.seconds)} s</p>
   ${r.methods.length?`<h3>Functions observed · ${num(r.methods.length)}</h3><pre>${E(r.methods.join("\n"))}</pre>`:""}
   <p class="helper">A passing example covers these inputs. Test the same operation on your model before relying on it.</p>`,btn("cancel","Done","check"),true);
   return;
 }
 case "tool":toolIndex=Number(v);updateLibrary(false);return;
 case "module":{
   const pos=library.modules.findIndex(x=>x.name===v);if(pos<0)throw Error("This module has no library page.");
   libraryStack.push([tab,toolQ,toolGroup,toolStatus,toolIndex]);if(libraryStack.length>48)libraryStack.shift();
   tab="modules";toolQ=toolGroup=toolStatus="";toolIndex=pos;render(true);return;
 }
 }
}
document.addEventListener("click",e=>{
 const node=e.target.closest("[data-action]");if(!node||node.disabled)return;
 const k=node.dataset.action,v=node.dataset.value||"";
 if(k==="pause"){node.disabled=true;node.textContent="Pausing…";api("pause").catch(e=>notice(e.message,true));return;}
 if(working||closed)return;
 if(k==="dismiss"){notice("");return;}
 run(labels[k]||"Opening Workshop",()=>handle(k,v,node),k==="campaign");
});
document.addEventListener("input",e=>{
 const f=e.target;if(f.dataset.save)remember(f.id);
 if(f.id.startsWith("argument-"))return updateCommand();
 if(f.id==="layer-query"){layerQuery=f.value;layerUpdate();}
 if(f.id==="tensor-search"){filter=f.value;$("tensors").innerHTML=tensorList();}
 if(f.id==="search-case"){caseSearch=f.value;$("case-table").innerHTML=caseTable();}
 if(f.id==="forecast-plan"&&$("forecast-detail")){
    $("fc-editor").innerHTML=forecastForm(readForecastDraft());
    invalidateForecast();
 }
 if(f.id.startsWith("fc-")&&f.closest("#fc-editor")){
    writeForecastForm();
    invalidateForecast();
 }
 if(f.id==="tool-query"){toolQ=f.value;toolIndex=-1;updateLibrary(true);}
 if(f.id==="direct-target"){
   const x=data.model.items.find(x=>x.name===f.value);
   $("target-shape").textContent=x?shape(x)+" · "+x.storage:"Select an exact tensor name";
   if(x)$("direct-slice").value=JSON.stringify(x.shape.map(()=>0));
 }
 if(f.id==="study-name"&&$("study-name")){
   const freeze=document.querySelector('[data-action="freezeConfirm"]');
   if(freeze)freeze.disabled=!studyStats?.winner||studied!==val("study-name");
 }
});
document.addEventListener("keydown",e=>{
 if(e.target.id==="weight-start"&&e.key==="Enter"){e.preventDefault();document.querySelector('[data-action="jumpWeight"]')?.click();}
});
document.addEventListener("change",e=>{
 const id=e.target.id,v=e.target.value;
 if(id==="lab-target"||id==="lab-mode"){
   if(id==="lab-mode")labMode=v;else labMatrix=v;
   labIdentity="";render();return;
 }
 if(id==="command-mode"||id==="command-format"||id.startsWith("argument-"))return updateCommand();
 if(id==="test-runtime"){$("test-runtime-options").hidden=!e.target.checked;}
 if(id==="forecast-axis"){
    forecastResult.channel=Number(v);$("forecast-detail").innerHTML=forecastBody(forecastResult);return;
 }
 if(id==="layer-order"){layerOrder=v;layerUpdate();}
 if(id==="project-kind"){$("design-panel").hidden=v!=="weave";$("pocket-panel").hidden=v!=="pocket";}
 if(id==="checkpoint")return run("Reading checkpoint",async()=>{choose(v);await go(page,false);});
 if(id==="against")return run("Comparing weights",async()=>{const before=compareTo;compareTo=v;try{await loadMap(Array.isArray(heat?.rows)?"window":"whole",heat?.start??0);}catch(e){compareTo=before;$("against").value=before;throw e;}$("tensor-detail").innerHTML=tensorDetail();});
 if(id==="measure"){mapType=v;$("swatch").innerHTML=swatches();}
 if(id==="selected-report"&&v)return run("Opening report",async()=>{await loadReport(v);render();});
 if(id==="filter-case"){gradeFilter=v;$("case-table").innerHTML=caseTable();}
 if(id==="tool-group"){toolGroup=v;toolIndex=-1;updateLibrary(true);}
 if(id==="tool-status"){toolStatus=v;toolIndex=-1;updateLibrary(true);}
 if(id==="ungraded"){
   const control=$("export-report"),checked=e.target.checked;
   if(control)control.disabled=checked;
   $("bake-warning").classList.toggle("hide",!checked);
   document.querySelector('button[data-action="bake"]').disabled=revision==="base"||(!control&&!checked);
 }
});

const researchModes=[["inspect","Inspect a matrix"],["compare","Trace a checkpoint change"],["edit","Forecast a direct edit"],
 ["cascade","Trace two connected layers"],["portfolio","Rank edit combinations"],["repair","Repair class margins"],
 ["feedback","Apply local feedback"],["precision","Test mixed precision"],["stream","Measure row streaming"],
 ["split","Rehearse neuron growth"],["graft","Blend a donor matrix"],["distill","Distill teacher scores"]];
let labMode="inspect",labMatrix="",labReport=null,labText="",labIdentity="";
const labScope=()=>JSON.stringify([current,revision,labMode,labMatrix]);
function labDefault(){
 const names=data.model.items.filter(x=>x.shape?.length===2);
 const up=names.find(x=>x.name!==labMatrix&&x.shape[0]===names.find(y=>y.name===labMatrix)?.shape[1]);
 const plan={};
 if(labMode!=="inspect")plan.panel=data.config.kind==="example"?"cases.json":"panel.json";
 if(["repair","feedback","distill"].includes(labMode))plan.practice=data.config.kind==="example"?"train.json":"practice.json";
 if(["cascade","split"].includes(labMode))Object.assign(plan,{input_layer:up?.name||"",activation:"relu"});
 if(["edit","portfolio","cascade"].includes(labMode))plan.edits=[{row:0,column:0,delta:0.01}];
 if(labMode==="cascade")plan.edits.push({layer:"in",row:0,column:0,delta:0.01});
 if(labMode==="compare")plan.against="base";
 if(labMode==="precision")plan.bits=4;
 if(labMode==="stream")plan.cache=8;
 if(labMode==="graft")Object.assign(plan,{donor:"donor.safetensors",donor_tensor:labMatrix,strength:0.1});
 return js(plan);
}
function researchPage(){
 const title=head("Research lab","Preview a change on the selected checkpoint. Inspect the decisions it moves before creating a revision.");
 if(isArchive())return title+panel("Choose a tensor project","Structural archives use Live Surgery for growth and graph edits.");
 const names=data.model.items.filter(x=>x.shape?.length===2);
 if(!names.length)return title+panel("No matrix here","Open a model containing at least one two-dimensional tensor.");
 if(!names.some(x=>x.name===labMatrix))labMatrix=names.find(x=>x.name===target)?.name||names[0].name;
 if(labIdentity!==labScope()){labReport=null;labIdentity=labScope();labText=labDefault();}
 const hint={inspect:"Measure density, empty rows and scale without a panel.",compare:"Compare this projection with the original or another revision using the same inputs.",
 edit:"Add one or more coordinate changes. Rows are outputs, columns are inputs.",cascade:"Trace both matrices separately and together. Choose relu, gelu or silu.",
 portfolio:"Add a belief probability vector per case. Explore all combinations of up to eight edits. Staging uses all listed edits.",
 repair:"Fit on practice rows. Keep evaluation data independent. Accepted alternatives count as correct.",
 feedback:"Practice rows need previous, chosen and vote (−1, 0 or 1). Each call starts fresh.",
 precision:"Use 4 or 125 for a 1.25-bit simulation. The stored matrix retains its original file format.",
 stream:"Read active rows of a temporary FP32 projection. Cache is the page budget.",
 split:"Split active channels across a wider copy and replay scores without changing the project.",
 graft:"Provide a donor model file in Inputs with a matching tensor shape.",
 distill:"Practice rows need teacher logits. Evaluation rows remain separate."}[labMode];
 const plan=panel("Experiment",`<div class="labgrid">${field("lab-mode",researchModes,labMode,"Method")}${field("lab-target",names.map(x=>[x.name,x.name+" · "+x.shape.join(" × ")]),labMatrix,"Output matrix")}</div>
 <p>${E(hint)}</p><div class="field"><label for="lab-plan">Settings · JSON</label><textarea rows="9" id="lab-plan" spellcheck="false">${E(labText)}</textarea></div>
 <div class="actions">${btn("lab-preview","Run preview","play")}${btn("lab-reset","Reset settings","","alt")}</div>`);
 const r=labReport,e=r?.evaluation;
 let result="";
 if(r){
   const cards=e?[["Gains",e.gains,"Newly correct"],["Losses",e.losses,"Previously correct"],["Retained",e.retained,"Still accepted"],["Graded",e.graded+" / "+e.n,"Panel rows"]]:
   [["Density",num(r.density*100)+"%","Nonzero weights"],["Empty rows",num(r.zero_rows)],["RMS",decimal(r.rms)],["Peak",decimal(r.max_abs)]];
   const rows=(e?.cases||[]).slice(0,120).map(x=>`<tr><td>${E(x.id)}</td><td>${x.before} → ${x.after}</td><td>${E(x.outcome)}</td><td>${E(x.contributions?.map(c=>c.channel).join(", ")||em)}</td></tr>`).join("");
   result=stat(cards)+panel("Review",`${r.reasons?.map(x=>`<p>${E(x)}</p>`).join("")||""}
    ${rows?`<div class="labscroll"><table><thead><tr><th>Case</th><th>Class</th><th>Outcome</th><th>Leading channels</th></tr></thead><tbody>${rows}</tbody></table></div>`:""}
    ${r.reasons?.length===0?btn("lab-stage","Stage as a new revision","surgery"):""}
    <details><summary>Complete result</summary><pre class="labraw">${E(js(r))}</pre></details>`);
 }
 return title+`<div class="stack labbody">${plan}${result}<details class="panel pad"><summary>Search the included surgery tools</summary>
 ${input("lab-query","Name or purpose","trace")}${btn("lab-catalog","Search local files","","alt")}
 <div id="lab-matches"></div></details><details class="panel pad"><summary>How to use your own data</summary>
 <p>Put panel.json in the Inputs folder. Each row needs features entering the chosen layer. Supply accepted class numbers to measure gains and losses. To include a bias vector, add its name in the bias field. Optional transpose reverses matrix orientation.</p>
 <pre class="labraw">${E(js({cases:[{id:"example",input:[0.6,0.2],accept:[0,1]}]}))}</pre>
 <p>For language models, use the capture command in the portable guide. Projections use frozen features. Always evaluate the complete model independently before export.</p></details></div>`;
}
async function executeLab(stage){
 const text=$("lab-plan").value;
 if(stage&&(!labReport||text!==labText||labIdentity!==labScope()))throw Error("Settings changed. Preview again.");
 labText=text;
 const plan=JSON.parse(text);
 if(!plan||Array.isArray(plan)||typeof plan!=="object")throw Error("Use a settings object.");
 plan.mode=labMode;plan.target=labMatrix;
 const result=await api("research210",{plan,...(stage?{receipt:labReport.receipt}:{})});
 if(stage){labIdentity="";await loadProject(current,result.revision);return;}
 labReport=result;render();document.querySelector(".stats")?.scrollIntoView({block:"nearest"});
}


async function searchLab(){
 const rows=await api("catalog210",{query:$("lab-query").value});
 $("lab-matches").innerHTML=rows.map(item=>"<p><code>"+E(item.path)+"</code><br>"+E(item.summary)+"</p>").join("")||"<p>No matches.</p>";
}

async function start(){
 try {if(!file&&!drive&&!(await applicationAgreement()))return;inv=await api("inventory");if(file&&document.body.dataset.start==="library")page="library";render();}
 catch(e){
   $("rail").style.display="none";$("page").style.marginLeft="0";$("top").style.display="none";
   if(drive){el.innerHTML=`<div class="panel noserver stack"><h2>Could not start offline Workshop</h2><p>${E(e.message)}</p><p>Use a current browser that supports WebAssembly and local workers, or open the desktop edition.</p></div>`;return;}
   el.innerHTML=`<div class="panel noserver stack"><h2>Open a local Workshop session</h2><p>${E(e.message)}</p>${btn("launch","Launch instructions","play")}</div>`;
 }
}
if(drive){
  drive.attach({btn,link,show,panel,callout,pad,tag,table,notice,close,refresh:async resumed=>{
     inv=await api("inventory");
     if(resumed){current="";report=null;data=null;revision="base";drafts.clear();page="projects";}
     render(true);
  }});
  modal.addEventListener("cancel",()=>drive.release());
}
start();
})();
