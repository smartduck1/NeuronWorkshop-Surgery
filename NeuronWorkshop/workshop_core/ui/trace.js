"use strict";
globalThis.WorkshopTrace=(()=>{
 const esc=v=>String(v??"").replace(/[<>"'&]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
 const count=v=>Number(v).toLocaleString("en-US");
 const val=x=>typeof x==="number"?Number(x.toPrecision(5)).toString():"—";
 const smallKey=r=>r==="base"?"Base":String(r).slice(0,10);
 const stamp=i=>i?"Step "+i:"Base";
 const short=v=>{const t=typeof v==="string"?v:JSON.stringify(v);return t.length>2048?t.slice(0,2048)+"…":t;};
 const style=x=>["loss","review","gain","recovered","mixed","incorrect","correct","incomplete","rewrite","held"].includes(x)?x:"neutral";
 const mark=x=>`<span class="tr-mark tr-${style(x)}">${esc(x)}</span>`;
 const table=(head,body)=>`<div class="tr-scroll"><table><thead><tr>${head.map(h=>`<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${body.map(row=>`<tr>${row.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
 function fork(r){
   if(r.first_difference==null)return r.unit?"Unchanged":"—";
   const at=esc(r.unit)+" "+count(r.first_difference);
   const point=p=>esc(short(p.piece))+(p.lead!=null?" · lead "+val(p.lead):"");
   return at+(r.left&&r.right&&r.unit==="token"?`<small>${point(r.left)} → ${point(r.right)}</small>`:"")+(r.rewrite?"<small>Accepted rewrite</small>":"");
 }
 function passGrid(data,s){
   const titles=["Batch","Repeat","Grade","First difference","First changed layer"];
   if(data.included_answers)titles.push("Output");
   return table(titles,s.passes.map(r=>{
     const grade=r.ok===null?"incomplete":r.ok?"correct":"incorrect";
     const l=r.first_changed_layer;
     const layer=l?`${esc(l.layer)}<small>Peak Δ ${val(l.max_abs)} · index ${count(l.peak_index)}</small>`:
                  r.incomparable_traces?"Different traces":r.observed_layers?"Unchanged":"—";
     const row=[count(r.batch),count(r.repeat+1),mark(grade)+(r.error!=null?`<small>Error ${val(r.error)}</small>`:"")+(r.failed_checks?.length?`<small>Failed checks ${esc(r.failed_checks.join(", "))}</small>`:""),fork(r),layer];
     if(data.included_answers)row.push(`<code>${esc(short(r.answer))}</code>`);
     return row;
   }));
 }
 function detail(data,q){
   const highlight=q.episodes.at(-1)?.first??q.steps.length-1;
   const timeline=q.steps.map(s=>`<div class="tr-step ${s.blocked?"tr-bad":s.status==="correct"?"tr-good":""}"><small>${stamp(s.step)}</small><b>${s.correct} / ${data.passes}</b><span>${esc(s.event||s.status)}</span></div>`).join("");
   const events=q.episodes.map(x=>`<p class="tr-alert"><b>${stamp(x.first)}</b> · ${esc(x.causes.join(", "))} · ${x.recovered==null?"still blocked":"recovered at "+stamp(x.recovered)}${x.last_clear==null?"":" · last clear at "+stamp(x.last_clear)}</p>`).join("");
   const list=q.steps.map(s=>{
     const node=data.nodes[s.step];
     const changes=node.changes.length?`<details class="tr-edits"><summary>Edited tensors or file changes (${count(node.changes.length)})</summary>${table(["Target","Operation","Changed","Max |Δ|","Collateral"],node.changes.map(c=>[esc(c.name),esc(c.operations.join(", ")),c.changed==null?"—":count(c.changed),val(c.peak),c.collateral==null?"—":count(c.collateral)]))}</details>`:"";
     return `<details class="tr-card" ${highlight===s.step?"open":""}><summary><span>${stamp(s.step)} · ${esc(node.label)} <small>${esc(smallKey(s.revision))}</small></span>${mark(s.status)}<b>${s.correct} / ${data.passes}</b></summary>
       <div class="tr-content">${s.event?`<b>${esc(s.event)}</b>`:""}${s.quality?`<p>Worst error ${val(s.quality.worst)}${s.quality.blocked?" · drift limit exceeded":""}</p>`:""}
       ${s.failed_checks.length?`<p>Previously passed or protected checks now failing · ${esc(s.failed_checks.join(", "))}</p>`:""}
       ${changes}${passGrid(data,s)}</div></details>`;
   }).join("");
   return `<div class="tr-head"><b>${esc(q.group)} · ${esc(q.grade)}</b>${mark(q.outcome)}${q.review&&q.outcome!=="review"?mark("review"):""}</div>
     ${data.included_answers?`<pre>${esc(short(q.input))}</pre>`:""}
     <div class="tr-steps">${timeline}</div>${events}
     <p class="tr-note">Each row compares the same batch and repeat with the prior checkpoint. Positions start at zero. A changed layer identifies where a difference was observed. Test interventions before inferring its cause.</p>
     ${list}
     <p class="tr-note">JSON bytes locate differences in a serialized answer when the runtime supplied no tokens.${data.included_answers?" Text excerpts stop at 2,048 characters.":" Prompts, outputs and token text are omitted."}</p>`;
 }
 function start(){
   const $=k=>document.getElementById(k);
   const data=JSON.parse($("trace-data").textContent);
   const order=["loss","review","recovered","gain","rewrite","unresolved","held"];
   const items=[...data.cases].sort((a,b)=>order.indexOf(a.outcome)-order.indexOf(b.outcome));
   const phrase=data.eligible?"Eligible on this panel":data.passed?"Checks passed · "+data.split:"Promotion blocked";
   $("trace-view").innerHTML=`<div class="tr-brand">Neuron Workshop &nbsp; / &nbsp; Live Surgery</div>
      <header><div><h1>Branch history</h1><span>${count(items.length)} of ${count(data.total_questions)} questions · ${count(data.nodes.length)} checkpoints · ${count(data.passes)} passes each</span></div>${mark(phrase)}</header>
      <div class="tr-layout"><aside><h2>Find a question</h2>
      <input id="tr-find" type="search" aria-label="Search questions" placeholder="Search IDs and groups">
      <select id="tr-kind" aria-label="Filter verdict"><option value="">All outcomes</option>${order.filter(k=>data.counts[k]).map(k=>`<option value="${k}">${k} · ${count(data.counts[k])}</option>`).join("")}</select>
      <div id="tr-list"></div><div id="tr-nav"></div></aside>
      <article><h2 id="tr-selected"></h2><div id="tr-body"></div></article></div>
      <footer>Regraded locally · Evidence <code>${esc(data.evidence_id)}</code></footer>`;
   let page=0,filtered=[];
   function render(i){
     const pick=filtered[i];
     $("tr-selected").textContent=pick?.id||"No matching questions";
     $("tr-body").innerHTML=pick?detail(data,pick):"";
     $("tr-list").innerHTML=filtered.slice(page,page+80).map((q,j)=>`<button data-case="${page+j}" aria-pressed="${page+j===i}"><span>${esc(q.id)}</span>${mark(q.outcome)}</button>`).join("");
     $("tr-nav").innerHTML=filtered.length>80?`<button data-shift="-80" ${page?"":"disabled"}>Previous</button> ${page+1}–${Math.min(page+80,filtered.length)} <button data-shift="80" ${page+80>=filtered.length?"disabled":""}>Next</button>`:"";
   }
   function filter(){
     const text=$("tr-find").value.trim().toLowerCase(),kind=$("tr-kind").value;
     filtered=items.filter(q=>(!kind||q.outcome===kind)&&(!text||(q.id+" "+q.group).toLowerCase().includes(text)));
     page=0;render(0);
   }
   $("tr-find").oninput=$("tr-kind").onchange=filter;
   $("tr-list").onclick=e=>{const b=e.target.closest("button");if(b)render(Number(b.dataset.case));};
   $("tr-nav").onclick=e=>{const b=e.target.closest("button");if(b&&!b.disabled){page+=Number(b.dataset.shift);render(page);}};
   filter();
 }
 return {detail,start};
})();
