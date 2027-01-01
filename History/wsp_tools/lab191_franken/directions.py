"""Verify a search journal and make an offline map of real weight changes, score movements and the first loss for every example."""

import json, sys, math, collections
from pathlib import Path
from pilot import journal, sha, immutable
import torch
from safetensors.torch import load_file


def padded(z, k):
    a = z.T if k == "down_proj.weight" else z
    a = a.float().reshape(4, -1, *a.shape[1:])
    out = a.new_zeros((4, 256, *a.shape[2:]))
    out[:, : a.shape[1]] = a
    return out


def map_run(run, out):
    rows = journal(run)
    if not rows or out.exists():
        raise ValueError("need a nonempty run and new output")
    accepted = []
    records = []
    losses = {}
    moves = []
    last = {}
    for row in rows:
        p = row["params"]
        v = row["verdict"]
        sc = row["scores"]
        scores = [
            sc["sight"]["correct"],
            sc["hearing"]["correct"],
            round(sc["drawing"]["snr"], 3),
            round(sc["speech"]["snr"], 3),
        ]
        r = dict(
            step=row["step"],
            parent=row["parent"],
            params=p,
            scores=scores,
            loss=v["losses"],
            gain=v["gains"],
            reasons=v["reasons"],
            saved="checkpoint" in row,
        )
        for case in r["loss"]:
            losses.setdefault(case, []).append(row["step"])
        records.append(r)
        if not r["saved"]:
            continue
        accepted.append(row["step"])
        m = {}
        weights = load_file(run / row["checkpoint"]["file"])
        for k, z in weights.items():
            a = padded(z, k)
            prev = last.get(k, torch.zeros_like(a))
            m[k] = [
                dict(
                    norm=float(q.norm()),
                    change=float((q - u).norm()),
                    cosine=float(
                        torch.nn.functional.cosine_similarity(
                            q.flatten(), u.flatten(), dim=0
                        )
                    )
                    if last.get(k) is not None
                    else None,
                )
                for q, u in zip(a, prev)
            ]
            last[k] = a
        moves.append(dict(step=row["step"], tensors=m))
    effects = {}
    for key in ("ridge", "sharp", "interaction", "amp", "width"):
        pairs = []
        for r in records:
            if r["parent"] is None:
                continue
            parent = records[r["parent"]]
            changes = [k for k in r["params"] if r["params"][k] != parent["params"][k]]
            if changes != [key]:
                continue
            pairs.append(
                dict(
                    step=r["step"],
                    parent=parent["step"],
                    scale=r["params"][key] / parent["params"][key],
                    effect=[
                        round(a - b, 4) for a, b in zip(r["scores"], parent["scores"])
                    ],
                    lost=r["loss"],
                )
            )
        effects[key] = pairs
    data = dict(
        head=sha(run / f"step-{rows[-1]['step']:07}.json"),
        accepted=accepted,
        losses=losses,
        moves=moves,
        effects=effects,
        records=records,
    )
    out.mkdir(parents=True)
    immutable(out / "directions.json", data)
    html = PAGE.replace(
        "DATAHERE", json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    )
    (out / "directions.html").write_text(html, encoding="utf8")
    print(
        "steps",
        len(rows),
        "accepted",
        accepted,
        "one-variable comparisons",
        {k: len(x) for k, x in effects.items()},
    )


PAGE = """<!doctype html><meta charset=utf-8><title>Weight directions</title>
<style>body{background:#101923;color:#dfedf9;font:15px system-ui;margin:4vw;max-width:1220px}h1{font-weight:540;font-size:36px;margin-bottom:6px}small,p{color:#aac1d4}input,select,button{padding:8px;background:#233345;color:inherit;border:1px solid #61788c;border-radius:5px}table{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #2b3e50;padding:8px}th{font-weight:500;color:#91aeca;position:sticky;top:0;background:#101923}tr:hover{background:#24374a;cursor:pointer}.win{color:#63edc2}pre{font:13px monospace;max-height:270px;overflow:auto;white-space:pre-wrap;color:#96dbff}main{display:grid;grid-template-columns:2fr 1fr;gap:2em}#list{overflow:auto;max-height:540px}canvas{width:100%;height:180px}aside{min-width:0}@media(max-width:840px){main{display:block}}</style>
<h1>Weight directions</h1><p id=info></p><canvas id=plot width=1100 height=180></canvas>
<p>Each dot is one validation trial. Height shows the number of correct recognition cases. Green marks saved weights. Orange marks a lost case. Grey marks other proposals.</p>
<input id=q placeholder="Find a case, step or reason" size=30> <select id=sel><option>All trials</option><option>Saved</option><option>Lost a case</option><option>Controls</option></select> <button id=reset>Show latest checkpoint</button>
<main><section><p>Image and audio columns count correct answers out of 80 and 60. The last two columns show reconstruction SNR in dB. Voice measures familiar clips.</p><div id=list><table><thead><tr><th>Step</th><th>Parent</th><th>Image</th><th>Audio</th><th>Draw</th><th>Voice</th><th>Lost</th></tr></thead><tbody id=grid></tbody></table></div></section><aside><h3 id=title>Trial</h3><pre id=detail></pre><h3>Weight movement</h3><p>For saved steps, compare each bank with its accepted parent. Select a tensor to view the norm of the change and cosine similarity.</p><select id=field></select><pre id=move></pre></aside></main>
<script>
const d=DATAHERE, el=id=>document.getElementById(id),rows=d.records,latest=d.accepted.at(-1)??0,ctx=el('plot').getContext('2d');
el('info').textContent=rows.length+' trials    /    '+d.accepted.length+' checkpoints    /    '+Object.values(d.effects).flat().length+' single-parameter comparisons';
let low=Math.min(...rows.map(r=>r.scores[0]+r.scores[1]))-1,selected=latest;
for(let r of rows){ctx.fillStyle=r.saved?'#63edc2':r.loss.length?'#f6ad6a':'#607487';ctx.beginPath();ctx.arc(10+1080*r.step/rows.length,168-155*(r.scores[0]+r.scores[1]-low)/(141-low),r.saved?5:2.2,0,7);ctx.fill()}
for(let k of Object.keys(d.moves[0]?.tensors||{}))el('field').add(new Option(k,k));
function show(i){selected=i;let r=rows[i];el('title').textContent='Trial '+i+(r.saved?'   /   saved':'');el('detail').textContent=JSON.stringify(r,null,2);let a=d.moves.find(m=>m.step===i)?.tensors[el('field').value];el('move').textContent=a?a.map((v,k)=>['Sight  ','Hearing','Drawing','Speech '][k]+'   Δ '+v.change.toFixed(3)+'    cos '+(v.cosine?.toFixed(4)??'—')).join('\\n'):'No checkpoint written for this proposal.'}
function fill(){let t=el('grid');t.replaceChildren();for(let r of rows){let q=el('q').value.toLowerCase();if(![true,r.saved,r.loss.length,r.params.control!='donor'][el('sel').selectedIndex]||![r.step,...r.loss,...r.gain,...r.reasons,r.params.control].join(' ').toLowerCase().includes(q))continue;let tr=t.insertRow();for(let v of [r.step,r.parent??'—',...r.scores,r.loss.length])tr.insertCell().textContent=v;if(r.saved)tr.className='win';tr.onclick=()=>show(r.step)}}
el('q').oninput=el('sel').onchange=fill;el('reset').onclick=()=>{el('q').value='';el('sel').selectedIndex=0;fill();show(latest)};el('field').onchange=()=>show(selected);fill();show(latest)
</script>"""
if __name__ == "__main__":
    map_run(*(Path(k) for k in sys.argv[1:]))
