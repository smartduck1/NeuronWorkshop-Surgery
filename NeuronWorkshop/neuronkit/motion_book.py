"""Offline paired motion inspector for recorded interventions.

This writer performs no model computation. Frames, probes and control
labels come from the caller. Rendered pixels are recoverable in the HTML.
Keep private records local and use aggregate counts for external reports.
"""

from __future__ import annotations
from pathlib import Path
import base64
import hashlib
import math
import torch
from .gallery import _png, _pack, _text, _array
from .object_store import require


class MotionBook:
    """Compare two reversed examples sharing one present frame.

    Supply calibrated locations in reading order (0, 1, 2, 3). Use -1
    for a missing response. No language outputs are inferred or generated
    by this tool. The observed data and condition descriptions are local.
    """

    def __init__(self, conditions, note, *, max_bytes=128 * 1024**2):
        require(
            type(conditions) is dict
            and 0 < len(conditions) <= 20
            and all(
                _text(k)
                and isinstance(row, (tuple, list))
                and len(row) == 2
                and all(_text(s) for s in row)
                for k, row in conditions.items()
            )
            and _text(note)
            and type(max_bytes) is int
            and max_bytes > 0,
            "invalid motion book",
        )
        self.note = note
        self.conditions = tuple((key, tuple(row)) for key, row in conditions.items())
        self.files = []
        self.byhash = {}
        self.records = []
        self.limit = max_bytes
        self.used = 0

    def _image(self, x):
        stream = _png(x)
        digest = hashlib.sha256(stream).digest()
        if digest not in self.byhash:
            data = base64.b64encode(stream).decode("ascii")
            require(self.used + len(data) <= self.limit, "motion archive too large")
            self.used += len(data)
            self.byhash[digest] = len(self.files)
            self.files.append(data)
        return self.byhash[digest]

    @torch.no_grad()
    def pair(self, panel, label, past, present, future, locations, trials):
        """Add one pair. All tensors [2,1 or 3,H,W] on CPU.

        trials maps each condition to (frames, location IDs, probes).
        Probes are finite nonnegative pairs of measured magnitudes
        per name, ordered like the two frames. Only predicted frames
        may be outside [0,1]. Shorter axes may have different lengths.
        """

        def batch(x):
            return (
                isinstance(x, torch.Tensor)
                and x.ndim == 4
                and x.device.type == "cpu"
                and len(x) == 2
                and (x.numel() <= 3 * 2 * 1024**2)
                and all(_array(t) for t in x)
            )

        def duo(v, l):
            return (
                isinstance(v, (list, tuple))
                and len(v) == 2
                and all(type(z) is int and l <= z < 4 for z in v)
            )

        require(
            _text(panel)
            and _text(label)
            and duo(locations, 0)
            and locations[0] != locations[1]
            and all(
                batch(q) and bool((q >= 0.0).all() and (q <= 1.0).all())
                for q in (past, present, future)
            )
            and past.shape == present.shape == future.shape
            and torch.equal(present[0], present[1])
            and torch.equal(past, future.flip(0))
            and not torch.equal(past[0], past[1]),
            "need two different reversed trials and equal present frames",
        )
        keys = [k for k, _ in self.conditions]
        require(
            isinstance(trials, dict) and set(trials) == set(keys), "missing or unknown intervention"
        )
        for k in keys:
            row = trials[k]
            require(
                isinstance(row, (list, tuple))
                and len(row) == 3
                and batch(row[0])
                and row[0].shape == future.shape
                and duo(row[1], -1)
                and type(row[2]) is dict
                and len(row[2]) <= 20,
                "malformed motion trial",
            )
            for name, items in row[2].items():
                require(
                    _text(name)
                    and isinstance(items, (list, tuple))
                    and len(items) == 2
                    and all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in items),
                    "invalid activity",
                )

        def error(x):
            y = (x.double() - future.double()).square().flatten(1).mean(1).sqrt()
            require(bool(torch.isfinite(y).all()), "pixel error overflow")
            return y.tolist()

        lengths = (len(self.files), self.used)
        try:
            refs = [self._image(t) for t in past]
            center = self._image(present[0])
            runs = []
            for k in keys:
                z, p, links = trials[k]
                runs.append(
                    dict(
                        images=[self._image(t) for t in z],
                        position=list(p),
                        rmse=error(z),
                        probes=[[a, list(v)] for a, v in links.items()],
                    )
                )
            record = dict(
                panel=panel,
                label=label,
                past=refs,
                now=center,
                location=list(locations),
                shape=list(present.shape[2:]),
                still=error(present),
                runs=runs,
            )
            cost = len(_pack(record))
            require(self.used + cost <= self.limit, "too much evidence")
        except BaseException:
            while len(self.files) > lengths[0]:
                self.files.pop()
                self.byhash.popitem()
            self.used = lengths[1]
            raise
        self.used += cost
        self.records.append(record)
        return len(self.records)

    def document(self):
        require(self.records, "empty motion evidence")
        data = _pack(
            dict(
                note=self.note,
                conditions=[info for k, info in self.conditions],
                items=self.records,
                images=self.files,
            )
        )
        page = _PAGE.replace("/*APP_RECORDS*/", data)
        require(len(page.encode("utf8")) <= self.limit, "page exceeds budget")
        return page

    def write(self, file):
        """Create one local file with embedded images and no network dependencies."""
        data = self.document()
        with Path(file).open("x", encoding="utf8", newline="\n") as stream:
            stream.write(data)
        return dict(
            pairs=len(self.records),
            images=len(self.files),
            sha256=hashlib.sha256(data.encode()).hexdigest(),
        )


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Two futures · Motion study</title>
<style>
*{box-sizing:border-box}
:root{--bg:#f4f4f0;--ink:#152c30;--light:#536a6c;--line:#cfd9d6;--deep:#12393b;--mint:#91e6c0;--paper:#fff;--teal:#006b59;--rust:#9f4217;--mono:ui-monospace,Consolas,monospace}
body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.45 "Segoe UI",system-ui,sans-serif}
main,.inner{width:min(1160px,calc(100% - 72px));margin:auto}
nav{background:var(--deep);color:white}
.inner,.logo,.top,.row,.controls,.switch,.stats,.stat,.kpi,.guide,.foot,.label,.asideTitle,.modalTop{display:flex;align-items:center}
.inner{height:49px;justify-content:space-between}
.logo{gap:13px;font-weight:650;letter-spacing:.3px}
.logo svg{width:37px}
.caps,.eyebrow,.label,.smallHead{font:600 11px/1.4 var(--mono);letter-spacing:1.3px;text-transform:uppercase}
.code{color:#b8d9d0;border-left:1px solid #618785;padding-left:15px;letter-spacing:1.9px}
.caps{color:#c0ded4}
.caps:before{content:'';display:inline-block;width:7px;height:7px;background:var(--mint);border-radius:50%;margin:1px 9px 1px 0}
.top{justify-content:space-between;gap:24px;padding:24px 0 18px}
h1{font:500 clamp(31px,3.3vw,48px)/1.07 Georgia,serif;letter-spacing:-1.45px;margin:0 0 9px}
h1 em{color:var(--teal);font-weight:normal}
p{margin:0}
.intro p{max-width:567px;font-size:15px;color:var(--light)}
.stats{gap:24px}
.stat{align-items:flex-start;flex-direction:column;border-left:1px solid #c2cfca;padding:2px 3px 3px 22px;gap:3px}
.stat span{color:var(--light);font-weight:500;font-size:13px;white-space:nowrap}
.stat b{font-size:30px;letter-spacing:-1px;font-weight:600;line-height:1.3;font-variant-numeric:tabular-nums}
.stat i{font:500 13px var(--mono);letter-spacing:0;color:var(--light)}
.stat strong{font-weight:600;color:var(--teal)}
.shell{background:white;border:1px solid var(--line);border-radius:16px;overflow:hidden;box-shadow:0 4px 22px #17393806}
button,select,input{font:inherit;color:inherit;accent-color:#008568}
button,select{cursor:pointer;border:1px solid var(--line);border-radius:7px;background:white;padding:7px 11px;font-size:14px}
button:hover,select:hover{background:#ebf3ef}
button:focus-visible,select:focus-visible,a:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #bf6400;outline-offset:3px}
.controls{gap:10px;flex-wrap:wrap;justify-content:space-between;padding:12px 19px;border-bottom:1px solid var(--line)}
.row{gap:10px}
.row select{padding:7px 8px}
.switch{gap:4px;flex-wrap:wrap}
.switch button{border:0;font-size:13px;padding:8px 10px;font-weight:570}
.switch button[aria-pressed=true]{background:var(--deep);color:white}
.guide{padding:12px 23px;background:#ecf7f1;gap:11px;font-size:14px;color:#1c554c;min-height:46px}
.guide svg{flex-shrink:0}
.stage{display:grid;grid-template-columns:minmax(0,1fr) 271px;position:relative}
#examples{padding:14px 24px 9px;display:grid;grid-template-columns:26px repeat(4,minmax(0,1fr));column-gap:13px;row-gap:9px;align-items:center}
.label{color:var(--light);gap:7px;font-size:11px;letter-spacing:1.15px}
.label span{font:12px var(--mono);letter-spacing:0}
.label.estimate{color:var(--teal)}
.frame{display:block;width:100%;padding:0;position:relative;overflow:hidden;aspect-ratio:var(--aspect,1);border-radius:7px;background:#e9eeec;border:0}
.frame img{display:block;width:100%;height:100%}
.frame .zoom{text-align:center;position:absolute;color:white;background:#12393bd6;border-radius:20px;right:6px;bottom:6px;width:26px;font:18px/26px var(--mono);opacity:0}
.frame:hover .zoom,.frame:focus-visible .zoom{opacity:1}
.predict{outline:2px solid #139575;outline-offset:2px}
#examples .mark{background:#eaf0ed;color:#345755;line-height:25px;border-radius:50%;text-align:center;font-family:var(--mono);font-size:13px}
#examples .same{position:absolute;top:7px;left:7px;line-height:1.4;font-weight:600;font-size:10px;padding:2px 7px;background:#ffffffde;color:#193d3d;border-radius:4px}
#examples .bottom{grid-column:2/6;font-size:12px;color:var(--light);text-align:center}
aside{border-left:1px solid var(--line);padding:16px 20px 17px;background:#fcfdfa}
.asideTitle{justify-content:space-between;margin:0 0 13px}
h2{font-size:16px;letter-spacing:-.3px;margin:0}
.badge{font-size:12px;background:#dbf5e7;color:#135943;border-radius:5px;padding:4px 8px}
.badge.miss{background:#fce8db;color:#813612}
.badge.none{background:#eaece9;color:#495852}
.kpi{margin:0 0 14px;gap:13px}
.compass{display:grid;grid-template-columns:repeat(2,1fr);gap:3px;aspect-ratio:1;width:52px;flex-shrink:0;position:relative}
.compass div{background:#e1eae7;border-radius:3px;display:grid;place-items:center}
.compass .pred{background:#0f7e68}
.compass .true:before{content:'';width:8px;height:8px;border-radius:100%;background:var(--deep)}
.compass .true.pred:before{background:white}
.result{flex:1;min-width:0}
.result b{font-size:15px;font-weight:610;display:block;margin-bottom:4px}
.result span{font-size:12px;color:var(--light)}
h3{margin:10px 0 7px;font-size:13px;font-weight:600}
.meter{padding:10px 0;border-block:1px solid #dde5e0}
.meter p{display:flex;justify-content:space-between;font-size:13px}
.meter b{font:14px/1.4 var(--mono)}
.track{height:7px;border-radius:3px;background:#e9eeeb;margin:5px 0 10px;overflow:hidden}
.track:last-child{margin-bottom:3px}
.bar{height:100%;background:#158571}
.bar.raw{background:#a6b9b7}
.mini{font-size:12px;color:var(--light)}
.bar.bad{background:#cc6b2f}
table{border-collapse:collapse;font-size:12px;width:100%;table-layout:fixed}
td,th{text-align:right;font:12px/1.6 var(--mono);color:var(--deep)}
td:first-child,th:first-child{width:55%;text-align:left;font:12px/1.5 "Segoe UI",sans-serif;color:var(--light);word-wrap:break-word}
.foot{padding:12px 21px;border-top:1px solid var(--line);justify-content:space-between;gap:18px}
.foot>div{gap:7px}
.foot button{height:33px;min-width:33px;padding:0 10px}
#slider{flex:1;min-width:60px;cursor:pointer}
#number{width:54px;text-align:right;border-radius:5px;border:1px solid var(--line);font-family:var(--mono);font-size:14px;padding:4px 0}
#of{font:13px var(--mono);white-space:nowrap}
#description{font-size:13px;font-weight:550}
#subset{font-size:13px;color:var(--teal)}
#mix{font-size:13px}
main>details{margin:14px 0 28px;border-bottom:1px solid var(--line);color:var(--light)}
summary{cursor:pointer;color:var(--deep);font-weight:600;font-size:14px;padding:4px 0 12px;list-style-position:inside}
details p{max-width:960px;font-size:14px;margin:0 0 12px}
dialog{width:min(85vw,650px);max-height:92vh;background:var(--paper);color:var(--ink);border:1px solid var(--line);border-radius:15px;padding:17px}
dialog::backdrop{background:#0e2329aa}
.modalTop{justify-content:space-between;margin-bottom:12px}
dialog img{display:block;width:100%;max-height:72vh;object-fit:contain;image-rendering:pixelated}
dialog p{font-size:13px;color:var(--light);margin-top:8px}

@media(max-width:1110px){
main,.inner{width:calc(100% - 40px)}.top{gap:24px}.stats{gap:12px}.stat{padding-left:12px}.stat b{font-size:25px}
.stage{grid-template-columns:minmax(0,1fr) 238px}aside{padding:14px}.label{font-size:10px;letter-spacing:.5px}
#examples{padding:10px 15px;column-gap:10px;row-gap:7px;grid-template-columns:22px repeat(4,minmax(0,1fr))}
#examples .mark{line-height:22px} .controls{gap:8px}
}
@media(max-width:930px){
.top{align-items:flex-start;flex-direction:column;gap:12px;padding-top:17px}.intro p{max-width:none}
.stats{width:100%;gap:26px}.stat{flex-direction:row;gap:10px;align-items:center}.stat:first-child{border:0;padding:0}.stat b{font-size:23px}
.stage{display:block}.controls{flex-direction:column;align-items:start}.switch{order:2}
aside{border:0;border-top:1px solid var(--line);display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px}
.meter{padding:0 14px;border:0;border-inline:1px solid var(--line)}
#labels,#bars,#trace{align-self:start}.kpi{margin-bottom:9px}
#trace h3,#bars h3{margin-top:0}.compass{width:44px}
#description{max-width:183px}.foot{gap:10px;flex-wrap:wrap}
}
@media(max-width:670px){
main,.inner{width:calc(100% - 20px)}.inner{height:43px}.logo{gap:7px;font-size:14px}.logo svg{width:27px}
.code{padding-left:7px;letter-spacing:1px}.caps{font-size:10px}
.top{gap:10px}.stats{gap:9px;justify-content:space-between}.stat{padding:0 0 0 11px;flex-direction:column;align-items:flex-start;gap:0}
.stat span{font-size:12px}.stat b{font-size:22px}.stat i{font-size:12px}
.controls{padding:9px}.controls .row{flex-wrap:wrap;gap:6px}.row select{font-size:13px;padding:6px 3px}
.switch button{padding:7px;font-size:13px}.switch{gap:1px}.guide{font-size:13px;padding:9px 10px}
#examples{padding:14px 9px;grid-template-columns:16px repeat(4,minmax(0,1fr));gap:7px}
.label{font-size:10px;letter-spacing:.2px}.label span,#examples .same{display:none}
#examples .mark{font-size:11px;line-height:16px}#examples .bottom{font-size:11px;text-align:left}
.predict{outline-width:1px;outline-offset:1px}
aside{grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:11px;padding:13px}
#labels{grid-column:1/-1;display:grid;grid-template-columns:1fr 1fr;gap:7px}.asideTitle,#labels .mini{grid-column:1/-1}
.asideTitle,.kpi{margin:0}.compass{width:34px}
.kpi{gap:7px}.result b{font-size:14px}.result span{font-size:11px}.meter{border:0;padding:0}
td:first-child,th:first-child{width:48%;font-size:11px}td,th{font-size:10px}
.foot{padding:10px 12px}#slider{order:4;flex-basis:100%}#description{flex-basis:100%;max-width:none;order:5}#mix{padding:0 6px}
h1{font-size:clamp(25px,7.5vw,33px)}.intro p{font-size:14px}
}
@media(max-width:420px){
.code{display:none}.logo{white-space:nowrap}.meter p{gap:2px;align-items:baseline;flex-wrap:wrap}
.meter b{font-size:12px}#examples{gap:6px}#examples .label{letter-spacing:0;font-size:9px}
}
.switch button[aria-pressed=true]{font-weight:650;text-decoration:underline;text-underline-offset:3px}
.compass,.track{forced-color-adjust:none}
.compass{outline:1px solid #627a79;border-radius:3px;background:#647979}
.track{outline:1px solid #627a79}
@media(forced-colors:active){
.compass,.track,.guide svg,.logo svg,.frame img{forced-color-adjust:none}
.compass div{background:Canvas;border:1px solid CanvasText}
.compass .pred{background:Highlight;border:2px solid Highlight}
.compass .true:before{background:CanvasText}
.compass .true.pred:before{background:HighlightText}
.track{height:9px;background:Canvas;border:1px solid CanvasText}
.track .bar{background:Highlight}.track .bar.raw{background:CanvasText}
.switch button[aria-pressed=true]{outline:1px solid Highlight;text-decoration:underline;text-underline-offset:4px}
}
</style>
</head>
<body>
<nav aria-label="Study"><div class="inner">
<div class="logo"><svg viewBox="0 0 44 26" aria-hidden="true" fill="none" stroke="#91e6c0" stroke-width="2.2"><path d="M4 4 Q14 4 20 13T40 22M4 22Q14 22 20 13T40 4"/><g fill="#91e6c0" stroke="none"><circle cx="4" cy="4" r="3"/><circle cx="4" cy="22" r="3"/><circle cx="40" cy="22" r="3"/><circle cx="40" cy="4" r="3"/></g></svg>Neuron Workshop <span class="code eyebrow">Motion study</span></div>
<span class="caps">Offline</span>
</div></nav>
<main>
<header class="top"><div class="intro"><h1>Same present, <em>different futures.</em></h1>
<p>The two sequences share their second frame. Only their pasts differ. Can the network anticipate what comes next?</p></div>
<div class="stats">
<div class="stat"><span>Pairs shown</span><b id="pairs"></b></div>
<div class="stat"><span>Right location</span><b id="right"></b></div>
<div class="stat"><span>Closer picture</span><b id="closer"></b></div>
</div></header>
<div class="shell">
<div class="controls">
<div class="switch" role="group" aria-label="Intervention" id="buttons"></div>
<div class="row">
<select id="panel" aria-label="Background"><option value="">All backgrounds</option></select>
<select id="sort" aria-label="Order"><option value="id">Original order</option><option value="poor">Worst pictures first</option><option value="weak">Least improvement</option><option value="good">Best pictures first</option></select>
</div>
</div>
<div class="guide"><svg width="19" height="19" viewBox="0 0 20 20" fill="none" stroke="#0e725f" stroke-width="1.5" aria-hidden="true"><circle cx="10" cy="10" r="8.7"/><path d="M10 6v2m0 2v5"/></svg><p id="hint"></p></div>
<section class="stage" aria-label="Paired observations and outcomes">
<div id="examples"></div>
<aside>
<div id="labels">
<div class="asideTitle"><h2>Location signal</h2><span id="badge" class="badge"></span></div>
<div id="predA"></div><div id="predB"></div>
<div class="mini">The dot marks the true location. The filled square marks the estimate.</div>
</div>
<div id="bars"><h3>Picture error · pair mean</h3>
<div class="meter">
<p>Copy present <b id="raw"></b></p>
<div class="track"><div id="bar0" class="bar raw"></div></div>
<p>Prediction <b id="forecast"></b></p>
<div class="track"><div id="bar1" class="bar"></div></div>
</div><p class="mini" style="margin-top:5px">Lower is closer to the true pixels.</p></div>
<div id="trace"><h3>Inside the network</h3>
<table><thead><tr><th>Magnitude</th><th>A</th><th>B</th></tr></thead><tbody id="probes"></tbody></table>
</div>
</aside>
</section>
<div class="foot">
<div class="row"><button type="button" id="prev" aria-label="Previous pair">←</button><input id="number" aria-label="Pair number" type="number" min="1"><span id="of"></span><button type="button" id="next" aria-label="Next pair">→</button></div>
<input type="range" min="1" id="slider" aria-label="Browse pairs">
<div id="description" aria-live="polite"></div>
<button id="mix">Surprise me</button>
</div>
</div>
<details>
<summary>What this test measures</summary>
<p id="note"></p>
<p>Each row uses two input frames. Its true next frame is the other row’s first frame. The network sees each row separately. The experimenter uses the two possible futures to check the result. Location comes from an internal state measured before any question. It is scored only if the signal passes the confidence checks. A missing signal is still included in the denominator.</p>
<p>Closer picture counts individual forecasts whose root mean square pixel error is smaller than simply keeping the current image. The two bars show the mean of the individual errors, measured on raw values before clipping for display. All examples remain available when the order changes.</p>
<p>Click an image to inspect its pixels. Browse with the arrow keys, number field or slider. Changing the background filter also changes the totals at the top.</p>
</details>
</main>
<dialog id="modal"><div class="modalTop"><h2 id="largeTitle"></h2><button id="close">Close</button></div><img id="large" alt=""><p id="size"></p></dialog>
<script type="application/json" id="archive">/*APP_RECORDS*/</script>
<script>

'use strict';
const $ = s => document.getElementById(s);
const db=JSON.parse($('archive').textContent);
$('archive').remove();
let run=0,index=0,rows=[];
const labels=['Top left','Top right','Bottom left','Bottom right'];
const stages=['Past','Present','Forecast','Truth'];
const img=key=>'data:image/png;base64,'+db.images[key];
function el(tag,text,cls){
 const q=document.createElement(tag);
 if(text!=null) q.textContent=text;
 if(cls) q.className=cls;
 return q;
}
$('note').textContent=db.note;
for(const panel of new Set(db.items.map(x=>x.panel))){
 const item=el('option',panel);item.value=panel;$('panel').append(item);
}
for(const [i,cond] of db.conditions.entries()){
 const b=el('button',cond[0]); b.type='button';
 b.onclick=()=>{run=i;refresh(true)};
 $('buttons').append(b);
}
function stat(id,right,total){
 const n=$(id);n.replaceChildren();
 n.append(el('strong',String(right)),el('i',' / '+total));
}
const mean=x=>(x[0]+x[1])/2;
function refresh(retain){
 let anchor=rows[index];
 [...$('buttons').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===run?'true':'false'));
 $('hint').textContent=db.conditions[run][1];
 rows=db.items.filter(x=>!$('panel').value||x.panel===$('panel').value);
 const rate=x=>mean(x.runs[run].rmse);
 const worst=x=>Math.max(...x.runs[run].rmse);
 const gain=x=>mean(x.still)-rate(x);
 if($('sort').value==='good') rows.sort((a,b)=>rate(a)-rate(b));
 if($('sort').value==='poor') rows.sort((a,b)=>worst(b)-worst(a));
 if($('sort').value==='weak') rows.sort((a,b)=>gain(a)-gain(b));
 let close=0,correct=0;
 for(const item of rows)for(let j=0;j<2;j++){
  const result=item.runs[run];
  close+=Number(result.rmse[j]<item.still[j]);
  correct+=Number(result.position[j]===item.location[j]);
 }
 $('pairs').textContent=String(rows.length);
 stat('right',correct,2*rows.length);stat('closer',close,2*rows.length);
 $('number').max=$('slider').max=String(rows.length);
 $('of').textContent='/ '+rows.length;
 show(retain?Math.max(0,rows.indexOf(anchor)):0);
}
function zoom(key,alt,x){
 const large=$('large');large.src=img(key);large.alt=alt;
 $('largeTitle').textContent=alt;
 $('size').textContent=x.label+' · '+x.panel+' · '+x.shape[1]+' × '+x.shape[0]+' pixels';
 $('modal').showModal();
}
function show(i){
 index=((i%rows.length)+rows.length)%rows.length;
 const x=rows[index],r=x.runs[run];
 $('number').value=$('slider').value=String(index+1);
 $('description').textContent=x.panel+' · '+x.label;
 const examples=$('examples');examples.replaceChildren(el('div'));
 examples.style.setProperty('--aspect',x.shape[1]+'/'+x.shape[0]);
 for(const [n,name]of stages.entries()){
  const box=el('div',null,n===2?'label estimate':'label');
  box.append(el('span',['−1','0','+1','+1'][n]),el('b',name));
  examples.append(box);
 }
 let wins=0,valid=0;
 for(let j=0;j<2;j++){
  const mark=['A','B'][j],guess=r.position[j],goal=x.location[j];
  examples.append(el('div',mark,'mark'));
  for(const [n,key]of [x.past[j],x.now,r.images[j],x.past[1-j]].entries()){
   const b=el('button',null,n===2?'frame predict':'frame');b.type='button';
   const thumb=el('img');thumb.src=img(key);
   thumb.alt=mark+' · '+stages[n]+(n===2?' · '+db.conditions[run][0]:'');
   b.title='Inspect '+thumb.alt;
   b.onclick=()=>zoom(key,thumb.alt,x);
   b.append(thumb,el('span','+','zoom'));
   examples.append(b);
  }
  const status=$('pred'+mark);
  const quadrant=el('div',null,'compass');quadrant.setAttribute('aria-hidden','true');
  for(let t=0;t<4;t++){
    let block=el('div');
    if(t===goal)block.classList.add('true');
    if(t===guess)block.classList.add('pred');
    quadrant.append(block);
  }
  const result=el('div',null,'result');
  result.append(el('b',mark+' · '+(guess===-1?'No signal':labels[guess])),el('span','Truth · '+labels[goal].toLowerCase()));
  status.className='kpi';status.replaceChildren(quadrant,result);
  wins+=Number(goal===guess);valid+=Number(guess>=0);
 }
 examples.append(el('p','Same second input in both rows. Select any frame to enlarge it.','bottom'));
 $('badge').textContent=valid?wins+' of 2 correct':'No signal';
 $('badge').className='badge'+(!valid?' none':wins===2?'':' miss');
 const raw=mean(x.still),value=mean(r.rmse),maximum=Math.max(raw,value,1.e-16);
 $('raw').textContent=raw.toPrecision(3);
 $('forecast').textContent=value.toPrecision(3);
 $('bar0').style.width=100*(raw/maximum)+'%';
 $('bar1').style.width=100*(value/maximum)+'%';
 $('bar1').className='bar'+(value>raw?' bad':'');
 const body=$('probes');body.replaceChildren();
 for(const [name,data]of r.probes){
   const line=el('tr');line.append(el('td',name));
   for(const v of data){
      const td=el('td',v===0?'0':v<.001||v>=1000?v.toExponential(1):v.toFixed(3));
      td.title=String(v);line.append(td);
   }
   body.append(line);
 }
}
$('prev').onclick=()=>show(index-1);
$('next').onclick=()=>show(index+1);
$('mix').onclick=()=>show(index+1+Math.floor(Math.random()*Math.max(1,rows.length-1)));
$('panel').onchange=$('sort').onchange=()=>refresh(false);
$('number').onchange=()=>show(Math.min(rows.length,Math.max(1,Math.round(Number($('number').value)||1)))-1);
$('slider').oninput=()=>show(Number($('slider').value)-1);
$('close').onclick=()=>$('modal').close();
document.addEventListener('keydown',e=>{
 if($('modal').open||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)||e.altKey||e.metaKey||e.ctrlKey)return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
   e.preventDefault();show(index+(e.key==='ArrowRight'?1:-1));
 }
});
refresh(false);
</script>
</body>
</html>
"""
