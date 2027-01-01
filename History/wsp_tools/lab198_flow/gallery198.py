"""Build a completely offline, inspectable answer trace from recorded paired trials."""

from base198 import *
from guard198 import guard
from html import escape as esc
import shutil


def gallery(out, verified):
    out.mkdir(exist_ok=True)
    session = verified / "session"
    report = guard()
    end = read(verified / "complete.json")
    log = read(session / "report.json")
    need(
        end["trace"] == sha(session / "events.json")
        and end["model"]
        == log["model"]
        == read(FLOW / "DoryFlowPlus/experiment.json")["model"],
        "wrong session",
    )
    frames = read(WORLD / "shield/trace.json")
    data = read(FLOW / "resolved/known.json")
    rows = []
    for r in frames["rows"]:
        if r["kind"] != "lost":
            continue
        (line,) = [
            a for a in data if a["panel"] == r["group"] and a["prompt"] == r["prompt"]
        ]
        j = r["index"]
        need(
            line["truth"][j] == r["truth"]
            and line["original"][j] == r["original"]
            and line["edited"][j] == r["edited"],
            "invalid trial",
        )
        rows.append({**r, "current": line["current"][j]})
    need(len(rows) == 18, "missing cases")
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dory Flow · Answer trace</title>
<style>
body{margin:0 auto;padding:28px 5vw 65px;max-width:1010px;background:#f4f6f4;color:#182c35;font:16px/1.5 Segoe UI,sans-serif}
header{border-radius:18px;padding:24px 30px;background:#113540;color:#f4ffff}
h1{font-size:clamp(30px,5vw,46px);letter-spacing:-.04em;line-height:1.1;margin:16px 0}h2{margin:34px 0 6px}p{max-width:780px}
section{background:white;border:1px solid #e1e7e6;border-radius:16px;padding:20px 26px;margin:14px 0}
small{color:#52686a}header small{color:#9eedcd;font-weight:600;letter-spacing:.12em}select,input{max-width:100%;width:100%;margin:12px 0;font:inherit;accent-color:#00705a;padding:6px}
#steps{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}.step{flex:auto;text-align:center;padding:7px;border-radius:7px;background:#d6eee8}.bad{background:#ffded4}.selected{outline:2px solid #0e4053}b{font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px}audio,img{max-width:100%;display:block;margin:8px 0}code{overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse}td,th{padding:8px 6px;border-bottom:1px solid #e2e7e4;text-align:right}td:first-child,th:first-child{text-align:left}
</style><header><small>WSP 198 &nbsp; / &nbsp; LOCAL EXPERIMENT</small><h1>Where the answer changed</h1>
<p>Follow the original edit in eight equal steps. Inspect the point where the predicted color flips, then compare it with the repaired network.</p></header>
<h2>18 original regressions</h2><p>The wrong time step explains most of the pattern. In 13 cases the old edit produced the color from the opposite time. Five other misses remain distinct.</p>
<section><label for="trial">Choose a question and scene</label><select id="trial"></select>
<div id="stats"></div><div id="steps"></div>
<label for="level">Original edit strength &nbsp; <b id="position"></b></label><input type="range" min="0" max="8" id="level" value="8">
<small>Green matches the target. Coral is a miss. Moving the slider replays recorded predictions. The repaired answer uses a different weight path.</small></section>
<script>
const rows=TRACES,scales=STRENGTH,byId=k=>document.getElementById(k);
rows.forEach((r,i)=>byId('trial').add(new Option((i+1)+' · '+r.prompt+' / '+r.group+' '+r.index,i)));
function draw(){
 const r=rows[byId('trial').value],i=Number(byId('level').value);
 byId('position').textContent=(scales[i]*100)+'%';
 byId('stats').textContent='Expected '+r.truth+' · Other time '+r.opposite+' · First change '+(100*r.first_flip)+'% · Repaired '+r.current;
 byId('steps').replaceChildren(...r.trajectory.map((a,j)=>{let d=document.createElement('div');d.className='step'+(r.truth===a?'':' bad')+(i===j?' selected':'');d.textContent=a;return d}));
}byId('level').oninput=draw;byId('trial').onchange=draw;draw();
</script>""".replace("TRACES", json.dumps(rows).replace("</", "<\\/")).replace(
        "STRENGTH", json.dumps(frames["scales"])
    )
    page += "<h2>Two later camera conflicts</h2><p>The confidence layer compares both language margins with the separation of the leading visual alternatives. The numbers below are differences in network scores, not probabilities. Both examples contributed to calibration.</p>"
    pose = read(FLOW / "resolved/pose.json")["rows"]
    for r in read(FLOW / "comparison.json"):
        if r["old"] != r["gold"]:
            continue
        current = next(a for a in pose if a["prompt"] == r["prompt"])["current"][
            r["index"]
        ]
        page += f"<section><b>{esc(r['prompt'])}</b><p>Original {r['old']} · Edited {r['new']} · Repaired {current} · Expected {r['gold']}</p>Visual lead {r['order'][0]} by {r['gap']:.3f} · Original margin {r['prev']:.3f} · Edited margin {r['next']:.3f}</section>"
    page += '<h2>Paired correctness</h2><p>A loss means a previously correct answer became wrong. Other wrong answers can remain. Panels share questions or recordings and must be read separately.</p><section style="overflow:auto"><table><tr><th>Panel</th><th>Trials</th><th>Before</th><th>Now</th><th>Gains</th><th>Losses</th></tr>'
    for key, label in [
        ("all_replay", "Full replay"),
        ("original", "251 target subset"),
        ("additional", "86 target subset"),
        ("fresh", "Wording A"),
        ("blind", "Wording B"),
        ("extra", "Expanded wording"),
        ("separate", "New recordings"),
        ("pose", "Pose calibration"),
        ("replication", "Frozen replication"),
    ]:
        r = report["metrics"][key]
        page += (
            "<tr><td>"
            + label
            + "</td>"
            + "".join(
                "<td>" + str(r[k]) + "</td>"
                for k in ["n", "was", "now", "gained", "lost"]
            )
            + "</tr>"
        )
    page += "</table></section><h2>Speech, prediction and drawing</h2><p>Local synthesis played into a silent test clock. A synthetic question interrupted an earlier answer. Audio below contains rendered phrases. No live microphone or camera was used.</p>"
    for k, heading in [
        (2, "Drop prediction"),
        (4, "Spoken interruption"),
        (6, "Three visual drafts"),
    ]:
        page += "<section><b>" + heading + "</b>"
        if k in (2, 6):
            page += (
                '<img alt="'
                + heading
                + '" src="'
                + ("scene" if k == 2 else "design")
                + '.png">'
            )
        page += '<div class="grid">'
        if k == 4:
            page += '<div>Simulated speaker<audio controls preload="none" src="interrupt.wav"></audio></div>'
        page += f'<div>Dory<audio controls preload="none" src="turn{k}.wav"></audio></div></div>'
        page += "".join(
            "<p>" + esc(e["text"]) + "</p>"
            for e in log["transcript"]
            if e["turn"] == k and e["event"] == "answer"
        )
        if k == 6:
            page += "<small>The plan guided the spoken reply. A separate internal color question still produced a direction instead of a color.</small>"
        page += "</section>"
    page += (
        "<p><small>Local checkpoint SHA-256</small><br><code>"
        + end["model"]
        + "</code></p></html>"
    )
    for name in [
        "scene.png",
        "design.png",
        "turn2.wav",
        "turn4.wav",
        "turn6.wav",
        "interrupt.wav",
        "report.json",
        "events.json",
    ]:
        shutil.copyfile(session / name, out / name)
    (out / "Answer trace.html").write_text(page, encoding="utf8")
    write(out / "results.json", report)
    shutil.copyfile(verified / "timeline.json", out / "timeline.json")
    shutil.copyfile(verified / "complete.json", out / "complete.json")


if __name__ == "__main__":
    gallery(Path(sys.argv[1]), Path(sys.argv[2]))
