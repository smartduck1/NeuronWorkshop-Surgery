"""A static, offline gallery of the actual checkpoint outputs including the misses."""

from audit199 import *
from html import escape
import shutil


def build(out):
    test = STUDY / "final"
    source = STUDY / "revisions/refine/art"
    results = validate()
    speech = read(test / "conversation/report.json")
    responses = read(test / "colors/summary.json")
    out.mkdir(exist_ok=True)
    media = out / "media"
    media.mkdir(exist_ok=True)
    samples = read(source / "paintings.json")
    for r in samples:
        need(r["sha"] == sha(source / r["file"]), "image drift")
        shutil.copyfile(source / r["file"], media / r["file"])
    for name in ["frame00.png", "frame08.png"]:
        shutil.copyfile(STUDY / "checked/art" / name, media / ("before-" + name))
    shutil.copyfile(source / "alternative.png", media / "alternative.png")
    for j in range(3):
        name = f"design0-{j}.png"
        shutil.copyfile(test / "colors" / name, media / name)
    for name in ["utterance.wav", "speech3.wav"]:
        shutil.copyfile(test / "conversation" / name, media / name)
    for path in [
        source / "paintings.json",
        test / "conversation/report.json",
        test / "colors/summary.json",
        test / "conversation/events.json",
        STUDY / "verified.json",
    ]:
        shutil.copyfile(path, out / path.name)
    data = [
        dict(file=r["file"], brief=r["text"], author=r["author"], seed=r["seed"])
        for r in samples
    ]
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dory Prism · Field notes</title>
<style>
:root{color-scheme:dark;--paper:#f5f1e7;--dim:#a9b6c0;--border:#34404a;--aqua:#93e4cf}
*{box-sizing:border-box}body{margin:0;background:#0e141b;color:var(--paper);font:16px/1.55 Segoe UI,sans-serif}main{max-width:1180px;margin:auto;padding:28px 5% 80px}header,.nav,.cards,.grid{display:flex;justify-content:space-between;gap:17px;align-items:center;flex-wrap:wrap}
header{border-bottom:1px solid var(--border);padding-bottom:22px}small,.cap{font:600 12px Segoe UI,sans-serif;letter-spacing:.14em;text-transform:uppercase;color:var(--aqua)}
h1,h2{font:400 clamp(34px,5vw,62px)/1.05 Georgia,serif;letter-spacing:-.035em;margin:32px 0 16px}h2{font-size:clamp(29px,4vw,40px)}p{max-width:780px;color:var(--dim)}a{color:var(--aqua)}button{cursor:pointer;background:#17222c;color:var(--paper);border:1px solid var(--border);border-radius:8px;padding:10px 14px;font:inherit}button:hover,button:focus-visible,button[aria-current=true]{border-color:var(--aqua);color:var(--aqua)}
img{display:block;width:100%;border-radius:8px}#hero{margin:28px 0 18px;aspect-ratio:864/512;object-fit:contain;background:#090f16}
#rail{display:grid;grid-template-columns:repeat(11,1fr);gap:6px;margin-top:18px}#rail button{padding:3px;line-height:0}#rail img{border-radius:4px}#brief{font:24px/1.35 Georgia,serif;max-width:870px;min-height:2.7em}
section{margin:42px 0 0;border-top:1px solid var(--border);padding:4px 0}
.grid>*{flex:1 1 260px}figure{margin:0}figcaption{margin:8px 0;color:var(--dim)}
article{padding:18px;background:#17222c;border-radius:12px;flex:1;min-width:220px}
audio{width:100%;display:block;margin-top:12px}td,th{padding:10px;border-bottom:1px solid var(--border);text-align:right}td:first-child,th:first-child{text-align:left}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
@media(max-width:730px){#rail{grid-template-columns:repeat(6,1fr)}#brief{font-size:20px}.nav{gap:9px}}
</style>
<main><header><small>Dory Prism &nbsp; / &nbsp; WSP 199</small><span>Local study &nbsp; · &nbsp; 14 Dec 2026</span></header>
<h1>Beyond the icons</h1>
<p>Eleven neural sketches from one checkpoint. Dory wrote the last two briefs. The decoder learned three scene families from synthetic examples. It predicts a color at each point using the prompt representation and a seed.</p>
<a id="open" href="media/frame09.png"><img id="hero" src="media/frame09.png" alt="Generated image"></a>
<div class="nav"><small id="by"></small><div><button id="prev">← Previous</button> <button id="next">Next →</button></div></div>
<div id="brief"></div><div id="rail"></div><p id="note"></p>
<section><h2>What the intervention changed</h2>
<p>Same prompt and seed. The first draft puts the sun on the wrong side. The revision combines whole-sentence meaning with token-level position evidence.</p>
<div class="grid"><figure><img src="media/before-frame00.png" alt="Sun on the right"><figcaption>Before</figcaption></figure><figure><img src="media/frame00.png" alt="Sun on the left"><figcaption>Revised</figcaption></figure></div>
<p>In a second test the original network ignored the requested orange palette. The revised path checks for an unambiguous color cue.</p>
<div class="grid"><img src="media/before-frame08.png" alt="Original swirl"><img src="media/frame08.png" alt="Revised swirl"></div></section>
<section><h2>Same world, different seed</h2><div class="grid"><img src="media/frame01.png" alt="Turquoise planet"><img src="media/alternative.png" alt="Same prompt with another seed"></div>
<p>Same-seed rendering reproduced identical pixels in this session. Changing the seed alters lighting, angle and position within the learned family.</p></section>
<section><h2>Can Dory read the drawing?</h2><div class="grid">"""
    for j in range(3):
        page += f'<figure><img src="media/design0-{j}.png" alt="Drawing pass {j}"><figcaption>Pass {j + 1}</figcaption></figure>'
    page += '</div><p>Each answer came from the four-channel internal image before pixel decoding. The mirror test flipped the hidden image while leaving the question unchanged.</p><div style="overflow:auto"><table><tr><th>Question</th><th>Old</th><th>New</th><th>Mirror</th></tr>'
    for side, r in zip(["Left", "Middle", "Right"], responses["examples"][0]["labels"]):
        page += f"<tr><td>{side}</td><td>{r['old'][-1]}</td><td>{r['now'][-1]}</td><td>{r['mirror'][-1]}</td></tr>"
    page += "</table></div></section><section><h2>Listening while answering</h2>"
    page += f"<p>Dory generated {speech['overlap']} further text updates during overlapping speech detection and playback. Interim recognition used the smaller speech weights. The final recognizer rechecked the complete question. Synthetic speech and a silent playback clock were used. No live mic or speakers were opened.</p>"
    page += '<div class="cards"><article>Simulated input<audio controls preload="none" src="media/utterance.wav"></audio></article><article>Dory’s reply<audio controls preload="none" src="media/speech3.wav"></audio></article></div></section>'
    page += '<section><h2>Correct answers by panel</h2><p>Each row compares the same inputs. Panels overlap. A loss means a correct answer became wrong. Incorrect answers can remain.</p><div style="overflow:auto"><table><tr><th>Panel</th><th>Trials</th><th>Flow</th><th>Prism</th><th>New hits</th><th>Losses</th></tr>'
    for k, title in [
        ("known", "Full replay"),
        ("target", "251 subset"),
        ("additional", "86 subset"),
        ("replication", "Earlier replication"),
        ("novel", "First new prompts"),
        ("unseen_phrases", "Final new prompts"),
        ("color", "Drawing colors"),
        ("time", "Time selection"),
    ]:
        t = results["panels"][k]
        page += (
            "<tr><td>"
            + title
            + "</td>"
            + "".join(
                "<td>" + format(t[h], ",") + "</td>"
                for h in ["n", "before", "after", "gained", "lost"]
            )
            + "</tr>"
        )
    page += '</table></div><p>Browse the <a href="verified.json">measurements</a> or read the <a href="GUIDE.md">research guide</a>.</p></section></main>'
    page += """<script>
const rows=DATA,el=k=>document.getElementById(k);let ix=9;
function show(i){ix=(i+rows.length)%rows.length;const r=rows[ix];el('open').href=el('hero').src='media/'+r.file;el('hero').alt=r.brief;
el('by').textContent=(ix+1)+' / '+rows.length+'   ·   '+r.author+'   ·   seed '+r.seed;el('brief').textContent=r.brief;
el('note').textContent=ix===9?'Dory combined a spiral and rings. The lake and violet landscape are missing.':ix===10?'This attempt misses both the requested glass spheres and the amber palette. The image is closer to a blue vortex.':ix===5?'A prompt requesting two families produced a vortex. The reflection did not survive.':'Choose a thumbnail or use the arrow keys. Select an image to open its original PNG.';
[...el('rail').children].forEach((b,j)=>b.setAttribute('aria-current',String(j===ix)))}
rows.forEach((r,i)=>{let b=document.createElement('button'),pic=document.createElement('img');pic.src='media/'+r.file;pic.alt=r.brief;b.append(pic);b.onclick=()=>show(i);el('rail').append(b)});
el('next').onclick=()=>show(ix+1);el('prev').onclick=()=>show(ix-1);document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')show(ix+1);if(e.key==='ArrowLeft')show(ix-1)});show(ix)
</script></html>""".replace("DATA", json.dumps(data).replace("</", "<\\/"))
    (out / "Gallery.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
