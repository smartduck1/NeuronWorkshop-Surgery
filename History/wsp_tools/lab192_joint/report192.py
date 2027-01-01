"""Build the local listening room with paired audio, unfiltered readbacks, pressure tests and repair evidence."""

from common192 import *
from compare192 import normalize
import html, statistics


def esc(x):
    return html.escape(str(x), quote=True)


def build(root, dest):
    dest.mkdir(parents=True)
    data = read(root / "scores.json")
    clips = set()

    def audio(path):
        clips.add(path)
        return '<audio controls preload="none" src="audio/' + esc(path) + '"></audio>'

    def audio_row(r):
        folder = "reference" if r["mode"].startswith("control-") else "heldout"
        return audio(folder + "/" + r["file"])

    blocks = [HEAD]
    emit = blocks.append
    emit('<div class="cards">')
    for r in data["rows"]:
        if r["mode"] != "answer":
            continue
        emit(
            "<article><small>DORY ANSWER</small><h2>"
            + esc(r["prompt"])
            + "</h2><p>"
            + esc(r["text"])
            + "</p>"
            + audio_row(r)
            + "<details><summary>Both transcripts</summary><p>"
            + esc(r["heard"])
            + "</p><p>"
            + esc(r["second"])
            + "</p></details></article>"
        )
    emit(
        "</div><h2>What the listeners heard</h2><p>12 new English sentences, 110 words per pass. Four stock voices. Different seeds change the acoustics. The second pass uses the same sentences. Number spellings and decimal numerals up to 99 are compared consistently. These are automated transcription errors, not listener ratings.</p><table><thead><tr><th>Path</th><th>Parakeet errors</th><th>Whisper errors</th><th>Both exact</th></tr></thead><tbody>"
    )
    labels = {
        "fitted": "Joint fit",
        "repeat": "Joint fit · second seed",
        "early": "Early states only",
        "blend": "Fixed blend",
        "control-fitted": "Unfactored control",
        "control-repeat": "Control · second seed",
    }
    for k, label in labels.items():
        t = data["counts"][k]
        emit(
            "<tr>"
            + "".join(
                "<td>" + esc(x) + "</td>"
                for x in [label, t["first"], t["second"], str(t["both_exact"]) + "/12"]
            )
            + "</tr>"
        )
    emit(
        "</tbody></table><h2>Compare the same sentence</h2><p>Expand any row to listen to every condition. A disagreement stays visible even if one listener returned a correct transcript.</p>"
    )
    for j in range(12):
        rows = {x["mode"]: x for x in data["rows"] if x.get("i") == j}
        emit(
            '<details class="sample"><summary>'
            + esc(rows["fitted"]["text"])
            + '</summary><div class="cards">'
        )
        for k, label in labels.items():
            r = rows[k]
            emit(
                "<article><small>"
                + esc(label.upper())
                + "</small>"
                + audio_row(r)
                + "<p>Parakeet · "
                + esc(r["heard"])
                + "</p><p>Whisper · "
                + esc(r["second"])
                + "</p></article>"
            )
        emit("</div></details>")
    emit(
        "<h2>Break and repair shared weights</h2><p>In an isolated copy we moved channels in layers 2, 18 and 34, then adjusted the speech factors while keeping those host changes in place. The first recognizer made 20 word errors over 22 words before repair and zero afterward. Waveform differences remain. The experiment then rolled back the host changes.</p>"
    )
    for j in range(3):
        rows = {
            x["mode"]: x for x in read(root / "repair-asr.json")["items"] if x["i"] == j
        }
        emit(
            '<details class="sample"><summary>'
            + esc(rows["baseline"]["text"])
            + '</summary><div class="cards">'
        )
        for k, label in [("baseline", "Before"), ("live_repaired", "After repair")]:
            r = rows[k]
            emit(
                "<article><small>"
                + label
                + "</small>"
                + audio("scan/" + r["file"])
                + "<p>"
                + esc(r["heard"])
                + "</p></article>"
            )
        emit("</div></details>")
    emit(
        "<h2>Which layers mattered?</h2><p>Each bar shows the log-spectrum change on one development sentence when the speech path alone received a shifted copy of an up projection. Gold marks word errors. Audio distance and word errors answer different questions.</p>"
    )
    rows = read(root / "layer-asr.json")["items"]
    peak = max(x.get("spectral", 0) for x in rows)
    for r in rows:
        c = "#ffbf73" if r["errors"] else "#48d4be"
        emit(
            f'<details class="trace"><summary><span>L{r["layer"]:02}</span><span class="track"><i style="background:{c};width:{r.get("spectral", 0) / peak * 100:.3f}%"></i></span><span>{r["errors"]} / 7</span></summary><p>{esc(r["heard"])}</p></details>'
        )
    if (root / "cross-summary.json").exists():
        emit(
            "<h2>Continuous path into sound</h2><p>Digit evidence travels as a weighted mixture of host token embeddings. The synthesis step receives no answer label. The counts include the entire chain through the last speech recognizer.</p>"
        )
        for k, t in read(root / "cross-summary.json").items():
            emit(
                f"<p>{esc(k.title())} · {t['exact']} of {t['n']} isolated digit transcripts matched the input label. {t['agreement']} matched the internal decision.</p>"
            )
    if (root / "context-summary.json").exists():
        emit(
            "<p>The follow-up embeds the same continuous signal in a sentence, using exactly the same input panel. The entire phrase must match after number normalization.</p>"
        )
        for k, t in read(root / "context-summary.json").items():
            emit(
                f"<p>{esc(k.title())} · {t['exact']} of {t['n']} utterances matched the full reference. {t['agreement']} matched the internal decision.</p>"
            )
        emit('<p>Two paired examples from that comparison</p><div class="cards">')
        for i in (0, 144):
            emit(
                "<article><small>ISOLATED</small>"
                + audio("crosscheck/clip-%03d.wav" % i)
                + "<small>IN CONTEXT</small>"
                + audio("phrased/clip-%03d.wav" % i)
                + "</article>"
            )
        emit("</div>")
    if (root / "fresh-result.json").exists():
        paired = read(root / "fresh-result.json")
        n = paired["isolated"]["n"]
        a = paired["isolated"]["exact"]
        b = paired["context"]["exact"]
        emit(
            f"<h2>Independent follow-up</h2><p>On {n} fresh digit inputs, {a} isolated readings and {b} complete short sentences matched. The model and evidence weights were frozen. This set uses two other fonts, new clips and two other output voices.</p>"
        )
    emit(
        "<footer>Model Frankenstining · joint experiment 192 · Local research copy · No network requests</footer></main>"
    )
    for p in sorted(clips):
        (dest / "audio" / p).parent.mkdir(parents=True, exist_ok=True)
        clone(root / p, dest / "audio" / p)
    (dest / "Listen.html").write_text("".join(blocks), encoding="utf8")
    print("packaged", len(clips), "audio examples")


HEAD = """<!doctype html><html lang="en"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dory Voice · listening room</title>
<style>*{box-sizing:border-box}body{margin:0;color:#e4edf0;background:#0b141a;font:16px/1.54 system-ui,sans-serif}main{width:min(1000px,92vw);margin:50px auto 80px}small{color:#6de5c7;letter-spacing:.12em;font-size:12px;font-weight:600}h1{font-size:clamp(40px,8vw,78px);font-weight:530;line-height:1;margin:16px 0}h2{font-size:26px;line-height:1.25;margin:44px 0 12px}p{color:#b8cbd4;max-width:78ch;margin:12px 0 20px}article{background:#14252d;padding:22px;border:1px solid #28414d;border-radius:15px;min-width:0}article h2{font-size:20px;margin:12px 0}article p{font-size:15px;margin-bottom:12px}.cards{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:20px 0}audio{width:100%;height:42px;margin:12px 0}summary{cursor:pointer;color:#daeee9}summary:hover{color:#82eaca}.sample,td,th{border-bottom:1px solid #29424c;padding:12px 6px}th{font-weight:500;color:#6de5c7}table{width:100%;border-collapse:collapse;text-align:left;font-size:15px}footer{font-size:13px;color:#82a4b3;margin:50px 0}.trace summary{display:grid;grid-template-columns:50px 1fr 55px;align-items:center;gap:12px;font-size:13px;padding:3px}.track,i{display:block;height:9px;background:#193540;border-radius:6px}article details summary{font-size:14px;color:#6de5c7}@media(max-width:680px){.cards{grid-template-columns:1fr}table{font-size:13px}td,th{padding:6px 3px}}</style>
<main><small>WEIGHT SPACE PROGRAMMING &nbsp; / &nbsp; EXPERIMENT 192</small><h1>Dory Voice</h1>
<p>Four questions answered aloud by the local model. Dory generated the words. Four stages of its hidden states and projections shared across 34 layers helped generate the waveform. All clips are model output. No playback starts automatically.</p>"""
if __name__ == "__main__":
    build(*(Path(x) for x in sys.argv[1:]))
