"""Assemble the complete offline page with only the standard library."""
from pathlib import Path
import json

base=Path(__file__).resolve().parent
src=base.parent


def build():
    sample=json.loads((src/"examples/pocket-sample.json").read_bytes())
    sample=json.dumps(sample,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c")
    code=(base/"pocket.js").read_text(encoding="utf-8")
    controls=(base/"pocket-ui.js").read_text(encoding="utf-8")
    icon=(src/"workshop_core/ui/mark.svg").read_text(encoding="utf-8")
    css=(base/"pocket.css").read_text(encoding="utf-8")
    if "</script" in (code+controls).lower() or "</style" in css.lower():
        raise ValueError("Invalid inline script or style")
    return """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; object-src 'none'; form-action 'none'; base-uri 'none'">
<title>Pocket Workshop · Neuron Workshop 208</title>
<style>"""+css+"""</style></head>
<body>
<header><div class="cap"><div class="brand">"""+icon+"""<div>Pocket Workshop<small>Neuron Workshop · 208</small></div></div>
<div id="toolbar"></div></div></header>
<main id="main" tabindex="-1"><noscript>Enable JavaScript in a modern browser to use this offline editor.</noscript></main>
<aside id="message" role="alert" hidden></aside>
<dialog id="dialog" aria-labelledby="dialog-title"></dialog>
<div id="busy" role="status" hidden><strong>Opening file…</strong><progress></progress></div>
<script>"""+code+"""</script>
<script type="application/json" id="sample">"""+sample+"""</script>
<script>"""+controls+"""</script></body></html>
"""


if __name__=="__main__":
    (src/"Pocket Workshop.html").write_text(build(),encoding="utf-8",newline="\n")
