"""Drive the real sample ingress in real time. Output clock uses a silent sink and records the waveform sent for playback."""

from stream198 import *
from load198 import load_flow
from scipy.io import wavfile


def save(p, w):
    with p.open("xb") as f:
        wavfile.write(f, 44100, (np.clip(w, -1, 1) * 32000).astype("<i2"))


def demo(m, out):
    out.mkdir()
    torch.set_num_threads(3)
    events = []
    wavs = collections.defaultdict(list)
    start = time.monotonic()

    def emit(e):
        import base64

        r = dict(e)
        if "png" in r:
            with (out / (r["event"] + ".png")).open("xb") as f:
                f.write(base64.b64decode(r.pop("png")))
        r["at"] = round(r["at"] - start, 4)
        events.append(r)
        if r["event"] != "partial":
            log(r)

    def wait(kind, k=None, timeout=45):
        begin = time.monotonic()
        at = 0
        while time.monotonic() - begin < timeout:
            for item in events[at:]:
                if item["event"] == "error":
                    raise ValueError(item)
                if item["event"] == kind and (k == None or item["turn"] == k):
                    return item
                at += 1
            time.sleep(0.02)
        raise RuntimeError("missing " + str((kind, k)))

    speech = "What is twenty three plus nineteen?"
    raw = m.speak(speech, voice=3, steps=6, seed=194)[0].float().cpu().numpy().flatten()
    save(out / "interrupt.wav", raw)

    def voice_input(raw):
        w = resample_poly(raw, 16000, 44100).astype("f")
        w = np.pad(w, (512 * 3, 512 * (23 + 1) - len(w) % 512)).reshape(-1, 512)
        t = time.monotonic()
        for i, b in enumerate(w):
            live.offer(b)
            time.sleep(max(0, t + 0.032 * (i + 1) - time.monotonic()))

    live = Duplex(m, emit, real=False, record=lambda k, s, w: wavs[k].append(w.copy()))
    try:
        live.attach(WORLD / "trial.mp4")
        wait("scene", 1)
        live.text(
            "In two short sentences, tell me when you expect the sound and explain why the prediction is uncertain."
        )
        wait("answer", 2)
        while live.audio.busy or live.audio.queue:
            time.sleep(0.02)
        live.text(
            "Give me three separate sentences about how to plan a garden, starting with how to select a spot."
        )
        wait("playing", 3)
        time.sleep(0.36)
        voice_input(raw)
        if not any(e["event"] == "listening" for e in events):
            raise RuntimeError("no speech detected")
        wait("answer", 4)
        while live.audio.busy or live.audio.queue:
            time.sleep(0.03)
        live.text("3127 * 214")
        wait("answer", 5)
        live.text(
            "Imagine a red star on the left, a blue moon in the middle, and a green tree on the right."
        )
        wait("answer", 6, timeout=100)
        log("gpu memory", torch.cuda.max_memory_allocated())
        log("end of session")
    finally:
        live.close()
        for k, w in wavs.items():
            save(out / f"turn{k}.wav", np.concatenate(w))
        write(out / "events.json", events)
        results = dict(
            model=m.digest,
            overlap=sum(1 for e in events if e.get("overlap")),
            interrupted=any(
                e.get("why") == "voice" and e.get("was_playing") for e in events
            ),
            errors=[e for e in events if e["event"] in ("warning", "error")],
            transcript=[e for e in events if e["event"] in ("input", "answer")],
        )
        write(out / "report.json", results)
        log(results)


if __name__ == "__main__":
    demo(load_flow(), Path(sys.argv[1]))
