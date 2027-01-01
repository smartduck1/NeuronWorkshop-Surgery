"""Exercise real concurrent model inference with recorded synthetic input and a silent playback clock."""

from stream199 import *
from demo198 import save
from scipy.signal import resample_poly
from scipy.io import wavfile
from collections import defaultdict


def run(m, out):
    out.mkdir()
    torch.set_num_threads(3)
    events = []
    audio = defaultdict(list)
    origin = time.monotonic()

    def post(e):
        e = dict(e)
        e["at"] = round(e["at"] - origin, 5)
        if "png" in e:
            (out / (e["event"] + ".png")).write_bytes(base64.b64decode(e.pop("png")))
        events.append(e)
        if e["event"] not in ["partial", "rendering", "rendered"]:
            log(e)

    def wait(f, timeout=90):
        start = time.monotonic()
        j = 0
        while time.monotonic() - start < timeout:
            for e in events[j:]:
                if e["event"] in ("error", "warning"):
                    raise RuntimeError(e)
                j += 1
                if f(e):
                    return e
            time.sleep(0.015)
        raise TimeoutError(str(events[-2:]))

    def event(kind, k):
        return wait(lambda e: e["event"] == kind and e["turn"] == k)

    def spoken(text):
        wave = (
            m.speak(text, voice=3, steps=6, seed=194)[0].float().cpu().numpy().flatten()
        )
        return wave

    raw = spoken("What is twenty three plus nineteen?")
    save(out / "utterance.wav", raw)

    def inject(w):
        w = resample_poly(w, 16000, 44100).astype("f")
        frames = np.pad(w, (512 * 3, 512 * 24 - len(w) % 512)).reshape(-1, 512)
        t = time.monotonic()
        for i, frame in enumerate(frames):
            s.offer(frame)
            time.sleep(max(0, t + 0.032 * (i + 1) - time.monotonic()))

    s = Live(m, post, real=False, record=lambda k, x, w: audio[k].append(w.copy()))
    result = {}
    try:
        # Exercised before input to avoid timing a cold speech kernel as the turn-taking delay.
        s.text("34 times 12")
        event("playing", 1)
        while s.audio.busy:
            time.sleep(0.03)
        s.text(
            "Explain how to design a small garden. Start with one short sentence about daylight and then give two detailed sentences about drainage and pollinators."
        )
        event("playing", 2)
        inject(raw)
        a = event("answer", 3)
        event("playing", 3)
        while s.audio.busy:
            time.sleep(0.03)
        combined = [
            e
            for e in events
            if e["event"] == "partial"
            and e["turn"] == 2
            and e["overlap"]
            and e["receiving"]
        ]
        partials = [e for e in events if e["event"] == "partial" and e.get("rendering")]
        words = [e for e in events if e["event"] == "preview" and e["turn"] == 2]
        result.update(
            answer=a["text"],
            overlap=len(combined),
            simultaneous_render=len(partials),
            interim=[e["text"] for e in words],
            interim_during_playback=any(e.get("overlap") for e in words),
            input_frames=len(set(e["frames"] for e in combined)),
        )
        s.immediate = True
        s.text(
            "Please explain what a tree needs to grow, including sunlight, water and soil nutrients in detail."
        )
        event("playing", 4)
        inject(raw)
        b = event("answer", 5)
        event("playing", 5)
        while s.audio.busy:
            time.sleep(0.025)
        result.update(
            interrupt_answer=b["text"], interrupted=event("interrupt", 5)["was_playing"]
        )
        s.audio.enabled = False
        s.text(
            "Imagine a teal apple on the left, an orange drop in the middle, and a pink heart on the right."
        )
        event("design", 6)
        s.text("What color is on the left?")
        result["left"] = event("answer", 7)["text"]
        s.text("What shade is the rightmost object?")
        result["right"] = event("answer", 8)["text"]
        s.forget()
        event("cleared", 9)
        need(s.view is None and not s.history, "stale session")
        s.text("Dream of a distant planet in cold cyan, on the right.")
        event("art", 10)
        s.interrupt()
        result["passed"] = bool(
            result["overlap"]
            and result["input_frames"] >= 2
            and result["simultaneous_render"]
            and result["interrupted"]
            and result["left"] == "teal"
            and result["right"] == "pink"
            and a["text"] == b["text"] == "42"
        )
    finally:
        s.close()
        result["peak"] = torch.cuda.max_memory_allocated()
        for k, wavs in audio.items():
            save(out / f"speech{k}.wav", np.concatenate(wavs))
        result["errors"] = [e for e in events if e["event"] in ("error", "warning")]
        write(out / "events.json", events)
        write(out / "report.json", dict(model=m.digest, **result))
        log(result)
    need(result["passed"] and not result["errors"], "duplex conditions missed")
