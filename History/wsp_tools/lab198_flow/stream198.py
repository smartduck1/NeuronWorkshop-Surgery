"""A cancellable, bounded duplex session. Audio ingress, active generation and playback use separate clocks."""

from load198 import *
import threading, time, queue, re, unicodedata, collections
import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList
from scipy.signal import resample_poly
from states192 import ABC
from numbers198 import SMALL, TENS


def verbal(n):
    if n < 20:
        return SMALL[n]
    if n < 100:
        return TENS[n // 10] + (" " + SMALL[n % 10] if n % 10 else "")
    for value, name in [
        (10**9, "billion"),
        (10**6, "million"),
        (1000, "thousand"),
        (100, "hundred"),
    ]:
        if n >= value:
            return (
                verbal(n // value)
                + " "
                + name
                + (" " + verbal(n % value) if n % value else "")
            )


def pronounce(s):
    s = unicodedata.normalize(
        "NFKD",
        s.translate(
            str.maketrans(
                {
                    "’": "'",
                    "–": "-",
                    "—": "-",
                    "−": "-",
                    "“": '"',
                    "”": '"',
                    "×": "*",
                    "÷": "/",
                }
            )
        ),
    )
    s = re.sub(r"(?<![0-9])-(?=[0-9])", "minus ", s)
    s = re.sub(r"\b[0-9]{1,12}\b", lambda g: verbal(int(g[0])), s)
    return " ".join("".join(c if c in ABC else " " for c in s).split())


def physical():
    sys.path.insert(1, str(FLOW / "audio_lib"))
    import sounddevice

    return sounddevice


def safe_text(text):
    return text.replace("<|", "< |").replace("|>", "| >").strip()[:1200]


class Player:
    def __init__(self, session, real):
        self.session = session
        self.real = real
        self.queue = collections.deque()
        self.current = None
        self.offset = 0
        self.sink = None
        self.enabled = True
        self.busy = False
        self.stopped = threading.Event()
        self.thread = None

    def enqueue(self, epoch, w):
        if not self.enabled or not self.session.valid(epoch):
            return
        if self.real and self.sink is None:
            self.sink = physical().OutputStream(
                samplerate=44100,
                channels=1,
                dtype="float32",
                blocksize=882,
                callback=self.callback,
            )
            self.sink.start()
        if not self.real and self.thread is None:
            self.thread = threading.Thread(target=self.simulate, daemon=True)
            self.thread.start()
        self.queue.append((epoch, w))

    def simulate(self):
        next_frame = time.monotonic()
        while not self.stopped.is_set():
            next_frame += 0.02
            if self.stopped.wait(max(0, next_frame - time.monotonic())):
                return
            self.callback(np.empty((882, 1), "f"), 882, None, None)

    def callback(self, out, frames, t, status):
        out.fill(0)
        i = 0
        while i < frames:
            if self.current is None:
                try:
                    self.current = self.queue.popleft()
                    self.offset = 0
                except IndexError:
                    self.busy = False
                    return
            epoch, w = self.current
            if not self.enabled or not self.session.valid(epoch):
                self.current = None
                continue
            if self.offset == 0:
                self.busy = True
                self.session.notice("playing", epoch, seconds=len(w) / 44100)
            n = min(frames - i, len(w) - self.offset)
            out[i : i + n, 0] = w[self.offset : self.offset + n]
            self.offset += n
            i += n
            if self.offset == len(w):
                self.current = None

    def close(self):
        self.stopped.set()
        if self.sink is not None:
            self.sink.close()
        if self.thread is not None:
            self.thread.join(1)


class Cancel(StoppingCriteria):
    def __init__(self, session, epoch):
        self.session = session
        self.epoch = epoch

    def __call__(self, input_ids, scores, **kwargs):
        return not self.session.valid(self.epoch)


from voicegate198 import Segmenter


class Duplex:
    def __init__(self, model, emit, real=True, record=None):
        self.m = model
        self.emit = emit
        self.epoch = 0
        self.pending = queue.Queue(maxsize=8)
        self.frames = queue.Queue(maxsize=128)
        self.audio = Player(self, real)
        self.detector = Segmenter(model)
        self.guard = threading.Lock()
        self.stop = threading.Event()
        self.history = []
        self.mic = None
        self.channel = 0
        self.record = record
        self.listen_epoch = None
        self.scene = None
        self.visual_pending = None
        self.threads = [
            threading.Thread(target=f, daemon=True) for f in [self.detect, self.compute]
        ]
        for t in self.threads:
            t.start()

    def notice(self, event, k=None, **fields):
        self.emit(dict(event=event, turn=k, at=time.monotonic(), **fields))

    def valid(self, k):
        return self.epoch == k and not self.stop.is_set()

    def interrupt(self, why="stop"):
        with self.guard:
            self.epoch += 1
            k = self.epoch
            self.audio.queue.clear()
        self.notice("interrupt", k, why=why, was_playing=self.audio.busy)
        return k

    def post(self, k, mode, value):
        while self.valid(k):
            try:
                self.pending.put_nowait((k, mode, value))
                break
            except queue.Full:
                try:
                    self.pending.get_nowait()
                except queue.Empty:
                    pass

    def text(self, text):
        if text.strip():
            self.post(self.interrupt("text"), "text", safe_text(text))

    def forget(self):
        self.post(self.interrupt("clear"), "clear", None)

    def offer(self, samples):
        try:
            self.frames.put_nowait((self.channel, samples.copy()))
        except queue.Full:
            self.notice("warning", message="Audio backlog. Incoming frames dropped.")

    def listen(self, on):
        if self.mic is not None:
            self.mic.close()
            self.mic = None
        self.channel += 1
        if on:

            def capture(data, n, info, status):
                if status:
                    self.notice("warning", message=str(status))
                if n == 512:
                    self.offer(data[:, 0])

            self.mic = physical().InputStream(
                samplerate=16000,
                channels=1,
                dtype="float32",
                blocksize=512,
                callback=capture,
            )
            self.mic.start()
        self.notice("microphone", on=on)

    def detect(self):
        channel = -1
        while not self.stop.is_set():
            try:
                c, w = self.frames.get(timeout=0.1)
            except queue.Empty:
                continue
            if c != self.channel:
                continue
            if c != channel:
                channel = c
                self.detector.reset()
            try:
                event, data = self.detector.push(w)
                if c != self.channel:
                    continue
                if event == "start":
                    self.listen_epoch = self.interrupt("voice")
                    self.notice("listening", self.listen_epoch)
                if event == "end" and self.valid(self.listen_epoch):
                    self.post(self.listen_epoch, "wave", data)
            except Exception as e:
                self.detector.reset()
                self.notice("error", message=str(e))

    def compute(self):
        while not self.stop.is_set():
            try:
                k, mode, value = self.pending.get(timeout=0.1)
            except queue.Empty:
                continue
            if not self.valid(k):
                continue
            try:
                if mode == "clear":
                    self.history.clear()
                    self.scene = None
                    self.notice("cleared", k)
                    continue
                if mode == "wave":
                    self.notice("decoding", k, seconds=len(value) / 16000)
                    value = self.m.transcribe(
                        torch.tensor(value, device="cuda")
                    ).strip()
                    if not self.valid(k):
                        continue
                    if not value:
                        self.notice("empty", k)
                        continue
                    value = safe_text(value)
                if mode == "scene":
                    self.visual_pending = value
                    self.forecast(k)
                    continue
                self.notice("input", k, text=value, source=mode)
                self.reply(k, value)
            except Exception as e:
                self.notice("error", k, message=type(e).__name__ + " " + str(e))

    def attach(self, path):
        self.post(self.interrupt("scene"), "scene", path)

    def design(self, k, text):
        if not re.match(
            r"^(?:please )?(?:imagine|draw|arrange|design|picture)\b", text.lower()
        ):
            return
        from capture193 import COLORS, SHAPES

        pattern = r"\b(" + "|".join(COLORS) + r")\s+(" + "|".join(SHAPES) + r")\b"
        pairs = re.findall(pattern, text.lower())
        if len(pairs) != 3:
            return
        import base64, io
        from PIL import Image
        from paint193 import pixels

        objects = [dict(color=a, shape=b) for a, b in pairs]
        rgb, info = self.m.imagine(
            text[:400], objects, ask="What color is on the left?", steps=2
        )
        if not self.valid(k):
            return
        sheet = Image.new("RGB", (720, 180))
        for i, frame in enumerate(rgb):
            sheet.paste(pixels(frame).resize((240, 180)), (i * 240, 0))
        buf = io.BytesIO()
        sheet.save(buf, format="PNG")
        summary = " ".join(
            name + " " + shape + " center " + str([round(v, 2) for v in xy])
            for (name, shape), xy in zip(pairs, info["plans"][-1])
        )
        self.scene = (
            "You have made three visual drafts. Your final internal plan uses normalized centers, positive x to the right, positive y down. "
            + summary
            + ". These are approximate. Describe the draft briefly in words."
        )
        self.notice(
            "design",
            k,
            png=base64.b64encode(buf.getvalue()).decode(),
            plans=info["plans"],
            latent_reads=info["words"],
        )

    def forecast(self, k):
        import av, base64, io
        from PIL import Image

        path = Path(self.visual_pending)
        self.visual_pending = None
        need(path.is_file(), "Choose a local clip")
        frames = []
        with av.open(str(path.resolve())) as c:
            need(
                abs(float(c.streams.video[0].average_rate) - 30) < 0.3,
                "Expected a 30 fps side-view drop",
            )
            for f in c.decode(video=0):
                frames.append(f.reformat(128, 72, format="rgb24").to_ndarray())
                if len(frames) == 11:
                    break
        need(len(frames) == 11, "Clip too short")
        x = np.stack(frames)[None]
        result = self.m.anticipate(x, audio=False)
        views = self.m.imagine_drop(x)
        if not self.valid(k):
            return
        p = result["peak_distribution"][0]
        t = 410 + 20 * int((p.cumsum(0) < 0.5).sum())
        preview = np.concatenate(
            [frames[-1], *(views[0].cpu().numpy() * 255 + 0.5).astype("uint8")], 1
        )
        image = Image.fromarray(preview).resize((768, 108))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        self.scene = (
            "A silent 11-frame observation of a falling object ends at 333 milliseconds. Your visual forecast estimates a peak sound near "
            + str(t)
            + " milliseconds from the start. This is uncertain. You have no reliable material or object label."
        )
        self.notice("scene", k, png=base64.b64encode(buf.getvalue()).decode(), peak=t)

    def say(self, k, s):
        if not self.valid(k) or not self.audio.enabled:
            return
        cleaned = pronounce(s)
        while cleaned and self.valid(k):
            cut = cleaned.rfind(" ", 0, 181) if len(cleaned) > 180 else len(cleaned)
            if cut <= 0:
                cut = 180
            clause = cleaned[:cut]
            cleaned = cleaned[cut:].strip()
            self.notice("rendering", k, text=clause)
            try:
                wav, _ = self.m.speak(clause, voice=1, steps=4, seed=7440)
                w = wav.detach().float().cpu().numpy().flatten()
                need(np.isfinite(w).all() and len(w) > 0, "Unstable voice")
                w = np.ascontiguousarray(
                    w * (0.86 / max(1.0, float(abs(w).max()))), dtype="f"
                )
                if self.valid(k):
                    if self.record:
                        self.record(k, clause, w)
                    self.audio.enqueue(k, w)
            except Exception as e:
                self.notice(
                    "warning",
                    k,
                    message="Speech synthesis or playback failed. " + str(e),
                )

    @torch.inference_mode()
    def reply(self, k, text):
        self.notice("thinking", k)
        arithmetic = self.m.calculation(text)
        if arithmetic is not None:
            self.notice("partial", k, text=arithmetic, overlap=False)
            self.say(k, arithmetic)
            answer = arithmetic
        else:
            self.design(k, text)
            if not self.valid(k):
                return
            prompt = "<|im_start|>system\nYou are Dory. Speak naturally in concise English. Use plain sentences without Markdown. Give the answer first. Limit replies to three short sentences."
            if self.scene:
                prompt += " " + self.scene
            prompt += "<|im_end|>\n"
            for u, a in self.history[-4:]:
                prompt += (
                    "<|im_start|>user\n"
                    + safe_text(u)
                    + "<|im_end|>\n<|im_start|>assistant\n"
                    + safe_text(a)
                    + "<|im_end|>\n"
                )
            prompt += (
                "<|im_start|>user\n"
                + text
                + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
            )
            ids = torch.tensor(
                [self.m.tokenizer.encode(prompt, add_special_tokens=False).ids],
                device="cuda",
            )
            runner = self

            class Chunks:
                def __init__(self):
                    self.prefill = True
                    self.ids = []
                    self.sent = 0
                    self.text = ""

                def put(self, value):
                    if self.prefill:
                        self.prefill = False
                        return
                    if not runner.valid(k):
                        return
                    tok = int(value.flatten()[0])
                    if tok in (2, 11):
                        return
                    self.ids.append(tok)
                    self.text = runner.m.tokenizer.decode(
                        self.ids, skip_special_tokens=True
                    )
                    runner.notice(
                        "partial", k, text=self.text, overlap=runner.audio.busy
                    )
                    unsaid = self.text[self.sent :]
                    if (
                        (
                            len(unsaid) > 10
                            and re.search(r"[.!?][\x22\x27]?\s*$", unsaid)
                        )
                        or (len(unsaid) > 85 and unsaid.endswith((",", ":", ";")))
                        or (len(unsaid) > 145 and " " in unsaid)
                    ):
                        n = len(unsaid) if len(unsaid) <= 145 else unsaid.rfind(" ")
                        if n > 0:
                            runner.say(k, unsaid[:n])
                            self.sent += n

                def end(self):
                    if runner.valid(k):
                        runner.say(k, self.text[self.sent :])

            streamer = Chunks()
            self.m.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=True,
                max_new_tokens=120,
                do_sample=False,
                pad_token_id=11,
                eos_token_id=[2, 11],
                streamer=streamer,
                stopping_criteria=StoppingCriteriaList([Cancel(self, k)]),
            )
            answer = streamer.text.strip()
        if self.valid(k):
            if answer:
                self.history = (self.history + [(text, answer)])[-4:]
            self.notice("answer", k, text=answer, arithmetic=arithmetic is not None)

    def close(self):
        self.stop.set()
        if self.mic is not None:
            self.mic.close()
        self.audio.close()
        for t in self.threads:
            t.join(12)
