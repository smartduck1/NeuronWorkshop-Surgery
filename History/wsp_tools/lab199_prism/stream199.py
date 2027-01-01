"""Concurrent voice rendering, prefix recognition and text generation with stale-turn cancellation."""

from load199 import *
from stream198 import Duplex, pronounce, physical
from render192 import Tied, synth, condition, formatted, char_ids
from cortex196 import DorySense
import time, threading, queue, base64, io, re
import numpy as np
from paint193 import pixels
from PIL import Image


class Live(Duplex):
    def __init__(self, m, emit, real=True, record=None):
        self.tasks = queue.Queue(maxsize=6)
        self.early = queue.Queue(maxsize=1)
        self.active_speech = False
        self.receiving = False
        self.immediate = False
        self.taps = threading.local()
        self.exclusive = threading.Lock()
        self.view = None
        self.frames_seen = 0
        self._handles = [
            m.model.layers[j].register_forward_hook(self.capture) for j in [0, 19]
        ]
        torch.cuda.synchronize()
        super().__init__(m, emit, real=real, record=record)
        self.detector.threshold = 0.05
        for f in [self.render_loop, self.preview_loop]:
            worker = threading.Thread(target=f, daemon=True)
            self.threads.append(worker)
            worker.start()

    def capture(self, mod, args, out):
        h = getattr(self.taps, "h", None)
        if h is not None:
            h.append((out[0] if isinstance(out, tuple) else out).float().clone())

    def notice(self, event, k=None, **fields):
        if event == "partial":
            fields.update(
                receiving=self.receiving,
                rendering=self.active_speech,
                frames=self.frames_seen,
            )
        super().notice(event, k, **fields)

    def say(self, k, s):
        if not self.valid(k) or not self.audio.enabled:
            return
        s = pronounce(s)
        while s and self.valid(k) and self.audio.enabled:
            cut = len(s) if len(s) <= 180 else s.rfind(" ", 0, 181)
            if cut < 1:
                cut = 180
            try:
                self.tasks.put((k, s[:cut]), timeout=0.08)
            except queue.Full:
                continue
            s = s[cut:].strip()

    @torch.inference_mode()
    def speak(self, clause):
        tok = self.m.tokenizer
        ids = torch.tensor([char_ids(tok, formatted(clause))], device="cuda")
        with self.exclusive:
            self.taps.h = []
            try:
                h = self.m.model(input_ids=ids, use_cache=False).last_hidden_state
                states = self.taps.h
            finally:
                self.taps.h = None
        need(len(states) == 3, "concurrent activation capture drift")
        bank = self.m.weights()
        features = condition(
            [F.normalize(v, dim=-1) for v in states] + [h.float()], bank, "fitted"
        )
        wav, _ = synth(
            self.m.plan,
            bank,
            features,
            voice=1,
            steps=4,
            seed=7440,
            speed=1.0,
            shared=Tied(self.m),
        )
        w = wav.detach().float().cpu().numpy().flatten()
        need(np.isfinite(w).all() and len(w) > 0, "invalid speech samples")
        return np.ascontiguousarray(
            w * (0.86 / max(1.0, float(abs(w).max()))), dtype="f"
        )

    def render_loop(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            while not self.stop.is_set():
                try:
                    k, s = self.tasks.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    if not self.valid(k) or not self.audio.enabled:
                        continue
                    self.notice("rendering", k, text=s)
                    self.active_speech = True
                    w = self.speak(s)
                    if not self.valid(k) or not self.audio.enabled:
                        continue
                    if self.record:
                        self.record(k, s, w)
                    self.audio.enqueue(k, w)
                    self.notice("rendered", k, samples=len(w))
                except Exception as err:
                    self.notice(
                        "warning", k, message="Voice output failed. " + str(err)
                    )
                finally:
                    self.active_speech = False
                    self.tasks.task_done()

    def preview_loop(self):
        with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
            while not self.stop.is_set():
                try:
                    k, c, w = self.early.get(timeout=0.1)
                except queue.Empty:
                    continue
                if not self.valid(k) or c != self.channel:
                    continue
                try:
                    self.notice("preview_start", k, overlap=self.audio.busy)
                    temp = DorySense.transcribe(self.m, torch.tensor(w, device="cuda"))
                    if self.valid(k) and c == self.channel and self.receiving:
                        self.notice("preview", k, text=temp, overlap=self.audio.busy)
                except Exception as err:
                    self.notice(
                        "warning",
                        k,
                        message="Interim speech recognition failed. " + str(err),
                    )

    def detect(self):
        chan = -1
        next_preview = 0
        while not self.stop.is_set():
            try:
                c, w = self.frames.get(timeout=0.1)
            except queue.Empty:
                continue
            if c != self.channel:
                continue
            if c != chan:
                self.detector.reset()
                chan = c
                self.receiving = False
            try:
                event, x = self.detector.push(w)
                self.frames_seen += 1
                if c != self.channel:
                    continue
                if event == "start":
                    self.listen_epoch = (
                        self.interrupt("voice") if self.immediate else self.epoch
                    )
                    self.receiving = True
                    next_preview = 31
                    self.notice("listening", self.listen_epoch, overlap=self.audio.busy)
                if (
                    self.receiving
                    and self.valid(self.listen_epoch)
                    and len(self.detector.parts) >= next_preview
                ):
                    next_preview += 52
                    try:
                        self.early.put_nowait(
                            (self.listen_epoch, c, np.concatenate(self.detector.parts))
                        )
                    except queue.Full:
                        pass
                if event == "end":
                    self.receiving = False
                    if self.valid(self.listen_epoch):
                        k = (
                            self.listen_epoch
                            if self.immediate
                            else self.interrupt("voice")
                        )
                        self.post(k, "wave", x)
            except Exception as err:
                self.receiving = False
                self.detector.reset()
                self.notice("error", message=str(err))

    def listen(self, on):
        self.receiving = False
        super().listen(on)

    def forget(self):
        self.view = None
        super().forget()

    def forecast(self, k):
        self.view = None
        super().forecast(k)

    @torch.inference_mode()
    def reply(self, k, text):
        if self.view is not None and len(text) <= 300:
            with self.exclusive:
                q = self.m.link199.route(self.m, text)
                if q is not None:
                    result = self.m.inspect_latent(self.view, text)[0]
                    if not self.valid(k):
                        return
                    self.notice("partial", k, text=result, overlap=self.audio.busy)
                    self.say(k, result)
                    self.notice("answer", k, text=result, grounded=True)
                    self.history = (self.history + [(text, result)])[-4:]
                    return
        super().reply(k, text)

    def design(self, k, text):
        if not re.match(
            r"^(?:please )?(?:imagine|draw|arrange|design|picture|dream|paint)\b",
            text.lower(),
        ):
            return
        pairs = re.findall(
            r"\b(" + "|".join(COLORS) + r")\s+(" + "|".join(SHAPES) + r")\b",
            text.lower(),
        )
        with self.exclusive:
            if len(pairs) == 3:
                objects = [dict(color=a, shape=b) for a, b in pairs]
                rgb, z, plan = self.m.compose_design(text[:400], objects)
                if not self.valid(k):
                    return
                self.view = z[-1:].clone()
                sheet = Image.new("RGB", (720, 180))
                for j, frame in enumerate(rgb):
                    sheet.paste(pixels(frame).resize((240, 180)), (240 * j, 0))
                self.scene = "You composed a small draft of three colored shapes. Answer briefly. The user may now ask about the drawing."
                event = "design"
            else:
                from art199 import compose

                prompt = (
                    compose(self.m)
                    if text.lower().strip(" .!?")
                    in ["dream", "dream freely", "surprise me with a dream"]
                    else text[:400]
                )
                rgb, details = self.m.dream(
                    prompt, seed=20265 + k, width=640, height=320
                )
                if not self.valid(k):
                    return
                self.view = None
                sheet = pixels(rgb)
                self.scene = (
                    "A neural sketch was attempted for this brief. Describe the idea briefly without claiming exact visual details. "
                    + prompt.replace("<|", "< |")
                )
                event = "art"
        buf = io.BytesIO()
        sheet.save(buf, format="PNG")
        self.notice(
            event,
            k,
            png=base64.b64encode(buf.getvalue()).decode(),
            brief=prompt if event == "art" else text,
        )

    def close(self):
        super().close()
        for h in self._handles:
            h.remove()
