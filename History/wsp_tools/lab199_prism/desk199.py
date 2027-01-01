"""Local voice and text console. No network listener and no audio files written by the interactive session."""

import os, sys, json, queue, threading, subprocess, time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

SRC = Path(__file__).resolve().parent
GPU = Path(__import__("sys").executable)
LAUNCH = 'import sys,runpy;sys.path.insert(0,sys.argv[1]);sys.argv=sys.argv[2:];runpy.run_path(sys.argv[0],run_name="__main__")'
INK = "#172c36"
BASE = "#f1f5f4"
TEAL = "#006957"
SUB = "#49646c"


class Desk:
    def __init__(self, w):
        self.w = w
        w.title("Dory Prism   /   Voice lab")
        w.geometry("910x" + str(min(880, max(670, w.winfo_screenheight() - 100))))
        w.minsize(835, 650)
        w.configure(bg=BASE)
        self.session = None
        self.ready = False
        self.channel = queue.Queue()
        self.mic = False
        self.speaker = True
        self.k = 0
        self.partial = False
        self.loading = False
        top = tk.Frame(w, bg=INK, padx=24, pady=15)
        top.pack(fill="x")
        tk.Label(
            top, text="Dory Prism", fg="white", bg=INK, font=("Segoe UI Semibold", 21)
        ).pack(side="left")
        tk.Label(
            top,
            text="LOCAL   /   199",
            fg="#80dac4",
            bg=INK,
            font=("Segoe UI Semibold", 10),
        ).pack(side="right")
        body = tk.Frame(w, bg=BASE, padx=24, pady=15)
        body.pack(fill="both", expand=True)
        bar = tk.Frame(body, bg=BASE)
        bar.pack(fill="x")

        def btn(host, title, fn, accent=False):
            return tk.Button(
                host,
                text=title,
                font=("Segoe UI Semibold", 11),
                bg=TEAL if accent else "white",
                fg="white" if accent else INK,
                relief="flat",
                bd=0,
                command=fn,
                padx=13,
                pady=8,
                cursor="hand2",
            )

        self.load = btn(bar, "Load Dory", self.start, True)
        self.load.pack(side="left", padx=(0, 8))
        self.listen = btn(bar, "Mic off", self.switch)
        self.listen.pack(side="left", padx=(0, 8))
        self.sound = btn(bar, "Voice on", self.toggle)
        self.sound.pack(side="left", padx=(0, 8))
        self.stop = btn(bar, "Interrupt", lambda: self.send("stop"))
        self.stop.pack(side="left")
        self.clear = btn(bar, "Clear memory", lambda: self.send("clear"))
        self.clear.pack(side="right")
        self.drop = btn(bar, "Drop clip…", self.attach)
        self.drop.pack(side="right", padx=8)
        self.state = tk.StringVar(
            value="Ready to load. Use headphones before enabling the microphone."
        )
        tk.Label(
            body,
            textvariable=self.state,
            font=("Segoe UI", 11),
            anchor="w",
            fg=TEAL,
            bg=BASE,
        ).pack(fill="x", pady=10)
        self.image = tk.Label(body, bg=BASE)
        self.words = tk.Text(
            body,
            wrap="word",
            font=("Segoe UI", 12),
            bg="white",
            fg=INK,
            padx=16,
            pady=10,
            spacing3=6,
            bd=0,
            relief="flat",
            height=10,
            state="disabled",
        )
        self.words.pack(expand=True, fill="both")
        self.words.tag_configure(
            "name", foreground=TEAL, font=("Segoe UI Semibold", 10)
        )
        self.words.tag_configure("hint", foreground=SUB, font=("Segoe UI", 11))
        entry = tk.Frame(body, bg=BASE)
        entry.pack(fill="x", pady=12)
        self.field = tk.Entry(entry, font=("Segoe UI", 13), bd=0, fg=INK)
        self.field.pack(side="left", fill="x", expand=True, ipady=9)
        self.field.bind("<Return>", self.submit)
        self.go = btn(entry, "Send", self.submit, True)
        self.go.pack(side="right", padx=(10, 0))
        self.sensitive = tk.BooleanVar(value=True)
        self.boost = tk.Checkbutton(
            body,
            text="Preserve short commands  ·  Uncheck to suppress more background sounds",
            font=("Segoe UI", 10),
            bg=BASE,
            fg=SUB,
            variable=self.sensitive,
            command=lambda: self.send("sensitive", self.sensitive.get()),
        )
        self.boost.pack(anchor="w")
        self.immediate = tk.BooleanVar(value=False)
        self.fast = tk.Checkbutton(
            body,
            text="Interrupt immediately  ·  Leave off to keep listening while Dory speaks",
            font=("Segoe UI", 10),
            bg=BASE,
            fg=SUB,
            variable=self.immediate,
            command=lambda: self.send("immediate", self.immediate.get()),
        )
        self.fast.pack(anchor="w")
        tk.Label(
            body,
            text="Enter sends   ·   Escape interrupts   ·   English speech   ·   Last four completed replies in memory",
            font=("Segoe UI", 10),
            fg=SUB,
            bg=BASE,
            anchor="w",
        ).pack(fill="x")
        self.write(
            "LOCAL SESSION",
            "Load Dory to chat by typing. Turn on the mic for hands-free conversation. Dory listens during playback. It yields after a short pause or immediately with the option below. Use headphones to prevent feedback.\n\nTry “What is twenty three plus nineteen?” or “Imagine a red star on the left, a blue moon in the middle, and a green tree on the right.” Follow up with “What color is on the left?” For a whole scene, try “Dream of a blue ringed planet on the right” or “Dream freely”.",
            "hint",
        )
        self.enable(False)
        w.after(45, self.poll)
        w.protocol("WM_DELETE_WINDOW", self.close)
        w.bind("<Escape>", lambda e: self.send("stop"))

    def enable(self, active):
        self.ready = active
        for b in [
            self.listen,
            self.sound,
            self.stop,
            self.drop,
            self.clear,
            self.go,
            self.field,
            self.boost,
            self.fast,
        ]:
            b.config(state="normal" if active else "disabled")

    def write(self, name, msg, style="", partial=False):
        b = self.words
        b.config(state="normal")
        if self.partial and name == "DORY":
            b.delete("reply_start", "end-1c")
        else:
            b.insert("end", name + "\n", "name")
            b.mark_set("reply_start", "end-1c")
            b.mark_gravity("reply_start", "left")
        b.insert("end", msg + "\n\n", style)
        b.see("end")
        b.config(state="disabled")
        self.partial = partial

    def start(self):
        if self.session is not None:
            return
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_PROGRESS_BARS="1",
            PYTHONIOENCODING="utf-8",
            OMP_NUM_THREADS="3",
            MKL_NUM_THREADS="3",
            OPENBLAS_NUM_THREADS="2",
        )
        env.pop("PYTHONPATH", None)
        try:
            p = subprocess.Popen(
                [
                    str(GPU),
                    "-B",
                    "-u",
                    "-c",
                    LAUNCH,
                    str(SRC),
                    str(SRC / "worker199.py"),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf8",
                errors="replace",
                env=env,
                cwd=SRC,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except Exception as e:
            self.write("STARTUP", str(e))
            return
        self.session = p
        self.load.configure(text="Loading…", state="disabled")
        self.state.set(
            "Checking the local weights. Cold startup can take over a minute."
        )

        def read():
            last = ""
            for line in p.stdout:
                if line.startswith("DORY199 "):
                    try:
                        self.channel.put(json.loads(line[8:]))
                    except ValueError:
                        pass
                elif line.strip():
                    last = line.strip()[:240]
            self.channel.put(dict(event="closed", message=last))

        threading.Thread(target=read, daemon=True).start()

    def send(self, op, v=None):
        if self.session is None or (not self.ready and op != "close"):
            return
        try:
            self.session.stdin.write(json.dumps(dict(op=op, value=v)) + "\n")
            self.session.stdin.flush()
        except (BrokenPipeError, OSError):
            self.state.set("Model stopped.")

    def switch(self):
        self.send("mic", not self.mic)

    def toggle(self):
        self.speaker = not self.speaker
        self.send("audio", self.speaker)
        self.sound.config(text="Voice on" if self.speaker else "Voice off")

    def attach(self):
        path = filedialog.askopenfilename(
            title="Silent prefix from a drop recording",
            filetypes=[("Video", "*.mp4 *.mov *.mkv")],
        )
        if path:
            self.send("scene", path)

    def submit(self, *_):
        v = self.field.get().strip()
        if v and self.ready:
            self.send("send", v)
            self.field.delete(0, "end")

    def event(self, x):
        e = x["event"]
        k = x.get("turn")
        if k is not None and k < self.k:
            return
        if e == "ready":
            self.load.config(text="Loaded")
            self.enable(True)
            self.send("audio", self.speaker)
            self.send("immediate", self.immediate.get())
            self.send("sensitive", self.sensitive.get())
            self.state.set("Ready. Microphone off.")
            self.field.focus_set()
        elif e == "closed":
            self.enable(False)
            self.k = 0
            self.mic = False
            self.session = None
            self.listen.config(text="Mic off", bg="white", fg=INK)
            self.load.config(text="Load Dory", state="normal")
            self.state.set("Worker stopped. " + x.get("message", ""))
        elif e == "microphone":
            self.mic = x["on"]
            self.listen.config(
                text="Mic on" if self.mic else "Mic off",
                bg="#ad382f" if self.mic else "white",
                fg="white" if self.mic else INK,
            )
            self.state.set(
                "Listening. Use headphones. Click Mic on to stop."
                if self.mic
                else "Microphone off."
            )
        elif e == "interrupt":
            self.k = k
            self.partial = False
            self.state.set("Stopped." if x["why"] == "stop" else "Receiving input…")
        elif k is not None and k < self.k:
            return
        elif e == "input":
            self.write("YOU", x["text"])
        elif e == "partial":
            self.write("DORY", x["text"], partial=True)
        elif e == "answer":
            self.write("DORY", x["text"] or "[No answer]")
            self.state.set(
                "Reply complete. You can interrupt playback."
                if self.speaker
                else "Reply complete."
            )
        elif e == "preview":
            self.state.set("Hearing so far  ·  " + x.get("text", "")[:78])
        elif e in ("art", "scene", "design"):
            self.pic = tk.PhotoImage(data=x["png"])
            if e == "art" and self.w.winfo_height() < 810:
                self.pic = self.pic.subsample(2, 2)
            self.image.config(image=self.pic)
            self.image.pack(before=self.words, pady=5)
            if e == "art":
                self.write("NEURAL SKETCH", x.get("brief", ""), "hint")
                self.state.set("Draft ready. The scene can differ from the brief.")
            elif e == "design":
                self.write(
                    "VISUAL PLAN",
                    "First draft and two revisions. The plan can differ from the request.",
                    "hint",
                )
                self.state.set("Design ready.")
            else:
                self.write(
                    "DROP FORECAST",
                    "Observed frame on the left. Predicted peak around "
                    + str(x["peak"])
                    + " ms. Ask about the timing.",
                    "hint",
                )
                self.state.set(
                    "Clip ready. Actual future frames and audio were withheld."
                )
        elif e == "cleared":
            self.image.pack_forget()
            self.words.config(state="normal")
            self.words.delete("1.0", "end")
            self.words.config(state="disabled")
            self.state.set("Session memory cleared.")
        elif e in ["error", "warning"]:
            self.write(e.upper(), x["message"], "hint")
            self.state.set("Check the session message.")
        elif e in [
            "playing",
            "thinking",
            "decoding",
            "listening",
            "rendering",
            "empty",
        ]:
            self.state.set(
                dict(
                    playing="Speaking. You can interrupt.",
                    thinking="Thinking…",
                    decoding="Recognizing speech…",
                    listening="Hearing your voice…",
                    rendering="Preparing speech…",
                    empty="No words detected.",
                )[e]
            )

    def poll(self):
        try:
            for i in range(64):
                self.event(self.channel.get_nowait())
        except queue.Empty:
            pass
        finally:
            self.w.after(45, self.poll)

    def close(self):
        self.send("close")
        if self.session is not None:
            try:
                self.session.wait(1)
            except subprocess.TimeoutExpired:
                self.session.terminate()
        self.w.destroy()


if __name__ == "__main__":
    w = tk.Tk()
    if "--test" in sys.argv:
        w.withdraw()
    d = Desk(w)
    if "--test" in sys.argv:
        for x in [
            dict(event="ready"),
            dict(event="interrupt", turn=1, why="text"),
            dict(event="input", turn=1, text="Hello"),
            dict(event="partial", turn=1, text="Hi"),
            dict(event="answer", turn=1, text="Hello there."),
            dict(event="partial", turn=0, text="stale"),
        ]:
            d.event(x)
        assert "Hello there." in d.words.get(
            "1.0", "end"
        ) and "stale" not in d.words.get("1.0", "end")
        d.close()
    else:
        w.mainloop()
