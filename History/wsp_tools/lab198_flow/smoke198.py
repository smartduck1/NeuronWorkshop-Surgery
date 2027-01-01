"""Exercise the real app and model over their local pipe. No sound devices or user data."""

from desk198 import *


def main():
    w = tk.Tk()
    w.withdraw()
    d = Desk(w)
    d.speaker = False
    events = []
    handler = d.event

    def record(e):
        events.append(e)
        handler(e)

    d.event = record

    def wait(name, timeout=220):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            w.update()
            for e in events:
                if e["event"] in ["error", "closed", "playing", "microphone"]:
                    raise RuntimeError(e)
                if e["event"] == name:
                    return e
            time.sleep(0.02)
        raise TimeoutError(name)

    try:
        d.start()
        print("ready", wait("ready")["digest"])
        d.field.insert(0, "what is 328 times 492?")
        d.submit()
        ans = wait("answer", 30)
        assert ans["text"] == str(328 * 492) and ans["arithmetic"]
        print("typed reply", ans["text"])
        d.send("clear")
        wait("cleared", 15)
        assert not d.words.get("1.0", "end").strip()
        print("cleared")
    finally:
        d.close()


if __name__ == "__main__":
    main()
