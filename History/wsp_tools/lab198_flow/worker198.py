"""Run the combined network behind the local desktop client using private parent-child pipes."""

import sys, json, threading, traceback
from load198 import *
from stream198 import Duplex, physical


def main():
    write_lock = threading.Lock()

    def event(v):
        with write_lock:
            print("DORY198 " + json.dumps(v, ensure_ascii=True), flush=True)

    event(dict(event="loading"))
    m = load_flow()
    session = Duplex(m, event)
    event(dict(event="ready", digest=m.digest))
    try:
        for line in sys.stdin:
            try:
                q = json.loads(line)
                op = q["op"]
                if op == "close":
                    break
                if op == "send":
                    session.text(q["value"])
                elif op == "stop":
                    session.interrupt()
                elif op == "clear":
                    session.forget()
                elif op == "scene":
                    session.attach(q["value"])
                elif op == "mic":
                    session.listen(bool(q["value"]))
                elif op == "audio":
                    session.audio.enabled = bool(q["value"])
                elif op == "sensitive":
                    session.detector.threshold = 0.05 if q["value"] else 0.75
            except Exception as e:
                event(dict(event="error", message=str(e)))
    finally:
        session.close()


if __name__ == "__main__":
    main()
