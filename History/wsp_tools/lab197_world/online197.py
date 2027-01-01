"""Run prospective public-stream checks after model freeze. A segment is scored as soon as it arrives."""

from live197 import *
from base197_live import collect
import threading, time


def validate(folder, src, dest):
    lock = read(folder / "lock.json")
    need(sha(folder / "weights.safetensors") == lock["weights"], "bad frozen weights")
    block = layer196()
    model = Motion()
    model.load_state_dict(load_file(folder / "weights.safetensors"))
    model.eval().cuda()
    thread = threading.Thread(target=collect, args=(src, 6))
    thread.start()
    seen = set()

    class Arrival:
        def __init__(self):
            self.done = False

        def __iter__(self):
            if self.done:
                yield from sorted(src.glob("*.ts"))
                return
            while True:
                queue = sorted(src.glob("*.ts"))
                for f in queue:
                    if f.name in seen:
                        continue
                    need(
                        f.name not in read(folder / "protocol.json")["training"],
                        "repeated segment",
                    )
                    seen.add(f.name)
                    time.sleep(0.1)
                    log("scoring", f.name)
                    yield f
                if not thread.is_alive():
                    break
                time.sleep(0.25)
            self.done = True

    stream(block, model, Arrival(), dest, lock)
    thread.join()


if __name__ == "__main__":
    validate(*map(Path, sys.argv[1:]))
