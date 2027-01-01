"""Use the local, integrated checkpoint on a single self-contained brief."""

from mind195 import *
import argparse


def draw(m, brief, dest):
    data = read(brief)
    need(
        set(data) <= set(("direction", "objects", "ask", "steps")),
        "unknown request keys",
    )
    need(not dest.exists(), "choose an empty destination name")
    rgb, report = m.imagine(**data)
    dest.mkdir(parents=True)
    for i, x in enumerate(rgb):
        save_image(x, dest / f"pass{i}.png")
    write(dest / "trace.json", report)
    log(str(dest), report["words"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=WORK / "DoryMind")
    opts = parser.parse_args()
    need(
        opts.request.is_file() and not opts.out.exists(),
        "missing brief or existing directory",
    )
    draw(load_mind(opts.model), opts.request, opts.out)
