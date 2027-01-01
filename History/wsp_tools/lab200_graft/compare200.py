"""Paired arms with a single frozen host and exact rollback between fits."""

from literal200 import *
from check200 import unrelated


def compare(names):
    host = load_host(PARENT200)
    m, tok = host
    d = dataset()
    text = unrelated(tok)[:36]
    base = capture(m, text, [], True, 6, True)["ids"]
    for name in names:
        if Path(name).exists():
            state = patch(name)
        else:
            state = main(
                argparse.Namespace(
                    eye=2048,
                    ear=1024,
                    literal_gain=3.0 if "pure" in name else 1.4,
                    strength=0.0 if "pure" in name else 4.0,
                    random="null" in name,
                    readreg=0.14,
                    out=name,
                ),
                host,
            )
        meta = read(Path(name) / "surgery.json")
        for key in ["intact", "fc1", "fc2", "fitted"]:
            if "pure" in name and key in ("fitted", "fc2"):
                continue
            if "null" in name and key != "intact":
                continue
            undo = operate(
                m, state if key == "intact" else rectangle_cut(state, meta, key)
            )
            if key == "intact":
                answer = capture(m, text, [], True, 6, True)["ids"]
                log("text changes", int(base.ne(answer).sum()), len(base))
            pred = respond(m, d["dev_x"])
            log("compare", name, key, score(pred, word_ids(tok), d, "dev"))
            restore(m, undo)


if __name__ == "__main__":
    compare(sys.argv[1:])
