"""End-to-end cold-load verification of the compiled file. Existing branches stay untouched."""

from mind195 import *
import audit195
from try195 import draw


def main():
    out = Path(sys.argv[1])
    out.mkdir()
    m = load_mind(WORK / "DoryMind")
    log("loaded", m.digest)
    draw(m, WORK / "request.json", out / "example")
    audit195.run(m, out / "photos")
    from test195 import evaluate

    evaluate(m, out / "imagine")


if __name__ == "__main__":
    main()
