"""Cold-load the single checkpoint and validate the exact paths and interventions from that instance."""

from load196 import *


def main(dest):
    dest.mkdir()
    m = load_sense()
    log("loaded", m.digest)
    from bench196 import battery

    battery(m, dest)
    from stage196 import showcase

    showcase(m, dest / "demo")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
