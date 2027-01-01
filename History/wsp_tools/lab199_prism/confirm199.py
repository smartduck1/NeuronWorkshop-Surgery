from release199 import *
from replay199 import run as rerun

if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir()
    m = candidate()
    log("verifying", m.digest)
    rerun(m, root / "replay")
    from holdout199 import run

    run(m, root)
