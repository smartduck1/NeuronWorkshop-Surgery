from base197 import *
from load196 import load_sense

if __name__ == "__main__":
    m = load_sense()
    from rescue197 import experiment

    experiment(m, Path(sys.argv[1]))
