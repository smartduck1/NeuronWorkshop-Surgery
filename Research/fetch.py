"""Retrieve only the public research corpus and check its pinned digest."""

from study import corpus, setup

if __name__ == "__main__":
    corpus(setup(__doc__), download=True)
