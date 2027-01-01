"""Factor the effect of binary feedback out of old-label replay and teacher retention."""

from bench import execute
from votes import collect, fit


def run(base, data, seed):
    bundle = collect(base, data, seed)
    return {
        f"{zone}_{order}": fit(base, data, seed, bundle, order, True, 3, k, replay=True)
        for zone, k in [("local", 32), ("full", 256)]
        for order in ("replay_only", "true", "shuffled")
    }


if __name__ == "__main__":
    execute("combined", run)
