import numpy as np
from safetensors.numpy import load_file


def profile(path, bank):
    d = load_file(str(path))
    m, s, y, k = np.load(bank)["spec"].T
    results = {}
    for tag, H in d.items():
        scores = []
        for i in range(4):
            train = (s == 0) & (m == i)
            val = (s == 1) & (m == i)
            t = H[train]
            v = H[val]
            dual = np.linalg.solve(
                t @ t.T + 0.01 * np.eye(len(t)), np.eye(10)[y[train]]
            )
            scores.append(int(np.sum((v @ t.T @ dual).argmax(1) == y[val])))
        results[tag] = scores
    return results


if __name__ == "__main__":
    import sys

    print(profile(*sys.argv[1:]))
