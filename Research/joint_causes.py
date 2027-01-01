"""Post-test attribution for a coupled edit. Score each isolated intervention and both together."""

import torch
from deep_data import arguments
from deep_fit import restore_delta
from joint_fit import IN, OUT
from study import file_hash, read, store
from verdict import check


def run(a):
    f = a.folder
    p = f / "transform"
    meta = read(p / "joint-input-reserve2.json")
    data = restore_delta(f, meta["record"])
    w = restore_delta(f, meta["model"])
    patch = restore_delta(f, read(p / "joint-policy.json")["weights"])
    actual = read(p / "joint-stock-reserve2.json")["actual"]
    results = {}
    for n in range(4):
        feats = torch.relu(data["x"] @ (w["wi"] + (patch[IN] if n & 1 else 0)).T)
        h = data["h"] + feats @ (w["wo"] + (patch[OUT] if n & 2 else 0)).T
        logits = h @ w["head"].T
        results[str(n)] = logits.argmax(1).tolist()
    check(
        results["0"] == actual["cautious"] and results["3"] == actual["joint"],
        "Endpoint changed",
    )
    store(
        p / "joint-causes.json",
        {"lock": file_hash(p / "joint-stock-reserve2.json"), "votes": results},
    )
    print("Checked endpoints", len(results["3"]))


if __name__ == "__main__":
    run(arguments(__doc__))
