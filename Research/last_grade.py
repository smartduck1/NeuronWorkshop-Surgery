"""Grade sealed forecasts. Only this last stage receives the held-out answers."""

import numpy as np
from deep_data import arguments, digest_items, roster, rows
from risk import grades
from safetensors.torch import load_file
from study import file_hash, read, store
from verdict import check, grade, joined, metrics


def run(a):
    folder = a.folder
    p = folder / "transform"
    files = [
        "future-forecast",
        "byte-forecast",
        "future-actual",
        "future-sweep",
        "second-policy",
        "byte-policy",
    ]
    hashes = {name: file_hash(p / (name + ".json")) for name in files}
    store(p / "last-seal.json", hashes)
    parts = roster(folder)
    table = read(p / "future-forecast.json")
    b = read(p / "byte-forecast.json")
    policy = read(p / "second-policy.json")["policy"]
    settings = read(p / "byte-policy.json")["settings"]
    check(
        table["policy"] == hashes["second-policy"]
        and table["items"] == digest_items(parts["future"]),
        "Mismatched trial",
    )
    check(
        b["lock"] == hashes["byte-policy"]
        and b["prefixes"] == read(p / "byte-fresh-inputs.json")["x"],
        "Mismatched prefixes",
    )
    for k, v in (("actual", "endpoints"), ("sweep", "results")):
        result = read(p / f"future-{k}.json")
        check(
            result["lock"] == file_hash(p / "future-preview.json")
            and all(x["mismatch"] == 0 for x in result[v].values()),
            "Verification failed",
        )
    labels = {i: int(y) - 1 for i, _, y in rows(folder, "test")}
    truth = [labels[i] for i, _ in parts["future"]]
    s = grade(table, truth, policy)
    standalone = {}
    for k in ["blind", "reserve", "future"]:
        data = read(folder / f"external/{k}-lexical.json")
        check(data["items"] == digest_items(parts[k]), "Different lexical inputs")
        actual = [labels[i] for i, _ in parts[k]]
        standalone[k] = int(np.sum(np.array(data["scores"]).argmax(1) == actual))
    lock = file_hash(p / "last-seal.json")
    store(
        p / "future-scored.json", {"lock": lock, "scores": s, "standalone": standalone}
    )
    d = joined([table], [s], policy)
    print("Topic baseline", d["base"], "lexical standalone", standalone)
    print(d["plans"])
    for k, m in d["methods"].items():
        print(k, m["matrix"], m["loss"], m["brier"])
    y = load_file(str(p / "cache/fresh-actual.safetensors"))["target"].numpy()
    t = grades(np.array(b["old"]), np.array(b["new"]), y[np.array(b["pos"])]).tolist()
    results = {k: metrics(q, t, settings) for k, q in b["prob"].items()}
    store(p / "byte-scored.json", {"lock": lock, "truth": t, "methods": results})
    print("Character switches", len(t), [t.count(k) for k in range(3)])
    for k, m in results.items():
        print(k, m["matrix"], m["loss"], m["brier"])


if __name__ == "__main__":
    run(arguments(__doc__))
