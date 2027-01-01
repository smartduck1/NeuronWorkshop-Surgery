from dissect198 import *


@torch.no_grad()
def diagnosis(m, path):
    hits = read(FLOW / "coupled/pose.json")["rows"]
    fresh, _, truth = collection(m, 1, 887781, 32)
    need(hits[0]["truth"] == truth, "poses drifted")
    data = load_file(FLOW / "inspected.safetensors", device="cuda")
    data["pose"] = fresh
    ro = load_file(FLOW / "coupled/weights.safetensors", device="cuda")["readout"]
    cases = {
        "pose": hits,
        "separate": read(FLOW / "coupled/separate/panel-results.json")["rows"],
    }
    for name in ("known", "fresh", "blind", "extra"):
        cases[name] = read(FLOW / f"coupled/{name}.json")
    from collections import Counter

    rows = []
    for name, table in cases.items():
        for r in table:
            if r["task"] != 1:
                continue
            segment = r.get("panel", name)
            signals = data[
                "new_poses"
                if segment == "replay_poses"
                else segment
                if segment in data
                else "independent"
            ]
            z = signals[:, 9:18] @ ro.T / 4
            for i, (a, b, g) in enumerate(zip(r["original"], r["current"], r["truth"])):
                if a == b:
                    continue
                order = z[i].argsort(descending=True)
                y = [NAMES[j] for j in order]
                status = "regression" if a == g else "gain" if b == g else "other"
                pred = "new" if b == y[0] else "old" if a == y[0] else "other"
                row = dict(
                    panel=name,
                    task=r["task"],
                    prompt=r["prompt"],
                    index=i,
                    base=a,
                    change=b,
                    gold=g,
                    pose=y,
                    raw=z[i].tolist(),
                    status=status,
                    witness=pred,
                )
                rows.append(row)
                if status == "regression":
                    log(row)
        log(
            name,
            Counter((r["status"], r["witness"]) for r in rows if r["panel"] == name),
        )
    write(path / "evidence.json", rows)
    save_file({"pose": fresh.cpu()}, path / "poses.safetensors")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.mkdir()
    diagnosis(assemble(), path)
