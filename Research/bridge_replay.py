"""Load the packed matrices over the cautious parent and run stock T5 without uncompressed repair deltas."""

from cycle_fit import all_panels
from deep_data import arguments, digest_items
from deep_fit import install, restore_delta
from pair_baselines import stock
from precision_bridge import decode
from prospective import build, grid, load
from study import file_hash, read, store
from verdict import check


def replace(m, folder, entry):
    params = dict(m.named_parameters())
    change = decode(restore_delta(folder, entry))
    for name, tensor in change.items():
        check(
            params[name].shape == tensor.shape and params[name].dtype == tensor.dtype,
            "Wrong matrix",
        )
        params[name].copy_(tensor)


def run(a):
    f = a.folder
    p = f / "transform"
    info = read(p / "cycle-bridge.json")
    plan = read(p / "cycle-policy.json")
    panels = all_panels(f)
    tok, m, c, d = load(a)
    install(m, build(d, grid()["mix17"]))
    replace(m, f, info["weights"])
    lock = file_hash(p / "cycle-bridge.json")
    for k in [*plan["guard"], *plan["holdout"]]:
        path = p / f"cycle-packed-{k}.json"
        if path.exists():
            check(read(path)["lock"] == lock, "Wrong packed state")
            continue
        items = panels[k]
        prior = read(p / f"cycle-after-{k}.json")
        check(digest_items(items) == prior["items"], "Different panel")
        votes = stock(tok, m, c, items, 45)
        if k in plan["guard"]:
            check(
                all(votes[i] == prior["votes"][i] for i in plan["guard"][k]),
                "Export regression",
            )
        else:
            check(votes == info["views"][k], "Different packed replay")
        store(path, {"items": prior["items"], "lock": lock, "votes": votes})
        print("Verified packed matrix replay", k, len(votes), flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
