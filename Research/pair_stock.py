"""Replay the one fixed patch through stock T5, in another batch size. No scoring in this stage."""

from deep_data import arguments, digest_items
from deep_fit import install
from joint_capture import blocks
from pair_baselines import stock, test_panels
from pair_scan import after
from pair_trace import direct, material, patch
from prospective import build, grid, load
from study import file_hash, read, store
from verdict import check


def run(a):
    f = a.folder
    p = f / "transform"
    policy = p / "pair-policy.json"
    locked = file_hash(policy)
    old = patch(f)
    change = patch(f, "pair")
    tok, m, c, d = load(a)
    install(m, build(d, grid()["mix17"]))
    install(m, old)
    install(m, change)
    panels = blocks(f)
    fresh = test_panels(f)
    ds = {**fresh, **{k: panels[k] for k in read(policy)["guard"]}}
    for k, items in ds.items():
        dst = p / f"pair-stock-{k}.json"
        if dst.exists():
            check(read(dst)["lock"] == locked, "Different saved patch")
            continue
        data, w, key = material(f, k)
        check(key == digest_items(items), "Panel order")
        mat = after(after(w, old), change)
        z = direct(data, w, mat["wi"], mat["wo"])
        actual = stock(tok, m, c, items, 41)
        check(z.argmax(1).tolist() == actual, "Full replay mismatch")
        store(dst, {"lock": locked, "items": key, "votes": actual})
        print("Checked complete model", k, len(actual), flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
