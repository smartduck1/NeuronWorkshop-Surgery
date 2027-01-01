"""Contrast ablation with retaining a second copy of selected native responses."""

from check200 import *


@torch.no_grad()
def localize(m, tok, state, d, out):
    x = unrelated(tok)[:52]
    keys = groups(state)
    base = capture(m, x, keys, True, 6, True)
    report = {}
    for i in keys:
        s = section(state, i)
        g = (base[f"b{i}v0"].cuda() @ s["gate_proj.weight"].cuda().T) * (
            s["suv_gate"].cuda() * 2560**0.5
        )
        drive = g.max(1).values.float()
        r = dict(
            maximum=float(drive.max()),
            positive=int((drive > 0).sum()),
            nonzero=int((drive > -17).sum()),
        )
        if "indices" in s:
            mlp = m.model.layers[i].mlp
            r["down_same"] = bool(
                torch.equal(
                    s["down_proj.weight"], mlp.down_proj.weight[:, s["indices"]].cpu()
                )
            )
        log("gate", i, r)
        report[str(i)] = r
    for name, keep in [
        ("transplant_only", [1]),
        ("early", [1, 3, 7]),
        ("late", [33, 34]),
        ("native", keys),
        ("copy_early", [3, 7]),
        ("copy_late", [33, 34]),
        ("copy_all", keys),
    ]:
        alternative = (
            {
                k: v
                for k, v in state.items()
                if not k.endswith(".indices") or int(k.split(".")[0]) not in keep
            }
            if name.startswith("copy")
            else {k: v for k, v in state.items() if int(k.split(".")[0]) in keep}
        )
        undo = operate(m, alternative)
        ids = capture(m, x, [], True, 6, True)["ids"]
        pred = (
            respond(m, d["dev_x"])
            if name in ["native", "copy_all", "copy_early", "copy_late"]
            else None
        )
        report[name] = dict(
            changed=int(base["ids"].ne(ids).sum()),
            n=len(ids),
            dev=score(pred, word_ids(tok), d, "dev") if pred is not None else None,
        )
        log(name, report[name])
        restore(m, undo)
    write(out, report)


if __name__ == "__main__":
    localize(*load_host(PARENT200), patch(sys.argv[1]), dataset(), Path(sys.argv[2]))
