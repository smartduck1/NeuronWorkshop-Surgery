"""Independent CPU verification. Recompute decisions from recorded token IDs, inspect tensors and enforce split isolation."""

from panel200 import *
from tokenizers import Tokenizer


def verify(out, folder):
    protocol = read(out / "protocol.json")
    summary = read(out / "summary.json")
    lock = protocol["panel"]
    path = LAB200 / "paired/panel.safetensors"
    need(
        sha(path) == lock["panel"] and lock["parent"] == protocol["parent"] == HASH200,
        "wrong panel or parent",
    )
    d = load_file(path)
    _, _, photos, records = inputs()
    seen = [set() for _ in range(3)]
    images = photos["image"]
    for split in ("train", "dev", "test"):
        pair = d[split + "_images"]
        voice = d[split + "_voices"]
        classes = torch.tensor(photos["label"][pair.numpy()]).long()
        side = torch.tensor([records[int(k)]["label"] for k in voice])
        need(
            torch.equal(pair[::2], pair[1::2])
            and torch.equal(side, torch.arange(len(side)) % 2),
            "pair mismatch",
        )
        need(
            torch.equal(classes[torch.arange(len(side)), side], d[split + "_target"]),
            "targets",
        )
        hashes = {
            __import__("hashlib").sha256(images[i].tobytes()).hexdigest()
            for i in set(pair.flatten().tolist())
        }
        source = [records[int(i)] for i in voice]
        for visited, items in zip(
            seen,
            (
                hashes,
                {r["digest"] for r in source},
                {Path(r["key"]).name.split("_nohash_")[0] for r in source},
            ),
        ):
            need(
                not visited.intersection(items),
                "repeated content or speaker across splits",
            )
            visited.update(items)
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    words = [
        tok.encode(" " + name, add_special_tokens=False).ids for name in lock["classes"]
    ]
    need(all(len(ids) == 1 for ids in words), "word encoding")
    truth = torch.tensor(words).flatten()[d["test_target"]]
    for name in protocol["arms"]:
        record = read(out / (name + ".json"))
        got = torch.tensor(record["tokens"])
        need(
            len(got) == len(truth)
            and [tok.decode([i], skip_special_tokens=False) for i in got.tolist()]
            == record["words"],
            "wrong tokens",
        )
        ok = got == truth
        metrics = summary["arms"][name]
        need(
            metrics == record["stats"]
            and int(ok.sum()) == metrics["hits"]
            and int(ok.view(-1, 2).all(1).sum()) == metrics["pairs"],
            "summary mismatch",
        )
    need(
        read(out / "parent.json") == read(out / "restored.json")
        and summary["rollback"],
        "failed rollback",
    )
    for name, digest in protocol["weights"].items():
        need(digest == sha(LAB200 / name / "weights.safetensors"), "checkpoint drift")
    info = read(folder / "experiment.json")
    arm = next(
        k for k in ("steady_woven", "woven") if info["delta"] == protocol["weights"][k]
    )
    need(info["parent"] == HASH200, "bad baked receipt")
    s = load_file(LAB200 / arm / "weights.safetensors")
    idx = load_file(LAB200 / "woven/lineage.safetensors")
    n = 0
    with (
        safe_open(folder / "model.safetensors", framework="pt") as baked,
        safe_open(PARENT200 / "model.safetensors", framework="pt") as src,
    ):
        j = 7168
        for source, tag, start, end in [
            ("vision.encoder.layers.22.mlp.", "eye", 0, 1024),
            ("vision.encoder.layers.22.mlp.", "eye", 1024, 2048),
            ("sense.whisper.model.encoder.layers.3.", "ear", 2048, 2432),
        ]:
            select = idx[tag]
            a = src.get_tensor(source + "fc1.weight")[select].half()
            b = src.get_tensor(source + "fc2.weight")[:, select].half()
            n += a.numel() + b.numel()
            need(
                torch.equal(
                    a,
                    baked.get_tensor("backbone.layers.3.mixer.up_proj.weight")[
                        j : j + len(a), start:end
                    ],
                ),
                "first projection changed",
            )
            need(
                torch.equal(
                    b,
                    baked.get_tensor("backbone.layers.3.mixer.down_proj.weight")[
                        start:end, j : j + len(a)
                    ],
                ),
                "second projection changed",
            )
            j += len(a)
        for i in (3, 7, 33, 34):
            k = "backbone.layers." + str(2 * i + 1) + ".mixer."
            selected = s[str(i) + ".indices"]
            for t in [
                "up_proj.weight",
                "down_proj.weight",
                "gate_proj.weight",
                "suv_up",
                "suv_gate",
            ]:
                old = src.get_tensor(k + t).half()
                new = baked.get_tensor(k + t)
                mask = torch.ones(7168, dtype=torch.bool)
                mask[selected] = False
                dim = int(t == "down_proj.weight")
                other = torch.where(mask)[0]
                need(
                    torch.equal(
                        old.index_select(dim, other), new.index_select(dim, other)
                    ),
                    "unintended change",
                )
                if i in (3, 7) and dim:
                    need(torch.equal(old, new), "host output columns changed")
                if t in ("gate_proj.weight", "up_proj.weight"):
                    need((old[selected] != new[selected]).any(1).all(), "empty edit")
                need(
                    torch.equal(new.index_select(dim, selected), s[str(i) + "." + t]),
                    "bad baked edit",
                )
        need(
            torch.equal(
                src.get_tensor("lm_head.weight"), baked.get_tensor("lm_head.weight")
            ),
            "output head drift",
        )
        need(
            torch.equal(
                src.get_tensor("lm_head.logit_scale"),
                baked.get_tensor("lm_head.logit_scale"),
            ),
            "logit scale drift",
        )
    result = dict(
        copied_fp16_entries=n,
        unchanged_host_write_columns=30,
        rewired_host_neurons=50,
        arms=len(protocol["arms"]),
        verified_rollback=True,
        disjoint_examples_and_speakers=True,
        head_unchanged=True,
    )
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    result = verify(Path(sys.argv[1]), Path(sys.argv[2]))
    if len(sys.argv) > 3:
        write(Path(sys.argv[3]), result)
