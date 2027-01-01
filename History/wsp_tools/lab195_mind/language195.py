"""Capture actual native hidden states. Inputs contain English instructions without coordinates."""

from base195 import *
from studio194 import *
from safetensors.torch import save_file


@torch.no_grad()
def represent(m, strings):
    seq = [m.tokenizer.encode(t, add_special_tokens=False).ids for t in strings]
    all_features = []
    for i in range(0, len(seq), 12):
        part = seq[i : i + 12]
        n = max(map(len, part))
        tokens = torch.tensor([p + [11] * (n - len(p)) for p in part], device="cuda")
        lengths = torch.tensor(list(map(len, part)), device="cuda")
        seen = []

        def tap(mod, args, h):
            seen.append(h)

        hook = m.model.layers[19].register_forward_hook(tap)
        try:
            result = m.model(input_ids=tokens, use_cache=False).last_hidden_state
        finally:
            hook.remove()
        need(len(seen) == 2, "recurrence changed")
        mask = torch.arange(n, device="cuda")[None, :] < lengths[:, None]

        def pooled(h):
            return F.normalize((h.float() * mask[:, :, None]).sum(1))

        all_features.append(
            torch.cat(
                [
                    pooled(seen[0]),
                    pooled(seen[1]),
                    pooled(result),
                    F.normalize(result[torch.arange(len(part)), lengths - 1].float()),
                ],
                1,
            )
        )
    return torch.cat(all_features)


def capture(dest):
    need(not dest.exists(), "new file required")
    m = load_studio(PARENT)
    sets = read(WORK / "augmented/phrases.json")
    weights = {}
    for name, rows in zip(["train", "dev", "new"], sets):
        weights[name] = represent(m, [z["text"] for z in rows])
        log(name, weights[name].shape)
    save_file(
        weights,
        dest,
        metadata={"parent": m.digest, "prompts": sha(WORK / "augmented/phrases.json")},
    )


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
