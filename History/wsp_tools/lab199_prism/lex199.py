"""Token-level evidence from Dory's embedding matrix on a small training vocabulary. Fit on CPU."""

from base199 import *
from bridge199 import linear, F, torch, save_file
from safetensors import safe_open
from tokenizers import Tokenizer


def train(out):
    out.mkdir()
    vocab = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    with safe_open(SOURCE / "model.safetensors", framework="pt") as f:
        emb = f.get_tensor("backbone.embeddings.weight")
        head = f.get_tensor("lm_head.weight")
        rows = []
        length = []
        for color in "red orange yellow green teal blue purple pink".split():
            ids = vocab.encode(" " + color, add_special_tokens=False).ids
            need(len(ids) <= 2, "unsupported color length")
            length.append(len(ids))
            rows.append(head[[ids[0], ids[-1]]].float())
        decoder = F.normalize(torch.stack(rows), dim=-1)
        words = [
            "left leftmost west leftward",
            "center middle central centre centered centermost",
            "right rightmost east rightward",
            "top upper highest uppermost above northern northernmost",
            "bottom lower lowest lowermost below southern southernmost",
            "color colour shade hue colored coloured tint coloration",
            "shape margin boundary edge space position distance number name closer closest width height size many why where direction larger smaller count move side to in on does figure object from what is there the of this and that symbol tell here between show answer drawing at please picture away object location field appear painted part diagram see view which far looks most first last how you one facing item illustration describe me",
        ]
        cues = {}
        for i, row in enumerate(words):
            for word in row.split():
                for v in (word, " " + word):
                    ids = vocab.encode(v, add_special_tokens=False).ids
                    if len(ids) == 1:
                        cues[ids[0]] = i
        x = F.normalize(emb[list(cues)].float())
        w, b = linear(x, F.one_hot(torch.tensor(list(cues.values())), 7), 0.02)
        state = {
            "lex.weight": w,
            "lex.bias": b,
            "dictionary": decoder,
            "length": torch.tensor(length),
        }
        save_file(state, out / "weights.safetensors")
        write(
            out / "lock.json",
            dict(
                source=ARCHIVE,
                weights=sha(out / "weights.safetensors"),
                words=words,
                code=sha(__file__),
            ),
        )
        probe = read(STUDY / "bridge/probe.json")
        for r in probe:
            ids = vocab.encode(r["text"].lower(), add_special_tokens=False).ids
            s = F.linear(F.normalize(emb[ids].float()), w, b).amax(0)
            side = s[:5].topk(2)
            decision = (
                int(side.indices[0])
                if float(side.values[0]) > 0.6
                and float(side.values[1]) < 0.55
                and s[5] > 0.55
                else 5
            )
            if decision != r["target"]:
                print(r["text"], s.tolist(), decision)
            r["corrected"] = decision
        print("lexical", sum(r["target"] == r["corrected"] for r in probe), len(probe))
        write(out / "probe.json", probe)


if __name__ == "__main__":
    train(Path(sys.argv[1]))
