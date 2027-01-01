"""Extract and check a local Supertonic donor once. Strip both character tables and lower the remaining fixed operations to Torch."""

from machine192 import *
from safetensors.torch import save_file, load_file
from safetensors import safe_open
import onnx as on
import struct, time

FILES = {
    "length": "duration_predictor.int8.onnx",
    "text": "text_encoder.int8.onnx",
    "flow": "flow.onnx",
    "wave": "wave.onnx",
}


def tensor(a):
    return torch.from_numpy(on.numpy_helper.to_array(a).copy())


def one(name, path, book):
    graph = on.load(str(path)).graph
    constants = {w.name: tensor(w) for w in graph.initializer}
    steps = []
    for node in graph.node:
        kind = node.op_type
        attr = {a.name: on.helper.get_attribute_value(a) for a in node.attribute}
        attr = {k: v.decode() if isinstance(v, bytes) else v for k, v in attr.items()}
        src, dest = list(node.input), list(node.output)
        if kind == "Constant":
            constants[dest[0]] = tensor(attr["value"])
            continue
        if kind == "ConstantOfShape":
            fill = tensor(attr["value"]) if "value" in attr else torch.tensor([0.0])
            attr = dict(fill=fill.item(), dtype=str(fill.dtype).split(".")[-1])
        if kind == "Gather" and "text_ids" in src:
            need("char_embedder.weight" in src[0], "wrong embedding")
            book[name] = constants[src[0]].float()
            steps.append(("Alias", {}, ["chars"], dest))
            continue
        if all(k in constants or not k for k in src):
            z = op(kind, attr, [constants.get(k) for k in src])
            for k, v in zip(dest, (z,) if isinstance(z, torch.Tensor) else z):
                constants[k] = v
        else:
            steps.append((kind, attr, src, dest))
    renames = {y[0]: "chars" for kind, _, _, y in steps if kind == "Alias"}
    steps = [
        [kind, attr, [renames.get(v, v) for v in src], dest]
        for kind, attr, src, dest in steps
        if kind != "Alias"
    ]
    used = {v for _, _, src, _ in steps for v in src}
    choices = {
        k: "speech." + name + "." + str(i)
        for i, k in enumerate(sorted(used.intersection(constants)))
    }
    w = {dest: constants[src].contiguous().clone() for src, dest in choices.items()}
    need(not any("char_embedder.weight" in k for k in choices), "unremoved dictionary")
    result = graph.output[0].name
    return dict(
        name=name,
        steps=steps,
        result=result,
        constant=choices,
        release=release(steps, result),
    ), w


def compile(root, states, out):
    need(not out.exists(), "choose fresh compilation folder")
    for name, checksum in read(root / "donor.json").items():
        need(sha(root / name) == checksum, "source changed")
    book = {}
    plan = {}
    weights = {}
    for k, f in FILES.items():
        plan[k], w = one(k, root / f, book)
        weights.update(w)
        print(k, len(w), "constants", len(plan[k]["steps"]), "operations")
    voice = (root / "voice.bin").read_bytes()
    d = struct.unpack("<6q", voice[:48])
    f = torch.from_numpy(np.frombuffer(voice[48:], dtype="<f4").copy())
    n = math.prod(d[:3])
    weights.update(
        {
            "speech.style": f[:n].view(d[:3]).clone(),
            "speech.pace": f[n:].view(d[3:]).clone(),
        }
    )
    out.mkdir()
    save_file(weights, out / "body.safetensors")
    write(out / "program.json", plan)
    with safe_open(states, framework="pt") as f:
        letters = f.metadata()["alphabet"]
    ids = np.fromfile(root / "unicode_indexer.bin", dtype="<i4")[
        [ord(k) for k in letters]
    ]
    need(ids.min() >= 0 and len(set(ids)) == len(ids), "duplicate or unsupported glyph")
    target = torch.cat([book[k][ids] for k in ("length", "text")], 1).contiguous()
    save_file(
        {"target": target}, out / "train-only.safetensors", metadata={"abc": letters}
    )
    print("removed two dictionaries. Teacher table", tuple(target.shape))
    test = target[[letters.index(k) for k in "<en>Just one more test.</en>"]][None]
    y, score = synth(plan, weights, test)
    print(score)


if __name__ == "__main__":
    compile(*(Path(x) for x in sys.argv[1:]))
