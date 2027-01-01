"""Independent DorySight loader. All tensor data comes from the compiled file."""

from paths193 import *
from joint192 import (
    DoryVoice,
    DoryConfig,
    DoryRotaryEmbedding,
    Tokenizer,
    physical,
    attach,
    width,
    quiet,
)
from vision193 import tower
from paint193 import render


class DorySight(DoryVoice):
    def branch(self, prefix):
        return {
            k[len(prefix) + 1 :]: self.get_buffer(name)
            for k, name in self.vis_registry.items()
            if k.startswith(prefix + ".")
        }

    @torch.no_grad()
    def photos(self, x, parent=()):
        return Replay(
            self, self.branch("route"), tower(x, self.branch("vision")), parent
        )

    @torch.no_grad()
    def draw(self, shape, color):
        need(shape in SHAPES and color in COLORS, "unsupported pair")
        # Live states in a fixed batch for reproducible low-precision kernels.
        a = language(self, SHAPES)[[SHAPES.index(shape)]]
        b = language(self, COLORS)[[COLORS.index(color)]]
        return render(self.branch("paint"), a, b)[0]


def load_sight(folder):
    folder = Path(folder).resolve()
    exp = read(folder / "experiment.json")
    need(
        exp["format"] == "sight193"
        and exp["extra"] == 1024
        and exp["last_width"] == 20,
        "incorrect experiment",
    )
    src = folder / "model.safetensors"
    need(
        exp["model"] == sha(src)
        and all(
            Path(k).name == k and sha(folder / k) == v
            for k, v in exp["dependencies"].items()
        ),
        "checkpoint integrity",
    )
    cfg = DoryConfig.from_pretrained(str(folder), local_files_only=True)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = DorySight(cfg)
    model.model.rotary_emb = DoryRotaryEmbedding(cfg, device="cuda")
    pending = dict(model.named_parameters())
    speech = {}
    extra = {}
    with safe_open(src, framework="pt") as f:
        meta = f.metadata()
        need(
            meta["parent"] == exp["base"]
            and meta["version"] == "193"
            and meta["voice"] == exp["voice"]
            and meta["vision"] == exp["donor"]
            and meta["program"] == exp["program"],
            "version mismatch",
        )
        plan = json.loads(meta["graph"])
        for raw in f.keys():
            z = f.get_tensor(raw)
            if raw.startswith(("vision.", "paint.", "route.")):
                extra[raw] = z.to("cuda")
                continue
            if raw.startswith("speech."):
                speech[raw] = z
                continue
            key = physical(raw)
            shape = list(pending.pop(key).shape)
            for j, n in [(0, 1024), (35, 20)]:
                if key.startswith(f"model.layers.{j}.mlp."):
                    shape[int(key.endswith("down_proj.weight"))] += n
            need(
                list(z.shape) == shape and z.dtype == torch.bfloat16,
                "invalid host entry",
            )
            mod, name = key.rsplit(".", 1)
            setattr(
                model.get_submodule(mod),
                name,
                torch.nn.Parameter(
                    z.to("cuda", dtype=torch.float16), requires_grad=False
                ),
            )
    need(not pending and len(speech) == exp["speech_keys"], "incomplete weights")
    for i, b, width_added in [(0, 4, 1024), (35, 2, 20)]:
        mlp = model.model.layers[i].mlp
        width(mlp, 7168 + width_added)
        quiet(mlp, b)
    model.plan = plan
    model.registry = {}
    attach(plan, speech, "cuda")
    for j, (k, w) in enumerate(speech.items()):
        name = "synthesis_" + str(j)
        model.register_buffer(name, w, persistent=True)
        model.registry[k] = name
    model.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    model.digest = exp["model"]
    need(len(extra) == exp["sight_keys"], "incomplete visual path")
    model.program = exp["program"]
    model.vis_registry = {}
    for i, (k, v) in enumerate(extra.items()):
        name = "sight_" + str(i)
        model.register_buffer(name, v, persistent=True)
        model.vis_registry[k] = name
    model.eval()
    return model
