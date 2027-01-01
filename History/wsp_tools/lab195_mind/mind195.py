"""DoryMind experiment. No oracle, pixel measurements, external models or text loop in the forward path."""

from base195 import *
from studio194 import *
from inner195 import get_network, make_content
from thought195 import Thought, question, read_words
from language195 import represent
from paint193 import load_decoder, save_image


class DoryMind(DoryStudio):
    @torch.no_grad()
    def imagery(self):
        return self.branch("paint"), dict(
            shape=language(self, SHAPES), color=language(self, COLORS)
        )

    @torch.no_grad()
    def imagine(self, direction, objects, ask=None, steps=2):
        need(
            isinstance(direction, str)
            and 0 < len(direction.strip()) <= 400
            and 0 <= steps <= 2,
            "invalid brief or depth",
        )
        need(
            len(objects) == 3
            and all(
                set(x) == {"shape", "color"} or set(x) == {"shape", "color", "size"}
                for x in objects
            ),
            "supply three colors and shapes with optional sizes",
        )
        shape = torch.tensor(
            [[SHAPES.index(x["shape"]) for x in objects]], device="cuda"
        )
        color = torch.tensor(
            [[COLORS.index(x["color"]) for x in objects]], device="cuda"
        )
        size = torch.tensor(
            [[float(x.get("size", 1.0)) for x in objects]], device="cuda"
        )
        need(
            ((size >= 0.65) & (size <= 1.22)).all(), "size must be between .65 and 1.22"
        )
        art, reps = self.imagery()
        contents = make_content(art, reps, shape, color)
        state = represent(self, [direction])
        layer = self.model.layers[19]
        plans, frames, _ = layer.imagination(
            layer.mlp,
            state,
            contents,
            size,
            torch.zeros_like(size[:, :1, None]).expand(-1, 1, 2),
            steps,
        )
        need(torch.isfinite(plans).all(), "unstable positions")
        # A question can be answered before any RGB pixels are decoded.
        answer = (
            read_words(self, question(self, ask), torch.cat(frames)) if ask else None
        )
        rgb = load_decoder(art)(torch.cat(frames)).clamp(0, 1)
        need(torch.isfinite(rgb).all(), "invalid pixels")
        return rgb, dict(
            model=self.digest,
            request=direction,
            objects=objects,
            plans=plans[0].tolist(),
            question=ask,
            words=answer,
        )


def load_mind(folder):
    folder = Path(folder).resolve()
    exp = read(folder / "experiment.json")
    need(
        exp["format"] == "mind195" and exp["extra"] == 1024 and exp["last_width"] == 20,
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
        model = DoryMind(cfg)
    model.model.rotary_emb = DoryRotaryEmbedding(cfg, device="cuda")
    pending = dict(model.named_parameters())
    score = {}
    speech = {}
    extra = {}
    net = {}
    readout = {}
    with safe_open(src, framework="pt") as f:
        meta = f.metadata()
        need(
            meta["parent"] == exp["base"]
            and meta["version"] == "195"
            and meta["studio"] == exp["studio"]
            and meta["repair"] == exp["repair"]
            and meta["imagination"] == exp["imagination"]
            and meta["sight"] == exp["sight"]
            and meta["score"] == exp["score"]
            and meta["voice"] == exp["voice"]
            and meta["vision"] == exp["donor"]
            and meta["program"] == exp["program"],
            "version mismatch",
        )
        plan = json.loads(meta["graph"])
        for raw in f.keys():
            z = f.get_tensor(raw)
            if raw.startswith("mind.thought."):
                readout[raw[13:]] = z.to("cuda")
                continue
            if raw.startswith("mind."):
                net[raw[5:]] = z.to("cuda")
                continue
            if raw.startswith("score."):
                score[raw[6:]] = z
                continue
            if raw.startswith(("vision.", "paint.", "route.", "hearing.", "glyph.")):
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
    need(
        exp["tensors"]
        == exp["host_keys"]
        + len(speech)
        + len(extra)
        + len(score)
        + len(net)
        + len(readout),
        "incomplete studio model",
    )
    model.music_decoder, model.codec, project_in, project_out = load_parts(
        read(folder / "sound-config.json"), score
    )
    model.register_buffer("project_in", project_in)
    model.register_buffer("project_out", project_out)
    model.program = exp["program"]
    model.vis_registry = {}
    for i, (k, v) in enumerate(extra.items()):
        name = "sight_" + str(i)
        model.register_buffer(name, v, persistent=True)
        model.vis_registry[k] = name
    model.model.layers[19].imagination = get_network(net)
    bridge = Thought().cuda()
    bridge.load_state_dict(readout)
    model.model.layers[34].thought = bridge
    model.eval().requires_grad_(False)
    return model
