"""DoryStudio. All inference tensors live in a single checkpoint."""

from base194 import *
from model193 import *
from experiment193 import parse
from music194 import load_parts, music_states, STYLES, sample, listen, compress
from hear194 import corrected
from scene194 import Canvas
from collect194 import CONCEPTS


class DoryStudio(DorySight):
    def music_parts(self):
        return self.music_decoder, self.codec, self.project_in, self.project_out

    @torch.no_grad()
    def album(self, styles, seconds, seed):
        need(1 <= len(styles) <= 4 and 1 <= seconds <= 12, "clip length or batch size")
        h = music_states(self, STYLES)
        return sample(
            self.music_parts(),
            h[[STYLES.index(a) for a in styles]],
            round(seconds * 50),
            seed,
        )[0]

    @torch.no_grad()
    def hear(self, wave):
        need(
            wave.ndim == 2
            and torch.isfinite(wave).all()
            and wave.abs().amax() > 1.0e-6,
            "invalid audio",
        )
        h = music_states(self, STYLES)
        scores = listen(self.music_parts(), h, compress(self.codec, wave))
        return scores, corrected(scores, self.branch("hearing"))

    @torch.no_grad()
    def canvas(self):
        names = [*CONCEPTS[0], *CONCEPTS[1].split(), *CONCEPTS[2].split()]
        return Canvas(
            self.branch("paint"),
            self.branch("glyph"),
            dict(
                shape=language(self, SHAPES),
                color=language(self, COLORS),
                states=language(self, names),
            ),
        )

    @torch.no_grad()
    def classify(self, x):
        r = self.photos(x, parse(self.program))
        return r.z.argmax(-1), tokens_all(self, r.w, r.base)


def load_studio(folder):
    folder = Path(folder).resolve()
    exp = read(folder / "experiment.json")
    need(
        exp["format"] == "studio194"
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
        model = DoryStudio(cfg)
    model.model.rotary_emb = DoryRotaryEmbedding(cfg, device="cuda")
    pending = dict(model.named_parameters())
    score = {}
    speech = {}
    extra = {}
    with safe_open(src, framework="pt") as f:
        meta = f.metadata()
        need(
            meta["parent"] == exp["base"]
            and meta["version"] == "194"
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
        exp["tensors"] == exp["host_keys"] + len(speech) + len(extra) + len(score),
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
    model.eval()
    return model
