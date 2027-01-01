from base198 import *
from world197 import *
from model198 import *
from base198 import VOICE as VOICE_CHECKPOINT


def load_flow(folder=None):
    if folder is None:
        folder = DORY
        if os.environ.get("WSP198_SMALL") != "1":
            for choice in (
                VOICE_CHECKPOINT,
                FLOW / "DoryFlowLive",
                FLOW / "DoryFlowPlus",
            ):
                if (choice / "experiment.json").is_file():
                    folder = choice
    folder = Path(folder).resolve()
    exp = read(folder / "experiment.json")
    need(
        exp["format"] == "flow198" and exp["extra"] == 1024 and exp["last_width"] == 20,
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
        model = DoryFlow(cfg)
    model.model.rotary_emb = DoryRotaryEmbedding(cfg, device="cuda")
    pending = dict(model.named_parameters())
    score = {}
    speech = {}
    extra = {}
    deep = {}
    flow = {}
    world = {}
    sense = {}
    net = {}
    readout = {}
    with safe_open(src, framework="pt") as f:
        meta = f.metadata()
        if "ear" in exp:
            need(
                meta["ear"] == exp["ear"] and meta["precursor"] == exp["precursor"],
                "wrong voice weights",
            )
        if "parent_voice" in exp:
            need(
                meta["parent_voice"] == exp["parent_voice"]
                and meta["filter"] == exp["flow_branches"]["voicefilter"]
                and meta["binding"] == exp["flow_branches"]["chronology"],
                "revision mismatch",
            )
        need(
            meta["parent"] == exp["base"]
            and meta["version"] == "198"
            and meta["flow"] == exp["flow"]
            and meta["revised"] == exp["revised"]
            and meta["sense"] == exp["sense"]
            and meta["world"] == exp["world"]
            and meta["mind"] == exp["mind"]
            and meta["addition"] == exp["addition"]
            and meta["whisper"] == exp["whisper"]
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
            if raw.startswith("deep."):
                deep[raw[5:]] = z
                continue
            if raw.startswith("flow."):
                flow[raw[5:]] = z
                continue
            if raw.startswith("mind.thought."):
                readout[raw[13:]] = z.to("cuda")
                continue
            if raw.startswith("mind."):
                net[raw[5:]] = z.to("cuda")
                continue
            if raw.startswith("world."):
                world[raw[6:]] = z
                continue
            if raw.startswith("sense."):
                sense[raw[6:]] = z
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
        + len(readout)
        + len(sense)
        + len(world)
        + len(flow)
        + len(deep),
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

    def pick(prefix):
        return {
            k[len(prefix) + 1 :]: v
            for k, v in sense.items()
            if k.startswith(prefix + ".")
        }

    layer = model.model.layers[19]
    for parent, name, branch, cls in [
        (layer, "turn", "dynamics", Turn),
        (layer, "retinal", "retinal", Retinal),
        (layer, "material", "materials", Material),
        (layer, "hearing", "hearing", Hearing),
        (layer, "impact", "impact", Impact),
        (model.model.layers[34], "exchange", "exchange", Exchange),
    ]:
        item = cls()
        item.load_state_dict(pick(branch))
        setattr(parent, name, item.cuda())
    cfg = WhisperConfig(**read(folder / "whisper-config.json"))
    cfg._attn_implementation = "eager"
    speech_net = WhisperForConditionalGeneration(cfg)
    missing, bad = speech_net.load_state_dict(pick("whisper"), strict=False)
    need(not bad and set(missing) <= set(["proj_out.weight"]), "incomplete ASR")
    speech_net.tie_weights()
    model.recognizer = speech_net.half().cuda()
    model.asr_tokenizer = Tokenizer.from_file(str(folder / "whisper-tokenizer.json"))
    model.register_buffer("mel_bank", sense["filters"].cuda())
    attach_world(model, world, read(folder / "forecast.json"))
    attach_flow(model, flow)
    need(len(deep) == exp.get("deep_count", 0), "missing speech weights")
    if deep:
        from hear198 import load_ear, filterbank

        model.deep_ear = load_ear(read(folder / "deep-config.json"), deep)
        model.deep_tokens = Tokenizer.from_file(str(folder / "deep-tokenizer.json"))
        model.register_buffer("deep_filters", filterbank().cuda())
    model.eval().requires_grad_(False)
    return model
