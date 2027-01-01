"""All learned parameters are registered inside one Dory checkpoint. Test or ablate each route independently."""

from base199 import *
from load198 import *
from inner195 import Inner, make_content
from language195 import represent
from thought195 import read_words
from optic199 import Optic
from field199 import Field
from time198 import pooled, Routed
from paint193 import load_decoder
from torch.nn import functional as F


class Ground(nn.Module):
    def __init__(self):
        super().__init__()
        self.ask = nn.Linear(5120, 6)
        self.event = nn.Linear(5120, 3)
        self.design = nn.Linear(12800, 9)
        self.time = nn.Linear(5120, 3)
        self.lex = nn.Linear(2560, 7)
        self.register_buffer("dictionary", torch.zeros(8, 2, 2560))
        self.register_buffer("length", torch.zeros(8, dtype=torch.long))

    def route(self, m, text):
        tokens = m.tokenizer.encode(
            text.lower().replace("-", " "), add_special_tokens=False
        ).ids
        if not tokens:
            return None
        cues = self.lex(
            F.normalize(m.model.get_input_embeddings().weight[tokens].float())
        ).amax(0)
        s, idx = cues[:5].topk(2)
        if s[0] > 0.60 and s[1] < 0.55 and cues[5] > 0.55:
            return int(idx[0])
        if cues[5] > 0.55 and s[1] < 0.45 and s[0] > 0.2:
            soft = self.ask(pooled(question(m, text)[0]))[0]
            if soft.argmax() == idx[0] and soft.max() > 0.53:
                return int(idx[0])
        return None

    def words(self, m, scores):
        # The RGB decoder, the object list and the textual request are absent here.
        hid = torch.einsum("bc,cth->bth", scores.softmax(-1), self.dictionary)
        ids = (
            m.lm_head((hid.flatten(0, 1) * 32).half())
            .argmax(-1)
            .view(len(hid), 2)
            .tolist()
        )
        counts = self.length[scores.argmax(1)].tolist()
        return [m.tokenizer.decode(row[:n]).strip() for row, n in zip(ids, counts)]


class Prism(DoryFlow):
    @property
    def link199(self):
        return self.model.layers[34].ground

    @torch.no_grad()
    def inspect_latent(self, fields, text, legacy=False):
        q = None if legacy else self.link199.route(self, text)
        if q is None:
            return [s.strip() for s in read_words(self, question(self, text), fields)]
        layer = self.model.layers[19]
        y = layer.optic(fields - layer.imagination.background)[0][:, q]
        return self.link199.words(self, y)

    @torch.no_grad()
    def compose_design(self, direction, objects, steps=2):
        need(
            0 <= steps <= 2 and len(objects) == 3 and 0 < len(direction) <= 400,
            "three figures required",
        )
        a = torch.tensor([[SHAPES.index(x["shape"]) for x in objects]], device="cuda")
        b = torch.tensor([[COLORS.index(x["color"]) for x in objects]], device="cuda")
        size = torch.tensor(
            [[float(x.get("size", 1.0)) for x in objects]], device="cuda"
        )
        need(((size >= 0.65) & (size <= 1.22)).all(), "size outside training range")
        w, reps = self.imagery()
        content = make_content(w, reps, a, b)
        layer = self.model.layers[19]
        plan, fields, _ = layer.imagination(
            layer.mlp,
            represent(self, [direction]),
            content,
            size,
            size.new_zeros((1, 1, 2)),
            steps,
        )
        fields = torch.cat(fields)
        rgb = load_decoder(w)(fields).clamp(0, 1)
        need(torch.isfinite(rgb).all(), "unstable design")
        return rgb, fields, plan[0].tolist()

    @torch.no_grad()
    def imagine(self, direction, objects, ask=None, steps=2):
        rgb, z, plan = self.compose_design(direction, objects, steps)
        words = self.inspect_latent(z, ask) if ask else None
        return rgb, dict(
            model=self.digest,
            request=direction,
            objects=objects,
            plans=plan,
            question=ask,
            words=words,
        )

    @torch.no_grad()
    def dream(self, text, seed=0, width=864, height=512):
        need(
            0 < len(text.strip()) <= 400
            and 64 <= width <= 1600
            and 64 <= height <= 1200,
            "invalid dream",
        )
        layer = self.model.layers[19]
        x = represent(self, [text])
        hidden = Inner.cross(layer.mlp, x[:, 2560:5120]) / 32
        scores = self.link199.design(torch.cat([x, hidden], 1)).reshape(3, 3)
        if hasattr(self.link199, "inks"):
            ids = self.tokenizer.encode(
                text.lower().replace("-", " "), add_special_tokens=False
            ).ids
            emb = F.normalize(self.model.embed_tokens.weight[ids].float())
            for i, local in [(1, self.link199.inks), (2, self.link199.lex)]:
                top = local(emb)[:, :3].amax(0)
                ordered = top.topk(2).values
                if ordered[0] > 0.7 and ordered[1] < 0.56:
                    scores[i] = scores[i] * 0.25 + top * 0.95
        probs = (scores * 10).softmax(1)
        # Sampling changes elevation, tilt and surface variation. Both the style and palette come from Dory.
        style = probs[:2].flatten()
        rng = torch.Generator(device=x.device).manual_seed(seed)
        variation = torch.rand(4, generator=rng, device=x.device) * 2 - 1
        latent = (hidden[0, :4] * 25).tanh()
        variation = 0.8 * variation + 0.2 * latent
        delta = x.new_tensor([0.0, 0.24, 0.0, 0.0])
        params = variation * x.new_tensor([0.15, 0.15, 1.0, 1.0]) + delta
        params[0] += (probs[2, 2] - probs[2, 0]) * 0.68
        code = torch.cat([style, params])
        rgb = layer.field.render(code, width, height)
        need(torch.isfinite(rgb).all(), "invalid dream")
        return rgb, dict(
            text=text,
            seed=seed,
            code=code.tolist(),
            p=probs.tolist(),
            model=self.digest,
        )

    @torch.no_grad()
    def pair_event(self, prompt, signals):
        h = question(self, prompt)
        layer = self.model.layers[34]
        router = Routed(self, layer.chronology)
        before = torch.cat(
            [layer.chronology.decide(self, router, h, row) for row in signals.split(16)]
        )
        role = self.link199.event(pooled(h[0]))[0]
        current = before.clone()
        slot = int(role.argmax())
        # Only replace out-of-domain words on a high-confidence color question.
        # Earlier in-palette decisions remain intact even when the pose readout disagrees.
        if slot < 2 and role[slot] > 0.49:
            ids = torch.where(layer.chronology.palette[before] < 0)[0]
            if len(ids):
                evidence = F.linear(
                    signals[ids, slot * 9 : slot * 9 + 9] / 4, layer.chronology.readout
                )
                emb = self.link199.dictionary[[0, 5, 2, 6, 3, 7], 0]
                replacement = torch.cat(
                    [
                        self.lm_head(((y * 3).softmax(-1) @ emb * 32).half()).argmax(1)
                        for y in evidence.split(32)
                    ]
                )
                current[ids] = replacement

        def words(seq):
            return [self.tokenizer.decode([i]).strip() for i in seq.tolist()]

        return words(before), words(current), role.tolist()

    def answer_event(self, prompt, signals):
        return self.pair_event(prompt, signals)[1]

    @torch.no_grad()
    def temporal(self, prompt, poses):
        h = question(self, prompt)[0]
        scores = self.link199.time(pooled(h))
        attention = (scores * 12).softmax(-1)
        chosen = torch.einsum("bt,btij->bij", attention.expand(len(poses), -1), poses)
        y = F.linear(chosen.flatten(1), self.model.layers[34].chronology.readout)
        return [NAMES[i] for i in y.argmax(-1).tolist()], attention


def attach199(m, params):
    for j, name, keys, cls in [
        (19, "optic", ["optic"], Optic),
        (19, "field", ["field"], Field),
        (34, "ground", ["bridge", "lexical2"], Ground),
    ]:
        d = {
            k.split(".", 1)[1]: params.pop(k)
            for k in list(params)
            if k.split(".")[0] in keys
        }
        item = cls()
        item.load_state_dict(d, strict=True)
        setattr(m.model.layers[j], name, item.cuda())
    need(not params, "unclaimed weights")
