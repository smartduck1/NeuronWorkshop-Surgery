"""Dory with recurrent arithmetic, concurrent speech detection and time-aware interventions."""

from time198 import *
from numbers198 import Numeracy, parse, render_digits
from voicegate198 import VoiceGate, VoiceFilter
from world197 import DoryWorld
from loop196 import look
from cortex196 import NAMES, reply
from thought195 import question


class Aligned(Chronology):
    def install_confidence(self, coeff, vocabulary):
        self.register_buffer("confidence", coeff.contiguous())
        self.register_buffer("palette", vocabulary.contiguous())

    def decide(self, m, router, query, state):
        new = reply(m, router, query, state).float()
        j = new.argmax(-1)
        if not hasattr(self, "confidence"):
            return j
        # Reuse the frozen prefix. Only recompute the two terminal blocks on a possible color conflict.
        scores, index = (state[:, 9:18] @ self.readout.T / 4).topk(2)
        second = self.palette[j]
        relevant = (index == second[:, None]).any(-1)
        if not bool(relevant.any()):
            return j
        old = reply(m, m.model.layers[34].exchange, query, state).float()
        i = old.argmax(-1)
        first = self.palette[i]
        conflict = relevant & (first != second) & ((index == first[:, None]).any(-1))
        n = torch.arange(len(state), device=state.device)
        a = old[n, i] - old[n, j]
        b = new[n, j] - new[n, i]
        gap = scores[:, 0] - scores[:, 1]
        agree = (second == index[:, 0]).float() * 2 - 1
        vector = torch.stack(
            (torch.ones_like(a), a, b, gap, agree, gap * agree, a * agree, b * agree), 1
        )
        support = F.linear(vector, self.confidence)
        return torch.where(conflict & (support < 0), i, j)

    def install_feedback(self, link, influence):
        self.register_buffer("link", link.contiguous())
        self.register_buffer("influence", influence.contiguous())

    def forward(self, exchange, hidden, signal):
        if not hasattr(self, "link"):
            return super().forward(exchange, hidden, signal)
        q = self.guidance(exchange, hidden, signal)
        residual = exchange.join(torch.cat([signal, q], 1))
        return torch.cat(
            [hidden[:, :-1], hidden[:, -1:] + 0.18 * residual.half()[:, None]], 1
        )

    def __init__(self):
        super().__init__()
        self.register_buffer("intent", torch.zeros(5120))
        self.register_buffer("arrow", torch.zeros(48))
        self.register_buffer("readout", torch.zeros(6, 9))

    def guidance(self, exchange, hidden, signal=None):
        z = pooled(hidden)
        x = z[:, :2560] * 32
        w, norm = exchange.question
        before = w(x)
        after = F.linear(x, w.weight + self.change, w.bias)
        projected = (norm(after) - norm(before)) @ self.arrow
        agreement = projected.sign() * ((z - self.center) @ self.intent)
        gate = self.score(z) * (agreement >= 0.5).float()[:, None]
        if signal is not None and hasattr(self, "link"):
            # Coupled response depends on the scene as well as the question.
            relevance = (F.linear(x, self.link) * 2 - 1).clamp(0, 1)
            after = after + torch.einsum(
                "br,roi,bi->bo", relevance, self.influence, F.normalize(signal)
            )
        return norm(torch.lerp(before, after, gate))

    def retrieve(self, states, poses):
        t = self.timeline(pooled(states))
        attention = (t * 12).softmax(-1)
        selected = torch.einsum("bt,btij->bij", attention.expand(len(poses), -1), poses)
        return F.linear(selected.flatten(1), self.readout), attention


class DoryFlow(DoryWorld):
    def transcribe(self, wave):
        if not hasattr(self, "deep_ear"):
            return super().transcribe(wave)
        from hear198 import hear

        text, scores = hear(self.deep_ear, self.deep_tokens, self.deep_filters, wave)
        if not scores or sum(scores) / len(scores) < 0.45:
            return ""
        return text

    @torch.no_grad()
    def observe_time(self, past, current, speech_features):
        layer = self.model.layers[19]
        p = look(layer, past, self.visual_atlas())[1]
        now, next_pose, _, _, signal = self.predict(current, speech_features)
        return torch.stack([p, now, next_pose], 1), signal

    @torch.no_grad()
    def recall(self, prompt, poses):
        h = question(self, prompt)[0]
        scores, role = self.model.layers[34].chronology.retrieve(h, poses)
        return [NAMES[j] for j in scores.argmax(-1).tolist()], role

    @torch.no_grad()
    def answer_event(self, prompt, signals):
        query = question(self, prompt)
        router = Routed(self, self.model.layers[34].chronology)
        y = torch.cat(
            [
                router.router.decide(self, router, query, row)
                for row in signals.split(16)
            ]
        )
        return [self.tokenizer.decode([j]).strip() for j in y.tolist()]

    def calculation(self, prompt):
        item = parse(prompt)
        return (
            None if item is None else render_digits(self.model.layers[19].number, item)
        )


def attach_flow(m, values):
    modules = [
        (19, "number", Numeracy, "cpu"),
        (19, "detector", VoiceGate, "cpu"),
        (34, "chronology", Aligned, "cuda"),
    ]
    if any(k.startswith("voicefilter.") for k in values):
        modules.append((19, "voicefilter", VoiceFilter, "cpu"))
    for layer, name, cls, device in modules:
        tmp = cls()
        if name == "chronology" and "chronology.link" in values:
            tmp.install_feedback(
                values["chronology.link"], values["chronology.influence"]
            )
        if name == "chronology" and "chronology.confidence" in values:
            tmp.install_confidence(
                values["chronology.confidence"], values["chronology.palette"]
            )
        tmp.load_state_dict(
            {
                k[len(name) + 1 :]: values.pop(k)
                for k in list(values)
                if k.startswith(name + ".")
            },
            strict=True,
        )
        setattr(m.model.layers[layer], name, tmp.to(device))
    need(not values, "unexpected new weights")
