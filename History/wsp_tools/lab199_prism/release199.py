"""Load the verified immutable parent and apply the selected reversible intervention in memory."""

from tune199 import *

PATCH = STUDY / "revisions/refine/draft"


class Refined(Prism):
    @torch.no_grad()
    def recall(self, prompt, poses):
        h = question(self, prompt)[0]
        branch = self.model.layers[34].chronology
        old, prev = branch.retrieve(h, poses)
        raw = self.link199.time(pooled(h))
        att = (raw * 12).softmax(-1)
        candidate = F.linear(
            torch.einsum("bt,btij->bij", att.expand(len(poses), -1), poses).flatten(1),
            branch.readout,
        )
        gap = candidate.topk(2).values.diff().neg().flatten()
        change = (att.argmax() != prev.argmax()) & (gap > 5.0)
        final = torch.where(change[:, None], candidate, old)
        return [NAMES[i] for i in final.argmax(1).tolist()], att

    @torch.no_grad()
    def pair_event(self, prompt, signals):
        base, prior, role = super().pair_event(prompt, signals)
        slot = int(np.argmax(role))
        if slot > 1 or role[slot] <= 0.8:
            return base, prior, role
        eye = self.model.layers[34].chronology
        state = signals[:, slot * 9 : slot * 9 + 9]
        pose = F.linear(state / 4, eye.readout)
        margin = pose.topk(2).values.diff().neg().flatten()
        trust = margin > (15 if slot else 7)
        if slot:
            value, idx = signals[:, 18:].softmax(-1).max(1)
            trust = trust & (idx < 4) & (value > 0.97)
        ids = trust.nonzero().flatten()
        if len(ids):
            prototype = self.link199.dictionary[[0, 5, 2, 6, 3, 7], 0]
            tokens = torch.cat(
                [
                    self.lm_head((q.softmax(-1) @ prototype * 32).half()).argmax(1)
                    for q in pose[ids].split(32)
                ]
            )
            for j, t in zip(ids.tolist(), tokens.tolist()):
                prior[j] = self.tokenizer.decode([t]).strip()
        return base, prior, role


import numpy as np


def candidate():
    m = load_prism()
    m.__class__ = Refined
    return apply(m, PATCH)


def release():
    from audit199 import validate

    validate()
    return candidate()
