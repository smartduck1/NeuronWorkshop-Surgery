"""Functional T5 previews from the first affected block, with encoder dependencies and cache invalidation."""

from __future__ import annotations

from contextlib import ExitStack

import torch
from torch.nn import functional as F


class TransformerCascade:
    """A fixed-prefix T5 or FLAN-T5 capture. Index blocks from zero. Use eager attention and eval FP32."""

    @torch.no_grad()
    def __init__(self, m, ids, mask, prefix, columns=None):
        if (
            m.training
            or any(t.training for t in m.modules())
            or m.config.model_type != "t5"
        ):
            raise ValueError("Requires an evaluation-mode T5 model")
        if m.config._attn_implementation != "eager" or any(
            p.dtype != torch.float32 for p in m.parameters()
        ):
            raise ValueError("Select eager attention and float32")
        if (
            ids.ndim != 2
            or not ids.numel()
            or ids.dtype != torch.long
            or prefix.dtype != torch.long
        ):
            raise ValueError("Use nonempty int64 token ID batches")
        if any(
            (t < 0).any() or (t >= m.shared.num_embeddings).any() for t in (ids, prefix)
        ):
            raise ValueError("Token ID out of range")
        if (
            prefix.ndim != 2
            or prefix.size(0) != ids.size(0)
            or prefix.size(1) == 0
            or ids.shape != mask.shape
        ):
            raise ValueError("Expected a nonempty fixed decoder prefix per input")
        if not torch.all((mask == 0) | (mask == 1)) or not mask.bool().any(1).all():
            raise ValueError(
                "Expected binary attention mask and at least one token per example"
            )
        if columns is not None and (
            columns.dtype != torch.long
            or columns.ndim != 1
            or not columns.numel()
            or columns.unique().numel() != columns.numel()
            or (columns < 0).any()
            or (columns >= m.lm_head.out_features).any()
        ):
            raise ValueError("Need unique valid vocabulary columns")
        if any(t.device != m.device for t in (ids, prefix, mask)) or any(
            p.device != m.device for p in m.parameters()
        ):
            raise ValueError("Use one device for model and inputs")
        self.m = m
        self.columns = columns.detach().clone() if columns is not None else None
        self.ref = {}
        self.mask = {}
        self.bias = {}
        self.kv = {}
        self.paths = {}
        self._versions = self.stamp()
        self._capture(ids, mask, prefix)
        self.before = self.logits(self.ref["decoder"][-1])
        if not bool(torch.isfinite(self.before).all()):
            raise ValueError("Nonfinite reference")

    def stamp(self):
        return tuple((id(p), p._version) for p in self.m.parameters())

    def _capture(self, ids, mask, prefix):
        with ExitStack() as handles:
            for name in ("encoder", "decoder"):
                stack = getattr(self.m, name)
                self.ref[name] = []
                for i, block in enumerate(stack.block):

                    def save(module, args, out, k=name, idx=i):
                        self.ref[k].append(args[0])
                        if idx == 0:
                            self.mask[k] = (args[1], args[4])
                            self.bias[k] = (out[1], out[2])
                        if idx == len(getattr(self.m, k).block) - 1:
                            self.ref[k].append(out[0])

                    handles.callback(block.register_forward_hook(save).remove)
                    for n, p in block.named_parameters():
                        if (
                            n.endswith(".weight")
                            and p.ndim == 2
                            and "relative_attention" not in n
                        ):
                            self.paths[f"{name}.block.{i}.{n}"] = p
                    if name == "decoder":
                        att = block.layer[1].EncDecAttention
                        for symbol in ("k", "v"):

                            def stash(module, args, out, idx=i, s=symbol):
                                self.kv[idx, s] = out

                            handles.callback(
                                getattr(att, symbol).register_forward_hook(stash).remove
                            )
            self.encoder = self.m.encoder(
                input_ids=ids, attention_mask=mask, use_cache=False
            ).last_hidden_state
            self.m.decoder(
                input_ids=prefix,
                encoder_hidden_states=self.encoder,
                encoder_attention_mask=mask,
                use_cache=False,
            )

    def logits(self, x):
        z = self.m.decoder.final_layer_norm(x)
        if self.m.config.scale_decoder_outputs:
            z = z * (self.m.model_dim**-0.5)
        w = self.m.lm_head.weight
        return F.linear(z, w if self.columns is None else w[self.columns])

    def check(self, edits):
        if (
            self.m.training
            or self._versions != self.stamp()
            or any(t.training for t in self.m.modules())
        ):
            raise RuntimeError("Stale capture. Recapture after changes.")
        first = {}
        for path, d in edits.items():
            if path not in self.paths:
                raise ValueError("Unsupported edit at " + path)
            p = self.paths[path]
            if (
                d.shape != p.shape
                or d.dtype != p.dtype
                or d.device != p.device
                or not torch.isfinite(d).all()
            ):
                raise ValueError("Invalid weight delta")
            name, _, i = path.split(".")[:3]
            first[name] = min(int(i), first.get(name, 10**6))
        return first

    def _step(self, kind, i, h, enc, edits, recache):
        b = getattr(self.m, kind).block[i]
        key = f"{kind}.block.{i}.layer."

        def apply(w, x, path):
            delta = edits.get(key + path + ".weight")
            return w(x) if delta is None else F.linear(x, w.weight + delta)

        for n in range(len(b.layer) - 1):
            sub = b.layer[n]
            branch = "EncDecAttention" if n else "SelfAttention"
            att = getattr(sub, branch)
            name = f"{n}.{branch}."
            x = sub.layer_norm(h)

            def split(t, a=att):
                return t.view(
                    t.shape[0], t.shape[1], a.n_heads, a.key_value_proj_dim
                ).transpose(1, 2)

            q = split(apply(att.q, x, name + "q"))
            kv = []
            for letter in ("k", "v"):
                # A changed encoder invalidates all cross-attention projections. A changed K or V invalidates its own.
                if n and not recache and key + name + letter + ".weight" not in edits:
                    value = self.kv[i, letter]
                else:
                    value = apply(getattr(att, letter), enc if n else x, name + letter)
                kv.append(split(value))
            k, v = kv
            a = (q @ k.transpose(2, 3)) * att.scaling
            bias = self.bias[kind][n]
            mask = self.mask[kind][n]
            if bias is not None:
                a = a + bias
            if mask is not None:
                a = a + mask
            out = (a.softmax(-1) @ v).transpose(1, 2).contiguous().flatten(2)
            h = h + apply(att.o, out, name + "o")
        last = b.layer[-1]
        x = last.layer_norm(h)
        ff = last.DenseReluDense
        name = f"{len(b.layer) - 1}.DenseReluDense."
        if hasattr(ff, "wi_0"):
            z = ff.act(apply(ff.wi_0, x, name + "wi_0")) * apply(
                ff.wi_1, x, name + "wi_1"
            )
        else:
            z = ff.act(apply(ff.wi, x, name + "wi"))
        return h + apply(ff.wo, z, name + "wo")

    def preview(self, edits, trace=None):
        start = self.check(edits)
        if not start:
            return self.before.clone()
        enc = self.encoder
        for name in ("encoder", "decoder"):
            if name not in start:
                continue
            stack = getattr(self.m, name)
            h = self.ref[name][start[name]]
            for i in range(start[name], len(stack.block)):
                h = self._step(name, i, h, enc, edits, "encoder" in start)
                if trace is not None:
                    with torch.no_grad():
                        delta = h - self.ref[name][i + 1]
                        trace.append(
                            {
                                "stack": name,
                                "block": i,
                                "rms": float(delta.square().mean().sqrt()),
                                "relative": float(
                                    delta.norm()
                                    / self.ref[name][i + 1].norm().clamp_min(1e-12)
                                ),
                            }
                        )
            if name == "encoder":
                enc = stack.final_layer_norm(h)
                start["decoder"] = 0
        z = self.logits(h)
        if not torch.isfinite(z).all():
            raise ValueError("Invalid output")
        return z
