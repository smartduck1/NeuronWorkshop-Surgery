"""Fail closed on hidden inference state and batch-dependent prediction."""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import numpy as np
from workshop_lab.vision.vision_inputs import check
from workshop_lab.vision.vision_inputs import digest
POLICY = 'frozen-network-reflection-v2'

def require_cache(card):
    marker = card.get('validation', {})
    check(marker.get('policy') == POLICY and marker.get('before') and (marker.get('before') == marker.get('after')), 'cache lacks a valid inference lock. Recompute in evaluation mode.')
    for k in ['singleton_byte_delta', 'reorder_byte_delta', 'onnx_byte_delta']:
        check(type(marker.get(k)) is int and marker[k] in (0, 1), 'unverified cached inference')
    check(marker.get('probes', 0) >= 1 and marker.get('graph'), 'no inference witnesses')

def ensure_eval(model):
    check(not any((k.training for k in model.modules())), 'inference requires eval() on every descendant')

def buffer_digest(model):
    h = sha256()
    for name, value in sorted(model.named_buffers()):
        import torch
        cpu=value.detach().cpu().contiguous()
        data=cpu.reshape(-1).view(torch.uint8).numpy()
        h.update((name + str(cpu.dtype) + str(cpu.shape)).encode('utf8'))
        h.update(data.tobytes())
    return h.hexdigest()

def drift(a, b):
    check(a.shape == b.shape and a.dtype == b.dtype == np.uint8, 'byte witnesses only')
    return int(np.abs(a.astype('i2') - b.astype('i2')).max())

def probe(model, predict, pixels, folder, device, *, filename="paint.onnx",providers=None,channels=3,**options):
    """Cross-check singleton, reorder, reflection and native ONNX predictions.

    The model must be in evaluation mode. predict receives model, BHWC byte
    images and a reflection flag. Return probabilities in the original frame.
    """
    import torch
    import workshop_lab.vision.readout as d
    ensure_eval(model)
    code = digest(Path(__file__))
    frozen = buffer_digest(model)
    from workshop_core.common import inside
    graph=Path(folder)
    if graph.is_dir():graph=inside(graph,filename)
    check(pixels.ndim==4 and type(channels)is int and 0<channels<=pixels.shape[3],"Invalid image channels")
    net = d.graph(graph,providers=providers)
    sample = np.unique(np.linspace(0, len(pixels) - 1, min(6, len(pixels)), dtype=int))
    check(len(sample) > 0, 'empty bank')
    x = torch.from_numpy(pixels[sample, :, :, :channels].copy()).to(device)
    alt = torch.cat((torch.flip(x, (0,)), torch.zeros_like(x[:1]), torch.full_like(x[:1], 255)))

    @torch.inference_mode()
    def trial(batch, flip):
        result = predict(model, batch.clone(), flip)
        ensure_eval(model)
        check(torch.isfinite(result).all().item() and result.min().item() >= 0 and (result.max().item() <= 1), 'invalid readout')
        return result.mul(255).round().byte().cpu().numpy()
    delta = [0, 0, 0]
    reference = [d.direct(net, pixels[j, :, :, :channels],**options) for j in sample]
    for flip in (False, True):
        normal = trial(x, flip)
        alt_order = trial(alt, flip)[:len(x)][::-1]
        solo = np.concatenate([trial(t[None], flip) for t in x])
        cpu = np.stack([pair[int(flip)] for pair in reference])
        delta = [max(old, drift(normal, z)) for old, z in zip(delta, [solo, alt_order, cpu])]
    card = dict(policy=POLICY, program=code, probes=len(sample), graph=digest(graph), before=frozen, after=buffer_digest(model), singleton_byte_delta=delta[0], reorder_byte_delta=delta[1], onnx_byte_delta=delta[2])
    require_cache(dict(validation=card))
    return card

def finish(model, card):
    ensure_eval(model)
    end = {**card, 'after': buffer_digest(model)}
    require_cache(dict(validation=end))
    return end

def require_run(report):
    source = report.get('code', {})
    if source.get('cache'):
        require_cache({'validation': source.get('validation', {})})
    elif 'PhotoRelief.kt' in source:
        check(source.get('network'), 'unidentified contour model')

__all__ = ['require_cache', 'ensure_eval', 'buffer_digest', 'drift', 'probe', 'finish', 'require_run']
