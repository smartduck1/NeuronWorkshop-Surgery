"""Measure stored weight density and energy concentration, including Constant and packed tensors."""
from __future__ import annotations
import math
import numpy as np
from onnx import AttributeProto as A

def insist(ok, why):
    if not ok:
        raise ValueError(why)

def attributes(n):
    return {a.name: a.i for a in n.attribute if a.type == A.INT}

def nbit(t):
    return next((n for _, n, i in t.consumers if i == 1 and n.op_type == 'MatMulNBits'), None)

def nbit_values(t, b):
    """Decode ORT block-packed 4/8-bit codes, excluding last-block padding for each row."""
    node = nbit(t)
    cfg = attributes(node)
    n, k, group, bits = [cfg.get(x) for x in ('N', 'K', 'block_size', 'bits')]
    insist(bits in (4, 8) and n and k and group and (group % 2 == 0) and (b.dtype == np.uint8), 'unsupported packed layout')
    count = math.ceil(k / group)
    if bits == 8:
        insist(b.size == n * count * group, 'packed byte length')
        z = 128
        if len(node.input) > 3 and node.input[3]:
            key = node.input[3]
            insist(key in t.siblings, 'dynamic zero points')
            zero = t.siblings[key].array()
            insist(zero.dtype == np.uint8 and zero.size == n * count, 'non-byte zero points')
            z = zero.reshape(n, count, 1).astype('i2')
        return (b.reshape(n, count, group).astype('i2') - z).reshape(n, -1)[:, :k]
    insist(b.size == n * count * (group // 2), 'packed byte length')
    data = b.reshape(n, count, group // 2)
    z = 8
    if len(node.input) > 3 and node.input[3]:
        key = node.input[3]
        insist(key in t.siblings, 'dynamic zero points')
        zero = t.siblings[key].array()
        insist(zero.dtype == np.uint8 and zero.size == n * math.ceil(count / 2), 'non-nibble zero points')
        zp = zero.reshape(n, -1)
        z = np.stack([zp & 15, zp >> 4], axis=-1).reshape(n, -1)[:, :count, None].astype('i1')
    raw = np.stack([data & 15, data >> 4], axis=-1).reshape(n, count, group).astype('i1')
    return (raw - z).reshape(n, -1)[:, :k]

def axis_of(t, ndim):
    axes = set()
    if ndim < 2:
        return None
    for _, node, j in t.consumers:
        if node.op_type in ('Conv', 'ConvInteger') and j == 1:
            axes.add(0)
        if node.op_type == 'QLinearConv' and j == 3:
            axes.add(0)
        if node.op_type == 'ConvTranspose' and j == 1 and (attributes(node).get('group', 1) == 1):
            axes.add(1)
        if node.op_type in ('MatMul', 'MatMulInteger') and j == 1:
            axes.add(ndim - 1)
        if node.op_type == 'Gemm' and j == 1:
            axes.add(0 if attributes(node).get('transB') else 1)
        if node.op_type == 'MatMulNBits' and j == 1:
            axes.add(0)
    return axes.pop() if len(axes) == 1 else None

def centered(t, a):
    """Return represented quantization codes before scaling, or None when zero is unknown."""
    if nbit(t) is not None:
        values = nbit_values(t, a)
        return (values, 'q%d_centered' % attributes(nbit(t))['bits'])
    if a.dtype not in (np.int8, np.uint8):
        return (a, 'value')
    match = None
    consumers = t.consumers if not t.indirect else [(0, n, 0) for n in t.indirect]
    for _, n, j in consumers:
        zpos = {('MatMulInteger', 1): 3, ('ConvInteger', 1): 3, ('QLinearConv', 3): 5, ('QLinearMatMul', 3): 5, ('DynamicQuantizeLSTM', 1): 9, ('DynamicQuantizeLSTM', 2): 11, ('DequantizeLinear', 0): 2}.get((n.op_type, j))
        if zpos is None:
            return (a, 'stored_only')
        if n.op_type == 'DynamicQuantizeLSTM' and (n.domain != 'com.microsoft' or a.ndim != 3):
            return (a, 'stored_only')
        key = n.input[zpos] if len(n.input) > zpos else ''
        if not key:
            if n.op_type == 'DynamicQuantizeLSTM':
                return (a, 'stored_only')
            zp = np.array(0, dtype=a.dtype)
        elif key in t.siblings:
            zp = t.siblings[key].array()
        else:
            return (a, 'stored_only')
        if zp.dtype != a.dtype or not zp.size:
            return (a, 'stored_only')
        if n.op_type == 'DynamicQuantizeLSTM':
            if zp.shape == (a.shape[0],):
                zp = zp[:, None, None]
            elif zp.shape == (a.shape[0], a.shape[2]):
                zp = zp[:, None, :]
            else:
                return (a, 'stored_only')
        elif zp.size > 1:
            if t.indirect or attributes(n).get('block_size', 0):
                return (a, 'stored_only')
            axis = attributes(n).get('axis', 1) if n.op_type == 'DequantizeLinear' else a.ndim - 1 if n.op_type in ('MatMulInteger', 'QLinearMatMul') else 0
            if not -a.ndim <= axis < a.ndim or zp.size != a.shape[axis]:
                return (a, 'stored_only')
            shape = [1] * a.ndim
            shape[axis] = zp.size
            zp = zp.reshape(shape)
        else:
            zp = zp.reshape(())
        if match is not None and (not np.array_equal(match, zp)):
            return (a, 'stored_only')
        match = zp
    if match is None:
        return (a, 'stored_only')
    if not np.any(match):
        return (a, 'int8_centered')
    return (a.astype('i2') - match.astype('i2'), 'int8_centered')

def role(t):
    """Separate offset and scale arrays from weight matrices in depth charts."""
    positions = {'MatMulInteger': ((), (2, 3)), 'ConvInteger': ((), (2, 3)), 'DynamicQuantizeLSTM': ((8, 10), (9, 11)), 'MatMulNBits': ((2,), (3,)), 'QLinearConv': ((1, 4, 6), (2, 5, 7)), 'QLinearMatMul': ((1, 4, 6), (2, 5, 7)), 'QuantizeLinear': ((1,), (2,)), 'DequantizeLinear': ((1,), (2,))}
    roles = set()
    for _, n, j in t.consumers:
        scale, offset = positions.get(n.op_type, ((), ()))
        roles.add('zero_point' if j in offset else 'scale' if j in scale else 'tensor')
    return next(iter(roles)) if len(roles) == 1 else 'tensor'

def sample_metrics(a, total=None, axis=None):
    """One pass for exact zeros, energy, nonfinite counts and exact FP16 round trips.
    Participation ratio is normalized by logical parameter count and stays in [0,1].
    """
    total = a.size if total is None else total
    insist(total >= a.size, 'bad sparse dimensions')
    x = a.reshape(-1)
    size = 1 << 19
    ss = qq = peak = 0.0
    nonzero = bad = rail = 0
    exact = a.dtype == np.float32
    for start in range(0, len(x), size):
        part = x[start:start + size]
        if part.dtype in (np.int8, np.uint8):
            limits = np.iinfo(part.dtype)
            rail += int(((part == limits.min) | (part == limits.max)).sum())
        v = part.astype('f8')
        valid = np.isfinite(v)
        if not valid.all():
            bad += int(len(v) - valid.sum())
            v = v[valid]
            exact = False
        nonzero += int(np.count_nonzero(v))
        if v.size == 0:
            continue
        v = np.abs(v)
        m = float(v.max())
        peak = max(peak, m)
        if exact and (m > 65504 or not np.array_equal(v, v.astype('f2').astype('f8'))):
            exact = False
        with np.errstate(under='ignore', over='ignore'):
            v *= v
            ss += float(v.sum())
            v *= v
            qq += float(v.sum())
    dead = None
    if axis is not None and a.ndim > 1 and a.size:
        dead = int(np.sum(~np.any(a, axis=tuple((i for i in range(a.ndim) if i != axis)))))
    ok = math.isfinite(ss) and math.isfinite(qq)
    return dict(elements=int(total), active=nonzero, invalid=bad, zero=int(total - nonzero - bad), density=nonzero / max(1, total), energy_fraction=(min(1.0, ss / qq * ss / max(1, total)) if qq else 0.0) if ok else None, rms=math.sqrt(ss / max(1, total)) if ok else None, peak=peak, dead_channels=dead, axis=axis, rail=rail if a.dtype in (np.int8, np.uint8) else None, exact_fp16=bool(exact and a.size > 0))

__all__ = ['attributes', 'nbit', 'nbit_values', 'axis_of', 'centered', 'role', 'sample_metrics']
