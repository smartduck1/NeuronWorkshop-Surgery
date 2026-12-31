"""Partition source waveforms and generate controlled variants for robust speech evaluation."""
from __future__ import annotations
import hashlib
import numpy as np
from scipy import signal
CROPS = (2, 4, 12)

def digest(path):
    from workshop_core.common import hashfile
    return hashfile(path)

def fingerprint(row):
    return hashlib.sha256(np.ascontiguousarray(row, dtype='<f2').tobytes()).hexdigest()

def partition(row):
    return 'screen' if int(fingerprint(row)[:8], 16) % 3 == 0 else 'audit'

def banks(root,rows,fit=False):
    """Yield grouped features from relative NPZ paths and explicit field lists."""
    from workshop_core.common import inside
    from pathlib import Path
    for row in rows:
        if row["split"]!=("train" if fit else "test"):continue
        path=inside(Path(root),row["file"])
        with np.load(path,allow_pickle=False)as data:
            x=np.stack([data[k]for k in row['fields']],1)
        if x.ndim!=3 or not x.size or not np.isfinite(x).all():raise ValueError("Bad feature matrix")
        yield row['label'],row['source'],x,path

def mobile(x):
    y = signal.sosfilt(signal.butter(5, [320, 3250], fs=16000, output='sos', btype='bandpass'), x)
    return signal.resample_poly(signal.resample_poly(y, 1, 2), 2, 1)[:len(x)]

def variants(wave, seed):
    rng = np.random.default_rng(seed)
    wave=np.asarray(wave,dtype='f')
    if wave.ndim!=1 or not wave.size or not np.isfinite(wave).all():raise ValueError('Expected finite mono audio')
    x = wave[:40000]
    p = mobile(x)
    hum = 0.25 * np.sin(np.arange(len(x)) * 2 * np.pi * 120 / 16000)
    noise = signal.lfilter([1.0], [1.0, -0.93], rng.standard_normal(len(x))) + hum
    p += noise * (np.linalg.norm(p) / max(np.linalg.norm(noise), 1e-08)) * 10 ** (-8 / 20)
    echo = np.zeros(3201)
    echo[[0, 385, 779, 1620, 3200]] = [1, 0.67, 0.53, -0.32, 0.17]
    far = np.concatenate([np.zeros(3200), signal.fftconvolve(x, echo)])[:40000]
    return [('short', wave[:14400]), ('phone8', p), ('echo', far), ('clean8', wave[:128000])]

__all__ = ['digest', 'fingerprint', 'partition', 'banks', 'mobile', 'variants']
