"""Prepare reproducible clean, band-limited packet dropout and echo variants of mono 16 kHz audio."""
from __future__ import annotations
import hashlib
import numpy as np
from scipy import signal
from workshop_lab.sweep.sweep_inputs import mobile

def sha(x):
    return hashlib.sha256(x).hexdigest()

def variants(a, key):
    seed = int(sha(('channel-test-187/' + key).encode())[:16], 16)
    rng = np.random.default_rng(seed)
    a = np.asarray(a,dtype='f')
    if a.ndim!=1 or a.size<2 or not np.isfinite(a).all():raise ValueError('Expected finite mono audio')
    a = a[:48000].copy()
    narrow = mobile(a).astype('f')
    count=min(4000,max(1,len(narrow)//4))
    margin=min(3200,len(narrow)//8)
    idx = int(rng.integers(margin, len(narrow)-count-margin+1))
    narrow[idx:idx + count] = 0
    hiss = signal.sosfilt(signal.butter(3, [60, 1300], fs=16000, btype='bandpass', output='sos'), rng.standard_normal(len(a)))
    echo = np.zeros(2201)
    echo[[0, 411, 997, 2200]] = [1.0, 0.44, -0.27, 0.19]
    distant = signal.fftconvolve(a, echo)[:len(a)]
    distant += hiss * np.linalg.norm(distant) / max(np.linalg.norm(hiss),1e-12) * 10 ** (-7 / 20)
    distant /= max(1.0, np.max(np.abs(distant)))
    return dict(clean=a, packet=narrow, far=distant.astype('f'))

__all__ = ['variants']
