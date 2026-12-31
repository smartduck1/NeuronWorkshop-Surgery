"""Apply a deterministic bandpass and resampling test to a mono waveform."""
from __future__ import annotations
from scipy import signal

def mobile(x, *, rate=16000, low=320, high=3250):
    import numpy as np
    x=np.asarray(x,dtype="d")
    if not (x.ndim==1 and x.size and np.isfinite(x).all()and 0<low<high<=rate/4):
        raise ValueError("Expected finite mono and a valid passband")
    y = signal.sosfilt(signal.butter(5, [low, high], fs=rate, output='sos', btype='bandpass'), x)
    return signal.resample_poly(signal.resample_poly(y, 1, 2), 2, 1)[:len(x)]

__all__ = ['mobile']
