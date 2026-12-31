"""Measure waveform changes and stage a mixed-precision edit of a local ONNX synthesizer."""
from __future__ import annotations

import numpy as np
from workshop_core.common import as_int,number,optional,require
from workshop_core.edits import numeric
from .mixed_quant_export import stage_mixed

__all__=["snr_db","compare_audio","load_sess","build_surgical_vocoder"]


def _audio(a):
    v=numeric(a,np.float64)
    require(v.ndim in (1,2),"Use frames or frames by channels")
    return v


def snr_db(ref,hyp):
    """Energy ratio with a finite numerical floor. Compare the entire aligned signal."""
    a,b=_audio(ref),_audio(hyp)
    require(a.shape==b.shape,"Length or channel mismatch. Do not truncate scored audio.")
    return float(20*np.log10(max(np.linalg.norm(a),1.e-12)/max(np.linalg.norm(a-b),1.e-12)))


def compare_audio(ref,hyp,*,sample_rate,window=512,limit=1.,hop=None):
    """Compare duration, channel count, peak, clipping and time-frequency energy.

    Fixed sample rate, channel layout, frame alignment and gain are caller
    responsibilities. Missing frames never disappear from the comparison.
    """
    a,b=_audio(ref),_audio(hyp)
    as_int(sample_rate,"sample rate",1)
    as_int(window,"window",4,1<<20)
    hop=as_int(window//4 if hop is None else hop,"hop",1,window-2)
    require(number(limit)>0,"Set a positive clipping threshold")
    result=dict(sample_rate=sample_rate,reference_shape=list(a.shape),candidate_shape=list(b.shape),
                duration_change_s=(len(b)-len(a))/sample_rate,
                peak=float(np.max(np.abs(b))),clip_fraction=float(np.mean(np.abs(b)>=limit)),
                original_clip_fraction=float(np.mean(np.abs(a)>=limit)),aligned=a.shape==b.shape)
    if a.shape!=b.shape:
        return dict(result,snr_db=None,relative_spectrum_error=None,rmse=None)
    scale=np.hanning(window)[:,None]
    def frames(s):
        x=np.pad(s.reshape(len(s),-1),((window//2,window//2),(0,0)))
        # Always center the last frame. A simple step misses the tail at large hops.
        last=len(x)-window
        for i in range(0,last+hop,hop):
            i=min(i,last)
            yield np.abs(np.fft.rfft(x[i:i+window]*scale,axis=0))
    num=den=0.
    for p,q in zip(frames(a),frames(b),strict=True):
        num+=float(np.sum((p-q)**2))
        den+=float(np.sum(p*p))
    return dict(result,snr_db=snr_db(a,b),relative_spectrum_error=float(np.sqrt(num/max(den,1.e-30))),
                rmse=float(np.sqrt(np.mean((a-b)**2))))


def load_sess(path,*,provider="CPUExecutionProvider",threads=1):
    """Open a trusted ONNX speech graph on the requested execution provider."""
    ort=optional("onnxruntime","onnx")
    require(provider in ort.get_available_providers(),"Requested provider is unavailable")
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=as_int(threads,"threads",1)
    opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),opts,providers=[provider])
    require(session.get_providers()[0]==provider,"Unexpected runtime provider")
    return session


def build_surgical_vocoder(archive,plan,**settings):
    """Use an explicit layer plan. Staging never grants an acoustic quality verdict."""
    return stage_mixed(archive,plan,**settings)
