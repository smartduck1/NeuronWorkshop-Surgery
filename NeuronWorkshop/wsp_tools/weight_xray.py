"""Trace nonfinite values and compare intermediate output statistics in PyTorch or ONNX."""

from __future__ import annotations
import json, os, struct, tempfile

import numpy as np

import onnx

from onnx import numpy_helper

import onnxruntime as ort


class LiveWeightDebugger:
    """Attachable PyTorch live weight + activation hook skeleton.

    Usage:
        with LiveWeightDebugger(model, max_modules=64) as dbg:
            out = model(x)
        dbg.print_summary()
    """

    def __init__(self, model, module_filter=None):
        self.model = model
        self.module_filter = module_filter
        self.hooks = []
        self.records = {}

    def _make_hook(self, name, mod):

        def hook(_m, _inp, out):
            import torch

            t = out[0] if isinstance(out, (tuple, list)) else out
            if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.numel() == 0:
                return
            x = t.detach().float()
            n_nan = int(torch.isnan(x).sum().item())
            n_inf = int(torch.isinf(x).sum().item())
            ax = x.abs()
            rms = float(x.pow(2).mean().sqrt().item())
            mx = float(ax.max().item())
            med = float(ax.median().item())
            dead_frac = float((ax < 1e-06).float().mean().item())
            w_max = None
            if (
                hasattr(mod, "weight")
                and isinstance(mod.weight, torch.Tensor)
                and mod.weight.is_floating_point()
            ):
                w_max = float(mod.weight.detach().float().abs().max().item())
            rec = self.records.setdefault(name, [])
            rec.append(
                {
                    "shape": list(x.shape),
                    "rms": round(rms, 5),
                    "max": round(mx, 4),
                    "outlier_ratio": round(mx / max(med, 1e-06), 1),
                    "dead_pct": round(100.0 * dead_frac, 1),
                    "nan_inf": n_nan + n_inf,
                    "w_max": round(w_max, 4) if w_max is not None else None,
                }
            )

        return hook

    def __enter__(self):
        import torch.nn as nn

        for name, mod in self.model.named_modules():
            if not name:
                continue
            if self.module_filter is not None and (not self.module_filter(name, mod)):
                continue
            if self.module_filter is None and (
                not isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.LayerNorm, nn.LSTM))
            ):
                continue
            self.hooks.append(mod.register_forward_hook(self._make_hook(name, mod)))
        return self

    def __exit__(self, *_):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def findings(self):
        alerts = []
        for name, calls in self.records.items():
            last = calls[-1]
            if last["nan_inf"] > 0:
                alerts.append(("CRIT", name, f"NaN/Inf activations ({last['nan_inf']})"))
            elif last["rms"] < 1e-05:
                alerts.append(("WARN", name, f"Activation collapse (rms={last['rms']:.2e})"))
            elif last["outlier_ratio"] > 80.0 and last["max"] > 10.0:
                alerts.append(
                    (
                        "WARN",
                        name,
                        f"Activation outlier spike (max={last['max']:.1f}, max/med={last['outlier_ratio']:.0f}x)",
                    )
                )
            elif last["dead_pct"] > 70.0:
                alerts.append(
                    ("INFO", name, f"High sparsity/dead activations ({last['dead_pct']:.1f}% zero)")
                )
        return alerts


class LiveOnnxProbe:
    """Non-invasive ONNX live execution debugger: instruments a temporary copy of any ONNX graph
    to expose intermediate layer outputs during real inference without touching the original file.
    """

    PROBE_OPS = {
        "Conv",
        "ConvTranspose",
        "MatMul",
        "Gemm",
        "QLinearConv",
        "QLinearMatMul",
        "MatMulNBits",
        "LayerNormalization",
        "InstanceNormalization",
        "BatchNormalization",
        "ConvInteger",
    }

    def __init__(self, onnx_path, max_taps=60, threads=8):
        self.onnx_path = onnx_path
        self.model = onnx.load(onnx_path)
        self.orig_outputs = [o.name for o in self.model.graph.output]
        self.taps = []
        cand_taps = []
        for idx, node in enumerate(self.model.graph.node):
            if node.op_type in self.PROBE_OPS and node.output:
                out_name = node.output[0]
                if out_name and out_name not in self.orig_outputs:
                    cand_taps.append((idx, node.op_type, node.name or f"node_{idx}", out_name))
        if len(cand_taps) > max_taps:
            idxs = np.linspace(0, len(cand_taps) - 1, max_taps, dtype=int)
            cand_taps = [cand_taps[i] for i in idxs]
        self.taps = cand_taps
        existing = set(self.orig_outputs)
        for _, _, _, out_name in self.taps:
            if out_name not in existing:
                vi = onnx.ValueInfoProto()
                vi.name = out_name
                self.model.graph.output.append(vi)
                existing.add(out_name)
        self._tmp = tempfile.NamedTemporaryFile(suffix=".onnx", delete=False)
        self._tmp.close()
        onnx.save(self.model, self._tmp.name)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(self._tmp.name, so, providers=["CPUExecutionProvider"])
        self.all_out_names = [o.name for o in self.sess.get_outputs()]

    def run_and_probe(self, feed_dict):
        vals = self.sess.run(self.all_out_names, feed_dict)
        by_name = dict(zip(self.all_out_names, vals))
        orig = {k: by_name[k] for k in self.orig_outputs}
        layer_stats = []
        for idx, op, nname, oname in self.taps:
            arr = by_name.get(oname)
            if arr is None or not np.issubdtype(arr.dtype, np.floating) or arr.size == 0:
                continue
            a = arr.astype(np.float32, copy=False)
            n_bad = int(np.isnan(a).sum() + np.isinf(a).sum())
            aa = np.abs(a)
            rms = float(np.sqrt(np.mean(a * a)))
            mx = float(np.max(aa))
            p50 = float(np.median(aa))
            p999 = float(np.percentile(aa, 99.9))
            dead = float(np.mean(aa < 1e-06)) * 100.0
            layer_stats.append(
                {
                    "idx": idx,
                    "op": op,
                    "node": nname,
                    "tensor": oname,
                    "shape": list(a.shape),
                    "rms": round(rms, 5),
                    "max": round(mx, 4),
                    "p999": round(p999, 4),
                    "outlier": round(mx / max(p50, 1e-06), 1),
                    "dead_pct": round(dead, 1),
                    "bad": n_bad,
                }
            )
        return (orig, layer_stats)

    def close(self):
        try:
            del self.sess
            if os.path.exists(self._tmp.name):
                os.remove(self._tmp.name)
        except Exception:
            pass


def scan_onnx(path):
    m = onnx.load(path)
    sz_mb = os.path.getsize(path) / 1000000.0
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    alerts = []
    fp32_mb = fp16_mb = int8_mb = int4_mb = 0.0
    fp16_safe_mb = 0.0
    worst_outlier = (0.0, "")
    worst_sat = (0.0, "")
    dead_tensors = 0
    nan_tensors = 0
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        nbytes = arr.nbytes / 1000000.0
        if arr.size < 32:
            continue
        if arr.dtype == np.float32:
            fp32_mb += nbytes
            if np.isnan(arr).any() or np.isinf(arr).any():
                nan_tensors += 1
                alerts.append(("CRIT", init.name, "NaN/Inf in FP32 weights"))
                continue
            aa = np.abs(arr)
            mx = float(aa.max())
            med = float(np.median(aa))
            if mx < 1e-07:
                dead_tensors += 1
                alerts.append(("WARN", init.name, f"All-zero weight tensor ({list(arr.shape)})"))
            ratio = mx / max(med, 1e-07)
            if ratio > worst_outlier[0]:
                worst_outlier = (ratio, f"{init.name} (max={mx:.2f}, med={med:.4f})")
            if ratio > 150.0 and mx > 5.0 and (arr.size >= 4096):
                alerts.append(
                    ("WARN", init.name, f"Extreme weight outlier {ratio:.0f}x (max={mx:.2f})")
                )
            if arr.ndim >= 2 and arr.shape[0] >= 16:
                row_norms = np.linalg.norm(arr.reshape(arr.shape[0], -1), axis=1)
                n_dead = int((row_norms < 1e-06).sum())
                if n_dead > 0:
                    alerts.append(
                        ("INFO", init.name, f"{n_dead}/{arr.shape[0]} dead output channels")
                    )
            if mx < 100.0:
                fp16_safe_mb += nbytes
        elif arr.dtype == np.float16:
            fp16_mb += nbytes
            if np.isnan(arr).any() or np.isinf(arr).any():
                nan_tensors += 1
                alerts.append(("CRIT", init.name, "NaN/Inf in FP16 weights"))
        elif arr.dtype in (np.int8, np.uint8):
            if "NBits" in init.name or arr.shape[-1] == 16:
                int4_mb += nbytes
            else:
                int8_mb += nbytes
            lo, hi = (-128, 127) if arr.dtype == np.int8 else (0, 255)
            sat = float(np.mean((arr == lo) | (arr == hi))) * 100.0
            if sat > worst_sat[0] and arr.size >= 4096:
                worst_sat = (sat, init.name)
            if sat > 5.0 and arr.size >= 4096:
                alerts.append(
                    ("WARN", init.name, f"High INT8 rail saturation ({sat:.1f}% at rails)")
                )
    fp16_save_mb = round(fp16_safe_mb * 0.5, 1)
    top_ops = sorted(ops.items(), key=lambda kv: -kv[1])[:5]
    return {
        "file": os.path.basename(path),
        "mb": round(sz_mb, 2),
        "dtypes_mb": {
            "fp32": round(fp32_mb, 1),
            "fp16": round(fp16_mb, 1),
            "int8": round(int8_mb, 1),
            "int4": round(int4_mb, 1),
        },
        "fp16_savings_mb": fp16_save_mb if fp32_mb > 5.0 else 0.0,
        "nan_inf": nan_tensors,
        "dead_tensors": dead_tensors,
        "worst_outlier": f"{worst_outlier[0]:.0f}x {worst_outlier[1]}"
        if worst_outlier[0] > 0
        else "n/a",
        "worst_int8_sat": f"{worst_sat[0]:.2f}% {worst_sat[1]}" if worst_sat[0] > 0 else "n/a",
        "top_ops": top_ops,
        "alerts": alerts[:8],
        "n_alerts": len(alerts),
    }


def scan_gguf(path):
    """Lightweight zero-copy GGUF header & metadata auditor (never loads 2GB weights into RAM)."""
    sz_mb = os.path.getsize(path) / 1000000.0
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return {
                "file": os.path.basename(path),
                "mb": round(sz_mb, 1),
                "error": "Invalid GGUF magic",
            }
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    return {
        "file": os.path.basename(path),
        "mb": round(sz_mb, 1),
        "gguf_ver": ver,
        "tensors": n_tensors,
        "kv_pairs": n_kv,
    }


def load_voice_bin(path,*,config=None,dtype="<f4",shape=None):
    """Read finite voice embeddings with caller-defined layout and optional sidecar name."""
    dtype=np.dtype(dtype)
    if dtype.kind!="f" or os.path.getsize(path)%dtype.itemsize:
        raise ValueError("Expected complete floating-point voice embeddings")
    data=np.fromfile(path,dtype=dtype)
    if not data.size or not np.isfinite(data).all():raise ValueError("Invalid voice embeddings")
    if shape is not None:data=data.reshape(shape)
    if config is None:config=os.path.join(os.path.dirname(path),"tts.json")
    if config is False:cfg={}
    else:
        with open(config,encoding="utf-8")as f:cfg=json.load(f)
    return (data, cfg)
