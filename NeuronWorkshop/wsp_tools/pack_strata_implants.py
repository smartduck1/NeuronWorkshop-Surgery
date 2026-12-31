"""Join user-supplied low-rank paths and construct bounded arithmetic and syntax circuits.

The source list is explicit. Each entry is (label, safetensors_path, gain).
For raw pairs gain is the full forward multiplier. For WSP factors that
record wsp_scales it multiplies the stored per-target scale. Use the main
LoRA command for PEFT directories so alpha and rank patterns are resolved.
Target names are preserved unless a map is supplied.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from safetensors.torch import load_file,save_file
import torch

from workshop_core.common import as_int,name_ok,number,require
from .wsp_factors import digest,metadata,new_file,norm,pairs,parse_scales


def map_hf_to_strata(hf_mod: str,*,names=None,prefix="model.llm.layers"):
    """Translate an explicit legacy Strata suffix map. Unmapped targets fail closed."""
    match=re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$",name_ok(hf_mod))
    mapping=HF_TO_STRATA_SUFFIX if names is None else names
    require(match is not None and match[2]in mapping,"Unmapped layer or module name")
    return f"{name_ok(prefix)}.{int(match[1])}.{name_ok(mapping[match[2]])}"


def load_pairs(path,*,gain=1.):
    """Read raw or WSP-scaled LoRA factors on CPU, with each scale applied exactly once."""
    require(number(gain)!=0,"Use a nonzero source gain")
    source=Path(path)
    require(source.name!="adapter_model.safetensors"or not source.with_name("adapter_config.json").exists(),
            "Use stage_lora for PEFT directories with scaling and rank patterns")
    token=digest(source)
    data=load_file(str(source),device="cpu")
    slots=pairs(data)
    require(slots,"No paired inputs in this file")
    require(set(data)=={k for pair in slots.values()for k in pair},
            "Extra state in factor source. Separate nonlinear components before packing")
    scales=parse_scales(metadata(source).get("wsp_scales"),slots)
    require(digest(source)==token,"Changed adapter source")
    result={}
    for key,(a,b)in slots.items():
        A=data[a].float().contiguous().clone()
        B=(data[b].float()*(gain*scales[key])).contiguous()
        require(bool(torch.isfinite(A).all()and torch.isfinite(B).all()) and norm((A.double(),B.double()))>0,
                "Nonfinite or empty task direction")
        result[key]=(A,B)
    return result


def collect(sources,*,names=None):
    """Group a sequence of adapter files by mapped target and validate dimensions."""
    groups=defaultdict(list)
    seen=set()
    mapped=set()
    for label,path,scale in sources:
        require(name_ok(label)not in seen,"Give each adapter one distinct label")
        seen.add(label)
        targets=set()
        for raw,(a,b)in load_pairs(path,gain=scale).items():
            key=raw if names is None else names(raw)if callable(names) else names.get(raw)
            require(name_ok(key)not in targets,"Ambiguous adapter mapping")
            mapped.add(raw)
            targets.add(key)
            if groups[key]:
                old=groups[key][0]
                require(old[1].size(1)==a.size(1)and old[2].size(0)==b.size(0),"Incompatible adapter shapes")
            groups[key].append((label,a,b))
    require(groups,"Supply (label, file, gain) entries for the adapters to combine")
    if names is not None and not callable(names):
        require(mapped==set(names),"Unused or incomplete adapter mapping")
    return dict(groups)


def bundle(sources,output,*,names=None):
    """Stack factors so the product is the sum of scaled updates. Reopen and verify the file."""
    groups=collect(sources,names=names)
    weights={}
    report={}
    for target,items in groups.items():
        A=weights[target+".lora_A"]=torch.cat([a for _,a,_ in items],dim=0)
        B=weights[target+".lora_B"]=torch.cat([b for _,_,b in items],dim=1)
        size=norm((A.double(),B.double()))
        require(size>0,"Stacked directions cancel completely")
        report[target]=dict(rank=A.size(0),sources=[k for k,_,_ in items],norm=size)
    with new_file(output)as tmp:
        save_file(weights,tmp,metadata={"format":"workshop.additive.v1",
                  "wsp_scales":json.dumps({k:1. for k in report},sort_keys=True)})
        changed=load_file(tmp)
        require(changed.keys()==weights.keys()and all(torch.equal(changed[k],v)for k,v in weights.items()),
                "Unreadable or changed combined factors")
    return report

HF_TO_STRATA_SUFFIX = {'self_attn.q_proj.linear': 'attn.wq_du.weight', 'self_attn.k_proj.linear': 'attn.wk_dv.weight', 'self_attn.o_proj.gate_proj': 'attn.gate_attn.weight', 'self_attn.o_proj.linear': 'attn.wo_ud.weight', 'self_attn.relative_position_bias.linear': 'attn.wr_du.weight', 'mlp_message_gate.message_gate_proj': 'controllers.mlp.gain_weight', 'mlp_message_gate.forget_gate_proj': 'controllers.mlp.forget_weight'}

def build_exact_carry_relu_weights(n_digits: int=16, max_k: int=9) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One carry and borrow pass over least-significant-first integer digits. Repeat to propagate.
Carries saturate at max_k per pass. The fixed-width result wraps at the most significant digit."""
    as_int(n_digits, 'digits', 1, 512)
    as_int(max_k, 'carry limit', 1, 1024)
    require(n_digits * n_digits * (2 * max_k + 2) <= 2 ** 24, 'Select a smaller arithmetic frame')
    units_per_digit = 2 * max_k + 2
    H = n_digits * units_per_digit
    W1 = torch.zeros(H, n_digits, dtype=torch.float32)
    b1 = torch.zeros(H, dtype=torch.float32)
    W2 = torch.zeros(n_digits, H, dtype=torch.float32)
    for i in range(n_digits):
        base = i * units_per_digit
        for idx, k in enumerate(range(1, max_k + 1)):
            u_lo = base + 2 * idx
            u_hi = base + 2 * idx + 1
            W1[u_lo, i] = 1.0
            b1[u_lo] = -(10.0 * k - 1.0)
            W1[u_hi, i] = 1.0
            b1[u_hi] = -(10.0 * k)
            W2[i, u_lo] = -10.0
            W2[i, u_hi] = +10.0
            if i + 1 < n_digits:
                W2[i + 1, u_lo] = +1.0
                W2[i + 1, u_hi] = -1.0
        u_blo = base + 2 * max_k
        u_bhi = base + 2 * max_k + 1
        W1[u_blo, i] = -1.0
        b1[u_blo] = 0.0
        W1[u_bhi, i] = -1.0
        b1[u_bhi] = -1.0
        W2[i, u_blo] = +10.0
        W2[i, u_bhi] = -10.0
        if i + 1 < n_digits:
            W2[i + 1, u_blo] = -1.0
            W2[i + 1, u_bhi] = +1.0

    return (W1.contiguous(), b1.contiguous(), W2.contiguous())

def build_code_coherence_relu_weights() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map a 16-value syntax and activity state to diagnostic features through a 32-unit ReLU layer.
Input order is parentheses, brackets, braces, indentation, in-string, code, open tag, two similarities, repetition, error, verification and four reserved values."""
    W1 = torch.zeros(32, 16, dtype=torch.float32)
    b1 = torch.zeros(32, dtype=torch.float32)
    W2 = torch.zeros(16, 32, dtype=torch.float32)
    for idx, ch in enumerate((0, 1, 2)):
        u0, u1 = (2 * idx, 2 * idx + 1)
        W1[u0, ch] = 1.0
        b1[u0] = 0.0
        W1[u1, ch] = 1.0
        b1[u1] = -1.0
        W2[ch, u0] = 1.0
        W2[ch, u1] = -1.0
    for idx, ch in enumerate((0, 1, 2)):
        u = 6 + idx
        W1[u, ch] = -1.0
        b1[u] = 0.0
        W2[3, u] = 1.0
    W1[9, 0] = 1.0
    W1[9, 1] = 1.0
    W1[9, 2] = 1.0
    b1[9] = -3.0
    W2[4, 9] = 0.25
    W1[10, 3] = 0.25
    b1[10] = 0.0
    W2[5, 10] = 1.0
    W1[11, 4] = 1.0
    b1[11] = 0.0
    W2[6, 11] = 1.0
    W1[12, 5] = 1.0
    b1[12] = 0.0
    W2[7, 12] = 1.0
    W1[13, 6] = 1.0
    b1[13] = 0.0
    W2[8, 13] = 1.0
    W1[14, 8] = 100.0
    b1[14] = -99.0
    W2[9, 14] = 1.0
    W1[15, 8] = -2.0
    b1[15] = 1.0
    W2[10, 15] = 1.0
    W1[16, 8] = 3.0
    b1[16] = -1.95
    W1[17, 8] = 3.0
    b1[17] = -2.88
    W2[11, 16] = 1.0
    W2[11, 17] = -1.0
    W1[18, 7] = 2.0
    b1[18] = -1.1
    W2[12, 18] = 1.0
    W1[20, 9] = 0.25
    b1[20] = -0.25
    W2[13, 20] = 1.0
    W1[21, 10] = 1.0
    b1[21] = 0.0
    W2[14, 21] = 1.0
    W1[22, 11] = 1.0
    b1[22] = 0.0
    W2[15, 22] = 1.0
    return (W1.contiguous(), b1.contiguous(), W2.contiguous())
