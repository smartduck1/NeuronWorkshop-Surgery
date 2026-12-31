"""Native CPU model-folder verification. Requires diffusers, torch and safetensors.

Builds random weights locally. This exercises serialization and a deterministic
forward pass only. Neither image quality nor learning is under test.
"""

import hashlib
import json
import tempfile
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from diffusers import DDIMScheduler, LDMPipeline, UNet2DModel, VQModel

from workshop_core import Project
from workshop_core.history import undo, verify_bake


def pipeline():
    net = UNet2DModel(
        sample_size=16,
        in_channels=3,
        out_channels=3,
        layers_per_block=1,
        block_out_channels=(16, 32),
        norm_num_groups=8,
        down_block_types=("DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D"),
    )
    decoder = VQModel(
        block_out_channels=(16,),
        norm_num_groups=8,
        num_vq_embeddings=32,
        sample_size=16,
        mid_block_add_attention=False,
    )
    schedule = DDIMScheduler(num_train_timesteps=20)
    return LDMPipeline(vqvae=decoder, unet=net, scheduler=schedule)


def forward(m):
    m.set_progress_bar_config(disable=True)
    g = torch.Generator(device="cpu").manual_seed(102)
    value = m(generator=g, num_inference_steps=4, output_type="np").images
    assert value.shape == (1, 16, 16, 3) and np.isfinite(value).all()
    return value


def check(folder):
    torch.set_num_threads(1)
    torch.manual_seed(811)
    p = pipeline()
    src = folder / "components"
    p.save_pretrained(src, safe_serialization=True)
    p.unet.eval()
    p.vqvae.eval()
    baseline = forward(p)
    project = Project(src, folder / "history")
    edits = []
    for comp, target, index, delta in (
        ("unet", "conv_out.bias", 0, 0.25),
        ("vqvae", "decoder.conv_out.bias", 1, 0.125),
    ):
        name = comp + "::" + target
        edits.append({"op": "add", "target": name, "slice": [index], "value": delta})
        with torch.no_grad():
            getattr(p, comp).get_parameter(target)[index].add_(delta)
    reference = forward(p)
    assert np.any(reference != baseline)
    r = project.stage({"edits": edits})
    out = folder / "result"
    project.bake(r, out, weights_only=True)
    _, fresh = verify_bake(out)
    q = LDMPipeline.from_pretrained(fresh.path, local_files_only=True)
    for part in ("unet", "vqvae"):
        expected = getattr(p, part).state_dict()
        actual = getattr(q, part).state_dict()
        assert set(actual) == set(expected)
        for k, t in expected.items():
            torch.testing.assert_close(t, actual[k], rtol=0, atol=0)
    measured = forward(q)
    np.testing.assert_array_equal(reference, measured)
    restore = folder / "original"
    assert undo(out, project.root, restore)["exact_files"]
    base = LDMPipeline.from_pretrained(restore / "model", local_files_only=True)
    np.testing.assert_array_equal(forward(base), baseline)
    return dict(
        components=sorted(fresh.members),
        files=len(fresh.files),
        tensors=len(fresh.slots),
        output_values=int(measured.size),
        changed_values=int(np.sum(measured != baseline)),
        mismatches=int(np.sum(reference != measured)),
        sha256=hashlib.sha256(measured.tobytes()).hexdigest(),
        exact_files=True,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(check(Path(d)), sort_keys=True))
