"""Check PEFT inference against models baked by another Python interpreter.

Run from a Workshop source directory with PyTorch, PEFT and SafeTensors.
Supply a separate NumPy-only Python with --editor if available. All inputs
are generated offline. The final inference uses an undecorated network.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def edit(folder):
    """Edit and restore in a process that never imports the training libraries."""
    from workshop_core import Project
    from workshop_core.adapters import stage_lora
    from workshop_core.history import undo, verify_bake

    rows = []
    for d in sorted(folder.iterdir()):
        if not d.is_dir():
            continue
        try:
            model = d / "base.safetensors"
            j = Project(model, d / "history")
            peek = stage_lora(j, d / "adapter", preview=True)
            check(
                not list((j.root / "revisions").iterdir()), "Preview wrote a revision"
            )
            merged = stage_lora(j, d / "adapter")
            check(peek["targets"] == merged["targets"], "Adapter preview drift")
            rev = merged["revision"]
            # Disconnect both inputs to the merge before committing the model.
            (d / "adapter").rename(d / "disconnected")
            j.bake(rev, d / "final", weights_only=True)
            verify_bake(d / "final")
            check(
                undo(d / "final", j.root, d / "undo")["exact_files"], "Recovery failed"
            )
            check(
                model.read_bytes() == (d / "undo/model" / model.name).read_bytes(),
                "Parent differs",
            )
            rows.append(
                dict(
                    case=d.name,
                    weights=merged["changes"],
                    identities=merged["identities"],
                    exact_undo=True,
                )
            )
        except Exception as exc:
            raise RuntimeError(d.name + " failed") from exc
    check(
        not {"peft", "torch", "transformers", "safetensors"}.intersection(sys.modules),
        "Editor imported a model framework",
    )
    return dict(
        editor=sys.version.split()[0],
        numpy=np.__version__,
        frameworks_loaded=False,
        cases=rows,
    )


def reference(editor):
    import peft
    import torch
    from safetensors.torch import load_file, save_file
    from torch import nn

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = nn.Linear(6, 10)
            self.out = nn.Linear(10, 4)
            self.nobias = nn.Linear(6, 4, bias=False)
            self.emb = nn.Embedding(21, 6)
            self.conv = nn.Conv2d(3, 7, (3, 2))
            self.temporal = nn.Conv1d(2, 5, 3)
            self.spatial = nn.Conv3d(3, 4, (2, 3, 2))

        def forward(self, tokens, pixels, audio, video):
            x = self.emb(tokens)
            return (
                self.out(torch.tanh(self.m(x))) + self.nobias(x),
                self.conv(pixels),
                self.temporal(audio),
                self.spatial(video),
            )

    def lora(*names, **kwargs):
        return peft.LoraConfig(r=2, lora_alpha=3, target_modules=list(names), **kwargs)

    configs = {
        "matrix_dora": lora("m", "nobias", use_dora=True),
        "image_dora": lora("conv", use_dora=True),
        "volume_dora": lora("spatial", "temporal", use_dora=True),
        "token_dora": lora("emb", use_dora=True),
        "token_lora": lora("emb", "nobias", use_rslora=True),
        "conv_lora": lora("conv", "temporal", "spatial"),
        "rank_pattern": lora(
            "out",
            "nobias",
            rank_pattern={"out": 3},
            alpha_pattern={"nobias": 7},
            use_rslora=True,
        ),
        "bias": lora("m", "out", bias="lora_only"),
        "extra_bias": lora("out", bias="all"),
        "lora_bias": lora("out", "m", lora_bias=True),
        "whole_head": lora("m", modules_to_save=["out"]),
        "ia3": peft.IA3Config(
            target_modules=["m", "out", "conv"], feedforward_modules=["out"]
        ),
        "ia3_conv": peft.IA3Config(
            target_modules=["m", "conv"],
            feedforward_modules=["conv"],
        ),
        "loha_matrix": peft.LoHaConfig(
            target_modules=["m", "conv"], r=2, alpha=3, use_effective_conv2d=False
        ),
        "loha_image": peft.LoHaConfig(
            target_modules=["out", "conv"], r=2, alpha=3, use_effective_conv2d=True
        ),
        "lokr_matrix": peft.LoKrConfig(
            target_modules=["m", "conv"], r=2, alpha=3, use_effective_conv2d=False
        ),
        "lokr_image": peft.LoKrConfig(
            target_modules=["m", "conv"], r=2, alpha=3, use_effective_conv2d=True
        ),
        "lokr_decomposed": peft.LoKrConfig(
            target_modules=["m", "out"],
            r=1,
            alpha=1,
            decompose_both=True,
            decompose_factor=5,
        ),
    }
    torch.manual_seed(2051)
    inputs = [
        (
            torch.randint(0, 21, (n, 7)),
            torch.randn(n, 3, 11, 13),
            torch.randn(n, 2, 17),
            torch.randn(n, 3, 5, 7, 5),
        )
        for n in (1, 3, 6)
    ]
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        originals = {}
        expected = {}
        for case, config in configs.items():
            d = folder / case
            d.mkdir()
            net = Network().eval()
            save_file(net.state_dict(), d / "base.safetensors")
            with torch.inference_mode():
                originals[case] = [net(*args) for args in inputs]
            adapted = peft.get_peft_model(net, config)
            with torch.no_grad():
                for name, value in adapted.named_parameters():
                    if value.requires_grad:
                        if "ia3_l" in name or "magnitude" in name:
                            value.uniform_(0.35, 1.65)
                        else:
                            value.normal_(0, 0.23)
            adapted.eval()
            with torch.inference_mode():
                expected[case] = [adapted(*args) for args in inputs]
            adapted.save_pretrained(d / "adapter", safe_serialization=True)
        command = [
            str(editor),
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            "--edit",
            str(folder),
        ]
        done = subprocess.run(command, capture_output=True, text=True, timeout=240)
        check(done.returncode == 0, done.stderr[-4000:])
        info = json.loads(done.stdout)
        check(len(info["cases"]) == len(configs), "Invalid number of completed merges")
        for row in info["cases"]:
            case = row["case"]
            d = folder / case
            model = Network().eval()
            target = d / "final/model/base.safetensors"
            check(
                [p.name for p in target.parent.iterdir()] == [target.name],
                "Adapter files in export",
            )
            model.load_state_dict(load_file(target), strict=True)
            errors = []
            changes = []
            with torch.inference_mode():
                for args, want, baseline in zip(
                    inputs, expected[case], originals[case], strict=True
                ):
                    out = model(*args)
                    for x, y, b in zip(out, want, baseline, strict=True):
                        errors.append(float((x - y).abs().max()))
                        changes.append(float((b - y).abs().max()))
                        torch.testing.assert_close(
                            x,
                            y,
                            atol=4e-6,
                            rtol=5e-6,
                            msg=lambda msg, case=case: case + " " + msg,
                        )
            check(max(changes) > 1e-4, "Vacuous adapter " + case)
            row.update(
                max_absolute_error=max(errors), effect=max(changes), batches=[1, 3, 6]
            )
        return dict(peft=peft.__version__, torch=str(torch.__version__), **info)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--editor", default=sys.executable)
    p.add_argument("--edit", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    print(json.dumps(edit(args.edit) if args.edit else reference(args.editor)))
