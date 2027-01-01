# Neuron Workshop | Weight-Space Programming & Model Surgery

## What’s new in 210.3

Open **Checkpoints** and choose **Collect and compress**. Workshop automatically creates a lossless archive and compares every byte against your originals. Give it a folder of related revisions to store repeated blocks once. The original files stay in place.

[Storage guide](STORAGE.md) · [Application and research agreement](AGREEMENT.md) · [Advanced tools and dependencies](ADVANCED.md)

The historical collector now compresses snapshots by default. Use the storage guide for commands, restore instructions and compatibility with older experiments. Generated Python tests require a separate unlock and a local Docker engine.

## First session

See [the setup guide](README.md) for the Windows download or Python setup. In Studio, choose **Run example** first. For your own inputs, select a local model and try **Inspect** before changing any weights. Use **Live Surgery** for reversible edits and **Research lab** for focused experiments.

The command examples use the bundled Windows launcher. In a source checkout, replace the launcher with `python -B NeuronWorkshop/workshop.py` and use the paths for your system. The program can create a working history. Make sure your output and project locations are new.

## Your own data

A panel is a JSON file inside Inputs. Each row is the vector **entering** the selected projection, with a unique ID and optional acceptable output indices. This two-feature example needs a matrix with two input columns. The output is a class or token index. The leading channels are contributions to the change in the winning score gap.

```json
{"cases":[
  {"id":"item-1","input":[1,0],"accept":[0]},
  {"id":"item-2","input":[1,0.9],"accept":[1]}
]}
```

Store that as `panel.json`. When a bias applies, specify its tensor name in `bias`. Set `transpose` to true for weights stored as inputs by outputs. In Studio, choose the matrix and method in the menus. For the command line include `target` and `mode` in a separate `plan.json` alongside the panel.

```json
{"mode":"edit","target":"head","panel":"panel.json","edits":[{"row":1,"column":0,"delta":0.3}]}
```

```powershell
.\workshop.cmd lab .\model.safetensors .\History .\plan.json --output .\preview.json
.\workshop.cmd lab .\model.safetensors .\History .\plan.json --stage RECEIPT
```

Substitute the receipt from the preview. Use `--parent REVISION` to branch from a saved revision. Opening a project may create a history directory. Previews leave the source weights untouched. A stage request recalculates the proposal, checks the preview receipt, re-encodes it with the selected storage format, and checks the resulting values before publication. The lab blocks ungraded or regressing proposals. Repair, feedback and distillation also need at least one gain on a separate evaluation panel. A passing panel is limited to those cases. Use a fresh final test after selecting changes.

## Local language models

Use a local Hugging Face causal language model folder with SafeTensors weights that fits CPU memory in FP32. Supply token IDs in `prompts.json`, for example `{"cases":[{"id":"one","ids":[1,8,9]}]}`. Text rows also work when the tokenizer is present. Supply `accept` with valid next-token indices to grade results.

```powershell
.\workshop.cmd capture .\Workspace\Inputs\MyModel .\prompts.json .\Workspace\Inputs\panel.json
```

The capture checks that a linear output head reproduces the original logits and top token. Use the corresponding output head in Workshop. A tied or transformed head may have no independent editable tensor. Frozen-feature replay measures the selected layer or pair only. Any change to the upstream network, including a tied embedding, needs new captures and full inference checks. Use the existing [runtime adapters](NeuronWorkshop/ADAPTERS.md) for other model families.

## Methods and boundaries

| Method | Inputs and scope |
| --- | --- |
| Inspect | Density, empty rows, RMS and peak coefficient. No labels needed. |
| Compare | Compare the selected projection against `against`, defaulting to the original model. |
| Edit | Sum coordinate deltas. The cached affine calculation is checked against a direct replay. |
| Cascade | Add `input_layer`, optional `input_bias` and a ReLU, SiLU or GELU `activation`. Use `layer` values `in` or `out`. Compare each edit group alone and both together. |
| Portfolio | Supply an independent `belief` probability vector per row. Compare every subset of up to eight edits. The ranking estimates gains and losses. Staging uses all listed edits. Remove unwanted edits and rerun the preview first. |
| Repair | Fit pairwise class margins on `practice.json`. The evaluation panel must have separate IDs and features. |
| Feedback | Include `previous`, `chosen` and `vote` of −1, 0 or 1 in practice rows. Each preview starts with a new active zone. Silent votes leave weights unchanged. |
| Precision | Simulate 4-bit or 1.25-bit reconstruction. This changes numerical values and preserves the native storage type. |
| Stream | Test row-gather replay against dense scores. Optional practice inputs determine page order. The matrix is first materialized for packing. This is a measured projection experiment, without a whole-model memory claim. |
| Split | Preview splitting a quarter of the intermediate channels across two matrices. Use Live Surgery's structural tools for a persistent architecture change. |
| Graft | Select a donor file, donor tensor and blend strength. Equal dimensions alone cannot establish compatible semantics. |
| Distill | Include `teacher` logits in practice rows. The evaluation set stays separate. |

These methods take finite numeric matrices. The in-memory lab caps each matrix at 33,554,432 elements, and staging at 100,000 changed coordinates. Use the tiled Weights view and the original Live Surgery tools for larger jobs. Check [formats](NeuronWorkshop/FORMATS.md) before editing. Original weights, checkpoint history, and sidecar files should be backed up separately.

[Live Surgery guide](NeuronWorkshop/WORKBENCH.md) · [Code search](NeuronWorkshop/catalog210.json)
