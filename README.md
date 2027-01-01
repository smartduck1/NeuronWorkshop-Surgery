# Neuron Workshop 210.2 | AI model surgery and repair tools

**Published by Hohasha**

Neuron Workshop is a local toolkit for inspecting neural network weights, tracing changed predictions and testing repairs. Live Surgery lets you edit a separate revision. Chain Trace shows where two revisions first differ. Compare gains and losses before exporting a model.

The tool library includes **636 Python modules across 24 categories**. The terminal guide covers **117 command forms**. Many modules work together inside the same workflow.

[636 core modules](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md) · [117 commands](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/COMMANDS.md) · [Search all collections offline](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/main/Workshop-Explorer.html?download=true)

Open the downloaded HTML file in your browser to search by task, tool or module. The catalog works offline. Source links open the public repositories.

## What’s new in 210.2

Open **Checkpoints** in the desktop app to compress, verify and restore entire training runs. The app checks every byte and keeps your original files. Group related versions in one folder to store repeated blocks only once.

[Storage guide](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/STORAGE.md) · [Application and research agreement](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/AGREEMENT.md) · [Advanced tools and dependencies](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/ADVANCED.md)

This release also restores automatic checkpoint collection, vocabulary loading, three synthetic curriculum generators and seven launchers. Generated Python tests in the restored evaluators require a separate interactive unlock and a local Docker engine.

## Research and historical tools

[110 research scripts](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/RESEARCH.md) · [713 historical files](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md) · [Download both collections](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/main/Hohasha-Workshop-Research-and-History.zip?download=true)

The source and Windows packages include the application, the research scripts and the historical collection.

## Find a tool

- [Preview a reversible weight edit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_live_surgery.py) with `wsp_tools.wsp_live_surgery`
- [Trace changes across checkpoints](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_chaintrace.py) with `wsp_tools.wsp_chaintrace`
- [Inspect the gap between two predictions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/margin.py) with `neuronkit.margin`
- [Explore candidate repairs](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/repair.py) with `neuronkit.repair`

Browse the source folders for [model editing and inspection](https://github.com/smartduck1/NeuronWorkshop-Surgery/tree/main/NeuronWorkshop/wsp_tools), [numerical tools](https://github.com/smartduck1/NeuronWorkshop-Surgery/tree/main/NeuronWorkshop/neuronkit), [experiments](https://github.com/smartduck1/NeuronWorkshop-Surgery/tree/main/NeuronWorkshop/workshop_lab) and [the Workshop core](https://github.com/smartduck1/NeuronWorkshop-Surgery/tree/main/NeuronWorkshop/workshop_core).

## Download Neuron Workshop

[Windows x64 · CPU](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/v210.2/NeuronWorkshop-210.2-Surgery-Windows-x64-CPU.zip?download=true)  ·  [Source ZIP](https://github.com/smartduck1/NeuronWorkshop-Surgery/releases/download/v210.2/NeuronWorkshop-210.2-Surgery-Source.zip)  ·  [SHA-256 checksums](https://github.com/smartduck1/NeuronWorkshop-Surgery/releases/download/v210.2/SHA256SUMS.txt)  ·  [Hugging Face mirror](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery)

The Windows ZIP includes the runtime. Both ZIPs include the same application source. In the extracted folder, open `NeuronWorkshop/TOOLBOX.html` to browse the built-in tool library.

![Research lab preview showing one gain, no losses and one retained decision in a two-case demonstration](Research-lab.png)

## Browse by task

| Category | Modules |
|---|---:|
| [Live Surgery](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#live-surgery) | 17 |
| [Reversible edits](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#reversible-edits) | 22 |
| [Checkpoint formats](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#checkpoint-formats) | 28 |
| [Combined networks](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#combined-networks) | 22 |
| [Teachers and experiments](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#teachers-and-experiments) | 15 |
| [Activation and donor wiring](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#activation-and-donor-wiring) | 15 |
| [Finalize and distribute](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#finalize-and-distribute) | 16 |
| [Repair margins and geometry](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#repair-margins-and-geometry) | 49 |
| [Find the first change](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#find-the-first-change) | 45 |
| [Combine edits](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#combine-edits) | 21 |
| [Connect across time](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#connect-across-time) | 33 |
| [Plan individual weight edits](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#plan-individual-weight-edits) | 42 |
| [Arithmetic and requests](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#arithmetic-and-requests) | 23 |
| [Grow and connect a model](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#grow-and-connect-a-model) | 33 |
| [Save, replay and roll back](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#save-replay-and-roll-back) | 22 |
| [Evaluate and stress test](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#evaluate-and-stress-test) | 60 |
| [Vision and motion](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#vision-and-motion) | 68 |
| [Run a first experiment](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#run-a-first-experiment) | 10 |
| [Learn when to activate](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#learn-when-to-activate) | 26 |
| [Linear algebra and storage](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#linear-algebra-and-storage) | 1 |
| [Adapters and merging](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#adapters-and-merging) | 9 |
| [Runtime and grading](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#runtime-and-grading) | 36 |
| [Live model access](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#live-model-access) | 13 |
| [Workspace and examples](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md#workspace-and-examples) | 10 |

## Try it on Windows

Download **NeuronWorkshop-210.2-Surgery-Windows-x64-CPU.zip** and compare its SHA-256 with the published checksums. Extract the entire archive to a short, writable path such as `C:\Workshop`.

1. Run **Verify Workshop.cmd** to check the included files.
2. Open **Open Workshop.cmd**. Keep the terminal open while you use the local browser interface. Keep the session URL private.
3. Choose **Run example** to create a small model locally. No pretrained checkpoint, account or cloud service is required for the example.
4. Use **Live Surgery** to make an edit or **Research lab** to preview a repair. Inspect both the gains and the previously correct cases that changed.
5. Save a separate revision, test it on independent examples, then use **Finalize** to export.

## Run the source

Use Python 3.10 or later in a fresh environment. Run these commands from the directory containing this guide. The source archive contains the same application code as the Windows bundle. It uses your own Python environment.

```sh
python -m pip install -r NeuronWorkshop/requirements.txt
python -B NeuronWorkshop/workshop.py --version
python -B NeuronWorkshop/workshop.py first-run FirstModel
python -B NeuronWorkshop/workshop.py studio
```

NumPy is sufficient for the first-run example. Some formats and experiments also use PyTorch, SciPy, Transformers, ONNX or other optional packages. The [dependency groups](NeuronWorkshop/pyproject.toml) list the individual packages. For a Windows system with the bundled runtime, run `workshop.cmd self-test` to exercise the research lab.

## Explore the tools

- [Live Surgery and checkpoints](NeuronWorkshop/WORKBENCH.md) covers reading a model, planning an edit, testing, exporting and reversing changes.
- [Research lab guide](START-HERE.md) explains feature panels, margin repair, comparison, feedback, grafting and staged revisions.
- [Formats](NeuronWorkshop/FORMATS.md) describes supported model layouts and export limitations.
- [Chain Trace](NeuronWorkshop/wsp_tools/wsp_chaintrace.py) and [Live Surgery](NeuronWorkshop/wsp_tools/wsp_live_surgery.py) expose Python tools for local experiments.
- [Terminal commands](NeuronWorkshop/COMMANDS.md) and [the tool library](NeuronWorkshop/TOOLBOX.html) document the underlying 208 core. Open the HTML library from the extracted folder.

## Before working on your own model

Use a retained copy of your original checkpoint. Keep evaluation features and IDs separate from training data. An improvement on a fixed feature panel can disappear when the entire model runs. Check the exported model on representative independent data and inspect each regression. Only run model files and extensions you trust.

This tools edition includes the 210.2 research lab, its required numerical modules and the Workshop 208 core. Supply your own experiment inputs and checkpoints. Some older reference material describes other editions. Use the commands in this guide for this package.

Third-party components retain their own notices. The Windows package includes runtime licenses and additional notices in `Runtime` and `Notices`. The browser components include [browser notices](NeuronWorkshop/clients/Browser-notices.txt) and [ONNX notices](NeuronWorkshop/clients/Browser-ONNX-notices.txt).
