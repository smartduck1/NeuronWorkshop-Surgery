# Neuron Workshop 210.1

**Published by Hohasha** · Live Surgery and model repair

Inspect a model, change a weight, and see exactly which answers improve or regress. Work on a separate revision, keep earlier checkpoints, and export a copy after replaying your tests.

[Windows x64 · CPU](https://github.com/smartduck1/NeuronWorkshop-Surgery/releases/download/v210.1/NeuronWorkshop-210.1-Surgery-Windows-x64-CPU.zip)  ·  [Source ZIP](https://github.com/smartduck1/NeuronWorkshop-Surgery/releases/download/v210.1/NeuronWorkshop-210.1-Surgery-Source.zip)  ·  [SHA-256 checksums](https://github.com/smartduck1/NeuronWorkshop-Surgery/releases/download/v210.1/SHA256SUMS.txt)  ·  [Hugging Face mirror](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery)

![Research lab preview showing one gain, no losses and one retained decision in a two-case demonstration](Research-lab.png)

## Try it on Windows

Download **NeuronWorkshop-210.1-Surgery-Windows-x64-CPU.zip** and compare its SHA-256 with the published checksums. Extract the entire archive to a short, writable path such as `C:\Workshop`.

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

This tools edition includes the 210.1 research lab, its required numerical modules and the Workshop 208 core. The historical research archive, private checkpoints, training inputs and user workspaces are excluded. Some older reference material describes other editions. Use the commands in this guide for this package.

Third-party components retain their own notices. The Windows package includes runtime licenses and additional notices in `Runtime` and `Notices`. The browser components include [browser notices](NeuronWorkshop/clients/Browser-notices.txt) and [ONNX notices](NeuronWorkshop/clients/Browser-ONNX-notices.txt).
