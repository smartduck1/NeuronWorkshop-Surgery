# Neuron Workshop | Research and historical sources

**Published by Hohasha**

## Getting started

The [research directory](RESEARCH.md) lists 110 scripts. The [historical directory](HISTORY.md) lists 713 files. Both include tests and supporting code. Twelve archive entries share a destination with an identical file. Additional helpers keep the collections usable without the original workspaces.

Download the [combined ZIP](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/main/Hohasha-Workshop-Research-and-History.zip?download=true) and extract it in a new folder. It contains the complete Research folder, the History folder, the Chain Trace source needed for the research tests, this guide, both directories and the offline search page. The source ZIP now includes the application. Read the [agreement](AGREEMENT.md) and [advanced setup guide](ADVANCED.md) before running these scripts.

Open Workshop-Explorer.html to search by name, topic or file path. It can search offline. Following a source link requires internet access.

## Try a research workflow

From the extracted root, create a fresh environment with Python 3.11 or newer. The commands below use Python 3.13. Install a CPU build of PyTorch if you only need the offline tests.

    python -m venv .venv
    # Windows PowerShell
    .venv\Scripts\Activate.ps1
    # Linux or macOS
    # source .venv/bin/activate
    python -m pip install numpy torch scipy safetensors transformers scikit-learn
    python Research/research.py --help
    python Research/research.py test

To try the synthetic streaming tests alone, install NumPy and run the following command from the extracted root.

    python -m unittest discover -s Research/stream -p test_branchflow.py

Some research commands reproduce a particular experiment. Tests that need a saved checkpoint, panel or run report state which input is missing. Commands such as verify, predict and recovery-demo expect the corresponding files under Research. A source-only download cannot reproduce the original numerical results by itself. Data retrieval commands can access external sources. Check each command before using it.

## Explore the historical sources

Run each revision from its own folder. Older scripts can share module names and require different dependencies. Start with these offline CPU examples in separate terminals from the extracted root.

    python -m unittest discover -s History/BranchFlow -p test_lab.py
    python -m unittest discover -s History/Chain -p test_chaintrace.py
    python History/Checkpoints187/wsp_rescue.py --help

Audit188 can also use ONNX, ONNX Runtime, gguf and zstandard. Some Dory revisions require a Transformers build providing DoryForCausalLM, the matching tokenizer, compatible inputs and CUDA. Other experiments require external Strata executables, image and sound libraries, separately obtained model files or version-specific test fixtures. Older launchers may describe the original environment. The directories are historical source snapshots with selected portability edits.

## Inputs and boundaries

- Run only the operation you need, in a fresh working directory. Some scripts write files, start local processes or use hardware such as microphones and cameras. Read their options first.
- Use copies of trusted checkpoints. Keep the original results for comparison. Some archived commands expect their own working tree and can overwrite outputs.
- WSP_AI_ROOT selects a working directory for native tools. WSP192_HOME through WSP200_HOME select individual Dory experiment directories. Older scripts may look under a NeuronWorkshop folder in the current user's home directory. Redirect those paths to disposable folders before running a study.
- To override the synthetic examples in the joint and Qwen LoRA trainers, set WSP_CURRICULUM to a JSON list of objects with a domain string and a spans list. Each span contains a text string and a boolean that selects training tokens. The spectral tool-use trainer accepts a list of prompt and solution pairs. Supply your own inputs.
- For fresh192.py prepare, the first directory contains twenty non-silent mono WAV files, 8-0.wav through 8-9.wav and 9-0.wav through 9-9.wav.
- The source archive contains no checkpoints, original training collections, experiment outputs, compiled runtimes or installed dependencies. Obtain compatible dependencies separately and respect their distribution terms.
