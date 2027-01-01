# Research tools and advanced execution

Read the [application and research agreement](AGREEMENT.md) before use. Start a fresh local session from the extracted root. The desktop app and primary command-line entry points request acknowledgement. Historical files are source code and may run independently of the app. Run them only after reviewing their inputs, dependencies and side effects.

## Checkpoint collection

    python History/wsp_tools/lab191_franken/freeze.py snapshots/run01 --source models
    python NeuronWorkshop/workshop.py checkpoint pack snapshots/run01 backups/run01.nwcp

Select a local models directory. The collector automatically gathers its files, including matching OCR, language identification, speech, image, TTS and Dory checkpoints. It creates a separate verified snapshot with a sources.json manifest. The source can also be selected with WSP_MODEL_DIR. Without a setting it looks in NeuronWorkshop/models under your home directory. To save temporary space, pack your existing folder directly instead.

For the Audit188 vocabulary loader set WSP_VOCAB_DIR to the folder containing one UTF-8 text file per vocabulary. The historical joint, Qwen and tool-use trainers include programmatic examples. To supply your own examples, set WSP_CURRICULUM to a JSON file as described in [Studies](STUDIES.md).

## Locked Python execution

Review the source and use a disposable account with no private files or credentials. The historical Python evaluators require a local Linux Docker engine with [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/) or [Docker Engine for Linux](https://docs.docker.com/engine/install/). Before starting, obtain the pinned Python 3.13 Alpine image.

For the Frontier evaluation example, use the [current research source ZIP](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/main/Hohasha-Workshop-Research-and-History.zip?download=true) in a new directory. It supplies a standard-library fallback for the example’s number sequence. The original 210.2 archive expects SymPy inside the container for this example. The host needs the research dependencies described in [Studies](STUDIES.md).

    docker pull python@sha256:2dafa4c95926379dcc636436837cce19e084c7c42cf65f141e011529febca06e
    python History/wsp_tools/wsp_frontier_eval.py --verify

The evaluator asks for **UNLOCK** in an interactive terminal. The acknowledgement expires when that Python process exits. If the image, runtime or acknowledgement is missing, generated Python does not run on the host. The [runner](NeuronWorkshop/workshop_core/advanced.py) uses a disposable non-root container with no network or host mounts, a read-only root filesystem, a temporary job directory and resource limits. Tests that require extra libraries or external services may fail. For run options see [Docker run](https://docs.docker.com/reference/cli/docker/container/run/).

This boundary covers the generated Python tests. The model, controller, other tools, optional search integrations and third-party runtimes run separately on the host. They can write files, load code, start jobs or access networks. Inspect those components independently. Running untrusted code always carries risk.

## Optional runtimes

The archived benchmarks are experimental source. Their model IDs, prompts and configurations are provided for reproducibility. Some require separate models, [PyTorch](https://pytorch.org/get-started/locally/), [Transformers](https://huggingface.co/docs/transformers/installation), [SafeTensors](https://huggingface.co/docs/safetensors/installation), GPU drivers, custom Python helpers or a compatible local inference service on port 8089. WSP_AI_ROOT selects your own research folder. Some scripts expect harness/dsh/inkling_launcher.pyw, local_gpu_guard, integration scripts, ledgers or other local artifacts. No private installation or model weights are bundled. Review the imports and model settings before starting a benchmark.

## Earlier launchers

The seven launchers below forward their arguments to the corresponding included command. To run your own original installation set WSP_LEGACY_ROOT to the folder containing the named installation directory. In that case arguments are passed directly to its workshop.py. The original installations are separate and may behave differently.

| Launcher | Included command | Optional installation |
| --- | --- | --- |
| [wsp_anchor](History/wsp_tools/wsp_anchor.py) | [anchor](NeuronWorkshop/COMMANDS.md#anchor) | lab203_anchor |
| [wsp_connections](History/wsp_tools/wsp_connections.py) | [connect](NeuronWorkshop/COMMANDS.md#connect) | lab201_workshop |
| [wsp_feedback](History/wsp_tools/wsp_feedback.py) | [feedback](NeuronWorkshop/COMMANDS.md#feedback) | lab204_feedback |
| [wsp_frontier](History/wsp_tools/wsp_frontier.py) | [relay](NeuronWorkshop/COMMANDS.md#relay) or [weave](NeuronWorkshop/COMMANDS.md#weave) | lab207_frontier |
| [wsp_gate_repair](History/wsp_tools/wsp_gate_repair.py) | [repair](NeuronWorkshop/COMMANDS.md#repair) | lab202_repair |
| [wsp_imagination](History/wsp_tools/wsp_imagination.py) | [imagine](NeuronWorkshop/COMMANDS.md#imagine) | lab206_imagination |
| [wsp_stability](History/wsp_tools/wsp_stability.py) | [stability](NeuronWorkshop/COMMANDS.md#stability) | lab205_stability |
