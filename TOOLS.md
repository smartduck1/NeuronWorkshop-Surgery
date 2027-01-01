# Neuron Workshop 210.1 tool directory

**Published by Hohasha**

[110 research scripts](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/RESEARCH.md) · [681 historical files](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md) · [Download both collections](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/main/Hohasha-Workshop-Research-and-History.zip?download=true)

Choose a core category below or use Ctrl+F to find a module. Each link opens the corresponding source file. The library includes public APIs and supporting modules used by the application.

[114 commands](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/COMMANDS.md) · [Download the searchable catalog](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/main/Workshop-Explorer.html?download=true)

Open the downloaded HTML file in your browser to search by task, tool or module. The catalog works offline. Source links open the public repositories.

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


## Live Surgery

| Python module | Purpose |
|---|---|
| [workshop_lab.live.ink_compare](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/live/ink_compare.py) | Freeze enrollment by distinct input, then measure both actual checkpoint endpoints before repair. |
| [workshop_lab.live.ink_native](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/live/ink_native.py) | Construct lower and upper bounds for real-valued axes and binary edit switches. |
| [workshop_lab.live.ink_repair](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/live/ink_repair.py) | Direct, bounded controller edits fitted only to first-choice margins on development data. |
| [workshop_lab.live.ink_selective](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/live/ink_selective.py) | Fit a matrix in the selected controller space, with protection and edit pressures learned from trajectories. |
| [workshop_lab.live.native_q4_base](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/live/native_q4_base.py) | Shared validation helper for recorded native runs. |
| [workshop_lab.live.pinpoint](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/live/pinpoint.py) | Enumerate small switch sets and measure logit contributions on matched prefixes. |
| [workshop_lab.live.q_native](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/live/q_native.py) | Inspect BF16 storage and reproduce rounding in NumPy before testing a change. |
| [workshop_lab.live.q_repair](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/live/q_repair.py) | Fit a protected low-rank correction on supplied activations and reject infeasible directions. |
| [workshop_lab.live.repair](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/live/repair.py) | Functional regression diagnosis. |
| [wsp_tools.backbones](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/backbones.py) | Discover conventional transformer blocks or accept explicit module paths. |
| [wsp_tools.inkling_loop_graft](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/inkling_loop_graft.py) | Study a repeated-core calculator graft with a small reference model. |
| [wsp_tools.wsp_attention_surgeon](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_attention_surgeon.py) | Audit chosen attention projections and train reversible low-rank changes with activation and outcome checks. |
| [wsp_tools.wsp_inkling2_runtime](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_inkling2_runtime.py) | Local runtime interface rebuilt for caller-owned models and arbitrary inference engines. |
| [wsp_tools.wsp_live_surgery](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_live_surgery.py) | Open models, preview weight edits, compare graded answers and finalize checkpoints through LiveChain. |
| [wsp_tools.wsp_qwen4_surgery_lab](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_qwen4_surgery_lab.py) | Run the loop-surgery workflow on explicit projections in a Workshop project. |
| [wsp_tools.wsp_surgery](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_surgery.py) | Measure and apply low-rank edits with recoverable anchor checks. |
| [wsp_tools.wsp_weight_lab](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_weight_lab.py) | Replayable low-rank edits, paired guards and reversible candidate trials. |

## Reversible edits

| Python module | Purpose |
|---|---|
| [workshop_core.archive](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/archive.py) | A reversible, format-agnostic journal for structural edits. |
| [workshop_core.branch](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/branch.py) | Make a minimal copy of a deferred edit history without copying sibling experiments. |
| [workshop_core.chain](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/chain.py) | Inspect one graded branch across every replay, with explicit recurrent loss episodes. |
| [workshop_core.density](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/density.py) | Compare stored weights across layers, components and checkpoints on CPU. |
| [workshop_core.diagnostics](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/diagnostics.py) | Inspect actual stored values, density, rounding and change locations without loading a graph. |
| [workshop_core.edits](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/edits.py) | Shape-checked, framework-independent edit recipes. |
| [workshop_core.fold](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/fold.py) | Apply a recorded static adapter directly to numerical weights, one output tile at a time. |
| [workshop_core.history](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/history.py) | Append-only weight revisions with lossless reversible storage and deferred baking. |
| [workshop_core.manual](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/manual.py) | Read the current command-line interfaces without executing a tool. |
| [workshop_core.partition](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/partition.py) | Keep known fitting and search inputs out of final tests across saved branches. |
| [workshop_core.path_sweep](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/path_sweep.py) | Screen many sparse changes through a shared sequence of dense operators. |
| [workshop_core.pending](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/pending.py) | Validate a proposed change on its rounded storage before committing a revision. |
| [workshop_core.projection](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/projection.py) | Project whole sparse directions through the physical writer before a forward pass. |
| [workshop_core.proof](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/proof.py) | Replay a library example in a temporary verified copy with no user project attached. |
| [workshop_core.streaming](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/streaming.py) | Bounded working sets for direct file storage and compressed patch streams. |
| [workshop_core.transmission](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/transmission.py) | Measure actual products of local linear maps across any named route. |
| [workshop_core.workbench](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/workbench.py) | Use the same library functions with arrays from any Workshop model. |
| [wsp_tools.layer_doctor](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/layer_doctor.py) | Profile quantization sensitivity and choose per-layer precision within a budget. |
| [wsp_tools.tts_xray_opt](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/tts_xray_opt.py) | Measure waveform changes and stage a mixed-precision edit of a local ONNX synthesizer. |
| [wsp_tools.wsp](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp.py) | Merge task vectors, inspect module groups and measure quantization loss. |
| [wsp_tools.wsp_fwsp](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_fwsp.py) | Estimate layer sensitivity, protect measured directions and update a ridge fit recursively. |
| [wsp_tools.wsp_weight_classifier](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_weight_classifier.py) | Categorize weight roles and profile their singular-value distribution. |

## Checkpoint formats

| Python module | Purpose |
|---|---|
| [workshop_core.components](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/components.py) | One history over independently encoded parts of a native model. |
| [workshop_core.exchange](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/exchange.py) | Edit with a trusted program in another language using the binary tensor map. |
| [workshop_core.extra](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/extra.py) | Optional adapters for explicitly trusted PyTorch state dictionaries and Keras/HDF5. |
| [workshop_core.flax_io](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/flax_io.py) | Map Flax MessagePack state dictionaries directly to their stored byte ranges. |
| [workshop_core.formats](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/formats.py) | Portable checkpoint discovery. |
| [workshop_core.gguf_grids](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/gguf_grids.py) | Coordinate-preserving edits for additional low-bit GGUF grids. |
| [workshop_core.gguf_io](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/gguf_io.py) | Bounded GGUF v2/v3 inspection and split-file validation, without mapping whole shards. |
| [workshop_core.kquant](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/kquant.py) | Local GGUF K-block edits, with a conservative old-grid alternative. |
| [workshop_core.lite](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/lite.py) | Read inline, dense TFLite constants and run trusted local LiteRT models on CPU. |
| [workshop_core.model](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/model.py) | Logical tensors, physical byte ranges and verified fresh copies. |
| [workshop_core.native](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/native.py) | Take an arbitrary native model through the tensor tools and back into its own format. |
| [workshop_core.onnx_io](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/onnx_io.py) | Fixed-shape ONNX weight editing, including local external storage. |
| [workshop_core.onnx_proto](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/onnx_proto.py) | Read and rewrite ONNX graph weights with Protobuf when the native ONNX package is absent. |
| [workshop_core.onnx_quant](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/onnx_quant.py) | Decode and edit ONNX constants on their existing integer grids. |
| [workshop_core.openvino_io](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/openvino_io.py) | Direct edits to paired OpenVINO IR XML and BIN files, CPU trials and interventions. |
| [workshop_core.packed](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/packed.py) | Edit quantized SafeTensors without changing shared scales, zero points or layout. |
| [workshop_core.state_index](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/state_index.py) | Read a narrow, declarative subset of state-dict metadata. |
| [workshop_core.strata](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/strata.py) | Strata v1.1 and v1.2 model files, declared tensors and expert directories. |
| [workshop_core.strata_codes](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/strata_codes.py) | Edit Strata's stored coordinates while retaining the original block scales and codebooks. |
| [workshop_core.tfjs](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/tfjs.py) | Edit local TensorFlow.js Layers and GraphModel manifests without converter code. |
| [workshop_core.torch_zip](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/torch_zip.py) | Direct, aligned PyTorch ZIP storage edits and CRC repair. |
| [workshop_core.tree](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/tree.py) | Use arrays from native frameworks without importing their model code. |
| [workshop_core.window](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/window.py) | Read one short span of logical weights without decoding a complete layer. |
| [workshop_lab.core.mixed_quant_export](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/core/mixed_quant_export.py) | Quantize individual contiguous row blocks and select user-defined layer indices. |
| [workshop_lab.core.tts_xray_opt](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/core/tts_xray_opt.py) | Aligned waveform fidelity diagnostics shared with the portable audio editor. |
| [workshop_lab.core.wsp_prompt_tuner](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/core/wsp_prompt_tuner.py) | Estimate token counts or measure them using the supplied tokenizer. |
| [wsp_tools.mixed_quant_export](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/mixed_quant_export.py) | Plan a mixed-precision ONNX export from named weights and optional calibration features. |
| [wsp_tools.weight_xray](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/weight_xray.py) | Trace nonfinite values and compare intermediate output statistics in PyTorch or ONNX. |

## Combined networks

| Python module | Purpose |
|---|---|
| [workshop_core.crossfit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/crossfit.py) | Learn only cross-stream cells in a woven model using separate training and validation data. |
| [workshop_core.graph](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/graph.py) | Compose self-contained ONNX classifiers and preserve unrelated outputs. |
| [workshop_core.weave](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/weave.py) | Turn compatible donor stacks into one network with editable cross-connections. |
| [workshop_lab.joint.compare192](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/joint/compare192.py) | Pair reference and second-listener transcripts. |
| [workshop_lab.joint.listen192](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/joint/listen192.py) | Score a caller-supplied transcript against an independently captured readback in Unicode. |
| [workshop_lab.joint.repair192](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/joint/repair192.py) | Preserve a measured linear response while changing a linked pair of weights. |
| [workshop_lab.joint.scan192](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/joint/scan192.py) | Compare complete time-aligned waveform responses, including missing or added audio. |
| [workshop_lab.senses.cortex196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/senses/cortex196.py) | Exchange internal signals and compose coupled sensory modules at a chosen hidden width. |
| [workshop_lab.senses.ears196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/senses/ears196.py) | A continuous early acoustic route. |
| [workshop_lab.senses.fit_exchange196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/senses/fit_exchange196.py) | Estimate leading directions for linking sensory and hidden activation banks. |
| [workshop_lab.senses.fit_eye196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/senses/fit_eye196.py) | Sample randomized pose parameters on a chosen PyTorch device. |
| [workshop_lab.senses.fit_sound196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/senses/fit_sound196.py) | Construct synthetic damped audio impulses for motion experiments. |
| [workshop_lab.senses.fit_turn196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/senses/fit_turn196.py) | Supervised dynamics using analytical rotations only as the training teacher and evaluation reference. |
| [workshop_lab.senses.intervene196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/senses/intervene196.py) | Project an activation edit away from protected directions and check actual stored arithmetic. |
| [workshop_lab.senses.links196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/senses/links196.py) | Shared computations. |
| [workshop_lab.senses.loop196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/senses/loop196.py) | Recurrent view consistency and internal sound synthesis. |
| [workshop_lab.senses.surface196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/senses/surface196.py) | Render a controlled cube with an implicit material network. |
| [workshop_lab.studio.hear194](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/studio/hear194.py) | Calibrate an audio likelihood readout on labeled rows and measure its confusion matrix. |
| [workshop_lab.studio.music194](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/studio/music194.py) | Sample delayed audio codes and score candidate conditions by teacher-forced likelihood. |
| [workshop_lab.studio.repair194](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/studio/repair194.py) | Keep complementary wins by fitting a constrained correction to the existing final transport matrix. |
| [wsp_tools.wsp_dual_brain_bridge](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_dual_brain_bridge.py) | Learn a low-dimensional correspondence between two sets of activations. |
| [wsp_tools.wsp_frankenstining](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_frankenstining.py) | Model Frankenstining with explicit donor coordinates and separate behavioral confirmation. |

## Teachers and experiments

| Python module | Purpose |
|---|---|
| [workshop_core.campaign](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/campaign.py) | Resumable, outcome-guided search over named groups of physical edits. |
| [workshop_core.credit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/credit.py) | Exact Shapley intervals for sparse binary experiments, including pairwise credit differences. |
| [workshop_core.interventions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/interventions.py) | Explain measured switch experiments on a validation split. |
| [workshop_core.teacher](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/teacher.py) | Outcome-checked teaching data and protected linear corrections. |
| [wsp_tools.wsp_cloud_watchdogs](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_cloud_watchdogs.py) | Portable foreground supervision of grouped weight searches. |
| [wsp_tools.wsp_dpo_bestofn_distill](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_dpo_bestofn_distill.py) | Distill confirmed preferences into a protected categorical projection. |
| [wsp_tools.wsp_joint_v3_train](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_joint_v3_train.py) | Train low-rank factors while protecting a supplied activation basis. |
| [wsp_tools.wsp_lab](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_lab.py) | Fit a protected low-rank edit to activation pairs, then measure stored results. |
| [wsp_tools.wsp_prompt_tuner](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_prompt_tuner.py) | Measure prompt context and create reversible snapshots of explicitly selected text assets. |
| [wsp_tools.wsp_qwen4_lora_train](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_qwen4_lora_train.py) | Apply parallel low-rank residual paths to compatible linear modules. |
| [wsp_tools.wsp_recursive_thought_rewriter](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_recursive_thought_rewriter.py) | Run an interruptible sequence of independently restarted answer revisions. |
| [wsp_tools.wsp_thinking_lessons](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_thinking_lessons.py) | Teach from model answers with multiple isolated restarts and a portable journal. |
| [wsp_tools.wsp_tool_lora_train](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_tool_lora_train.py) | Attach, train and save low-rank projections with a protected activation basis. |
| [wsp_tools.wsp_watchdog](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_watchdog.py) | Detect repetition, numerical instability and excessive residual updates during a trial. |
| [wsp_tools.wsp_whitematter_train](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_whitematter_train.py) | Mix selected key and value states from previous transformer blocks. |

## Activation and donor wiring

| Python module | Purpose |
|---|---|
| [workshop_core.causal](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/causal.py) | Test both directions of a hidden-state change with replay, self-copy and readback controls. |
| [workshop_core.paths](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/paths.py) | Counterfactual paths through a user's computation graph. |
| [workshop_core.resize](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/resize.py) | Physical SafeTensors layout changes with byte-exact rollback in an ArchiveProject. |
| [workshop_core.signals](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/signals.py) | Collect repeated internal responses and route them to the donor matching tools. |
| [workshop_core.transplant](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/transplant.py) | Transfer dense or gated feed-forward channels, including their outgoing connections. |
| [workshop_core.wiring](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/wiring.py) | Test donor connections against fresh paired responses and shuffled controls. |
| [workshop_lab.paths.impact193](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/paths/impact193.py) | Calibrate physical movement estimates for prioritizing expensive replay. |
| [workshop_lab.paths.paint193](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/paths/paint193.py) | Build research image encoders, decoders and residual blocks and convert model outputs to pixels. |
| [workshop_lab.paths.paths193](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/paths/paths193.py) | Test targeted PyTorch weight changes and compare outputs for numerical parity. |
| [workshop_lab.synthesis.abstain](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/synthesis/abstain.py) | Optional conservative classification by independent full-vocabulary agreement and a validation-set margin. |
| [workshop_lab.synthesis.media](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/synthesis/media.py) | Differentiable acoustic features matched to the independent SciPy teacher. |
| [workshop_lab.synthesis.melded](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/synthesis/melded.py) | Route individual MLP positions back through a frozen reference for an ablation. |
| [workshop_lab.synthesis.surgery](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/synthesis/surgery.py) | Map a donor operator into host coordinates and test for collapse. |
| [workshop_lab.synthesis.teacher](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/synthesis/teacher.py) | Independent reference transform for checking differentiable acoustic features. |
| [workshop_lab.synthesis.transfer](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/synthesis/transfer.py) | Evaluate a dense transfer with paired calibration activations and a separate validation split. |

## Finalize and distribute

| Python module | Purpose |
|---|---|
| [workshop_core.carry](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/carry.py) | Move one selected experiment with its weights and history to a clean machine. |
| [workshop_core.consensus](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/consensus.py) | Bind all known test panels to the actual stored candidate across aliases. |
| [workshop_core.delivery](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/delivery.py) | Reversible byte-level deployment to runtimes with no Workshop dependency. |
| [workshop_core.environment](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/environment.py) | Prepare an offline kit for a machine with a compatible standard CPython. |
| [workshop_core.freeze](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/freeze.py) | Bake a live PyTorch network, including newly wired computation, into a standalone ONNX graph. |
| [workshop_core.rescue](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/rescue.py) | Private, byte-exact base recovery from a self-contained native bake. |
| [workshop_core.trial](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/trial.py) | Test a model's real storage, export and exact private recovery on disposable files. |
| [workshop_lab.storage.attribution](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/storage/attribution.py) | Decompose paired changes across a complete checkpoint factorial, including hidden losses and repairs. |
| [workshop_lab.storage.distribution](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/storage/distribution.py) | Read a catalog of model packs, checking portable names, shared file identity and content receipts. |
| [workshop_lab.storage.fingerprint](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/storage/fingerprint.py) | Select a small distinguishing panel of stable grades for known checkpoints. |
| [workshop_lab.storage.gate](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/storage/gate.py) | Freeze baseline evidence and test later checkpoints for missing measurements, concentration and regressions. |
| [workshop_lab.storage.history](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/storage/history.py) | Use the shared multi-parent history for device, vision, text and speech trials. |
| [workshop_lab.storage.plan](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/storage/plan.py) | Select alternate transport objects. |
| [workshop_lab.storage.replay](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/storage/replay.py) | Read verified Workshop evidence through the earlier multi-parent history interfaces. |
| [workshop_lab.storage.reuse](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/storage/reuse.py) | Plan content-based reuse, without uploading files. |
| [workshop_lab.storage.wire](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/storage/wire.py) | Encode and decode weight bytes with reversible shuffling and compression. |

## Repair margins and geometry

| Python module | Purpose |
|---|---|
| [neuronkit.active_rank](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/active_rank.py) | Repair the small set of pairwise competitions that actually bind. |
| [neuronkit.anchor](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/anchor.py) | Restore the response of selected old connections on one activation while anchoring the rest. |
| [neuronkit.angular_guard](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/angular_guard.py) | Fit a small change of cross Gram coordinates while protecting individual events. |
| [neuronkit.bounds](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/bounds.py) | Repair a stored connection against two-sided activation bounds. |
| [neuronkit.class_gate](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/class_gate.py) | Fit a class-specific correction matrix in an activation metric without retaining examples. |
| [neuronkit.cooperate](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/cooperate.py) | Select cooperating connections from single-case and pairwise proposals. |
| [neuronkit.corridor](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/corridor.py) | Find stable edits across layouts, each with disjoint success windows. |
| [neuronkit.cross_gram](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/cross_gram.py) | Learn selective agreement without rotating, deleting or retraining the earlier bank. |
| [neuronkit.dual](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/dual.py) | Small signed dual for linear response intervals. |
| [neuronkit.equalize](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/equalize.py) | Match a SiLU receptor's drive to the measured energy of the native MLP. |
| [neuronkit.feasible](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/feasible.py) | Which individual changes can meet every bound? Which rows disagree? One streaming pass gives the limiting pair of requirements for each incoming weight. |
| [neuronkit.fixed_arc](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/fixed_arc.py) | Local rotations with an exactly fixed collection of other columns. |
| [neuronkit.gate_repair](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/gate_repair.py) | Constrained refitting of a native SiLU input gate. |
| [neuronkit.headroom](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/headroom.py) | Activation bounds for new SiLU(gate) * value channels on an L2 ball. |
| [neuronkit.individual](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/individual.py) | Small-step restoration of one incoming row. |
| [neuronkit.margin](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/margin.py) | Independent incoming paths in an activation metric, with optional pins for nearby decisions. |
| [neuronkit.orbit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/orbit.py) | Move interacting weights together using one shared orthogonal action. |
| [neuronkit.paths](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/paths.py) | Rank a potential writer-to-reader connection on paired activations. |
| [neuronkit.principal_frame](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/principal_frame.py) | Keep one write matrix fixed and separate an overlapping incoming span. |
| [neuronkit.protect](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/protect.py) | Solve many protected edits at once, with explicit diagnostics and no implicit model mutation. |
| [neuronkit.ranking](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/ranking.py) | Fit the margin of a valid class over every invalid rival in one operation. |
| [neuronkit.readout](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/readout.py) | Score many last-projection edits against the entire vocabulary. |
| [neuronkit.refits](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/refits.py) | Deletion, relabeling and regularization paths for frozen linear activation fits. |
| [neuronkit.repair](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/repair.py) | Fit, audit and optionally stage a native gate repair without running model code from a file. |
| [neuronkit.retain](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/retain.py) | Fit one common weight edit to the union of two or more earlier success sets. |
| [neuronkit.rowmix](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/rowmix.py) | Combine independent gate rows under common negative controls. |
| [neuronkit.sparse_rank](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/sparse_rank.py) | Generate both binding comparisons and individual weight coordinates. |
| [neuronkit.steer](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/steer.py) | Redirect an existing signal through a frozen network while protecting its geometry. |
| [neuronkit.subspace](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/subspace.py) | Edit selected downstream coordinates while preserving registered bystanders. |
| [neuronkit.turn_repair](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/turn_repair.py) | Plan a local rotation from many competing first-order requirements. |
| [neuronkit.wire_search](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/wire_search.py) | Choose a replacement for each single weight using feasible activation intervals. |
| [workshop_lab.recovery.coda](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/coda.py) | Name arbitrary groups of edits and materialize a proposed switch vector for a project. |
| [workshop_lab.recovery.counterexample](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/counterexample.py) | Build the smallest practical recheck panel that exposes observed regressions. |
| [workshop_lab.recovery.deck](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/deck.py) | Re-use frozen independent questions for each stage of a recovery study. |
| [workshop_lab.recovery.dose](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/dose.py) | Interpolate selected BF16 coda tensors in float64 and round once to nearest even. |
| [workshop_lab.recovery.equivalence](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/equivalence.py) | A second, constrained semantic grader. |
| [workshop_lab.recovery.eval](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/eval.py) | Read-only, CPU-only paired replay. |
| [workshop_lab.recovery.frontier](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/frontier.py) | Search the local boundary around measured edits and quantify non-additive effects. |
| [workshop_lab.recovery.lineage](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/lineage.py) | Track failures across separate branches of a checkpoint tree without claiming causality. |
| [workshop_lab.recovery.rescue](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/rescue.py) | Sample one- and two-switch changes, including on very wide masks. |
| [workshop_lab.recovery.response](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/response.py) | Find every observed grade transition, including later reversals, across tested blend strengths. |
| [workshop_lab.recovery.review](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/review.py) | Audit uncredited, checkable explanations without editing the frozen test or replacing its scores. |
| [workshop_lab.recovery.scan](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/scan.py) | Compare frozen independent rechecks against earlier measurements. |
| [workshop_lab.recovery.search](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/search.py) | Prioritize unmeasured switches using outcome-specific kernel regression. |
| [workshop_lab.recovery.splice](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/splice.py) | The stored-weight editor accepts named targets and arbitrary layer layouts. |
| [workshop_lab.recovery.verdict](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/verdict.py) | Shared grading functions. |
| [workshop_lab.recovery.witness](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/recovery/witness.py) | Independent verification of tokenizer inputs, decoded outputs, masks and checkpoint bytes. |
| [wsp_tools.tolkio_alphaedit_joiner](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/tolkio_alphaedit_joiner.py) | Protect known output states while repairing a named linear head. |
| [wsp_tools.wsp_readout](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_readout.py) | Identify features in a local encoder or decoder and fit a portable low-rank class head. |

## Find the first change

| Python module | Purpose |
|---|---|
| [neuronkit.amplitude](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/amplitude.py) | Trace continuous gate strength across two schedules for the same items. |
| [neuronkit.atlas](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/atlas.py) | Follow information at multiple depths without fitting a new model per attribute. |
| [neuronkit.boundary_sweep](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/boundary_sweep.py) | Transfer the same hidden prefix in both directions between model versions. |
| [neuronkit.cascade](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/cascade.py) | Trace losses through ordered probes, with optional paired counterfactual replays. |
| [neuronkit.causal](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/causal.py) | Score recorded, paired interventions using exact recipient labels. |
| [neuronkit.causal_layout](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/causal_layout.py) | Separate dependence on a later suffix from numerical row-layout drift. |
| [neuronkit.contrasts](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/contrasts.py) | Find token locations changed by a controlled change in one input factor. |
| [neuronkit.counterpath](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/counterpath.py) | Specificity tests for a recovered state and its downstream readers. |
| [neuronkit.crosscheck](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/crosscheck.py) | Counterfactual control design for matched questions. |
| [neuronkit.crosscut](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/crosscut.py) | Reduce a large activation intervention to coordinates which differ. |
| [neuronkit.feedback](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/feedback.py) | Intervene on a particular visit of a reused, bias-free or biased linear projection. |
| [neuronkit.forks](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/forks.py) | Keep and selectively reinstate one alternative under further learned changes. |
| [neuronkit.hotspots](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/hotspots.py) | Bounded activation recorder. |
| [neuronkit.interchange](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/interchange.py) | Interchange tests on the outgoing contribution of a native linear projection. |
| [neuronkit.isolate](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/isolate.py) | Fit one native row matrix to selected signals, unchanged drives, and a separate quiet region. |
| [neuronkit.journey](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/journey.py) | Post-hoc diagnostics for multi-step latent predictions. |
| [neuronkit.margin_trace](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/margin_trace.py) | Explain margin drift across a family of real forward replays. |
| [neuronkit.meaning](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/meaning.py) | Conservative grading of short direction continuations. |
| [neuronkit.motion_check](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/motion_check.py) | Require a motion hypothesis to explain the observed innovation. |
| [neuronkit.pressure](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/pressure.py) | Count raw channel activity and numerical faults across an entire generation. |
| [neuronkit.relay_audit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/relay_audit.py) | Locate a wrong answer between two readouts and challenge a causal explanation. |
| [neuronkit.relay_demo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/relay_demo.py) | Test a real inference intervention on a tiny fitted CPU network. |
| [neuronkit.relay_swap](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/relay_swap.py) | Isolate an activation's ordinary path from its direct connections. |
| [neuronkit.repeat_outcomes](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/repeat_outcomes.py) | Compare full answers over runs with a stable key for each question. |
| [neuronkit.request_grade](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/request_grade.py) | Grade explicit response contracts independently of the model's activation. |
| [neuronkit.request_pairs](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/request_pairs.py) | Matched requests for a scalar answer and a different explicit task. |
| [neuronkit.response](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/response.py) | Measure how one internal channel affects downstream behavior. |
| [neuronkit.reveal](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/reveal.py) | Paired tests for reinstating a covered picture after a change of plan. |
| [neuronkit.signal_errors](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/signal_errors.py) | Match nuisance changes and true regressions over repeated runs. |
| [neuronkit.switch_grid](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/switch_grid.py) | Check whether a response uses both inputs in a balanced two-by-two test. |
| [neuronkit.token_family](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/token_family.py) | One-token diagnostic for deliberately specified finite label families. |
| [neuronkit.token_shift](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/token_shift.py) | Count hidden losses, gains and wrong-to-wrong swaps in paired token panels. |
| [neuronkit.transcript](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/transcript.py) | Keep whole answers, their first divergence and their first bad token. |
| [workshop_lab.chain.follow](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/chain/follow.py) | When a reserve exposes a loss, open a new branch. |
| [workshop_lab.chain.intervene](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/chain/intervene.py) | Reversible token, residual and weight interventions. |
| [workshop_lab.chain.page_trace](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/chain/page_trace.py) | Test page- and row-level voting on script or class predictions. |
| [workshop_lab.chain.q4_trace](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/chain/q4_trace.py) | Validation helper for legacy matched-token experiments. |
| [workshop_lab.chain.route_repair](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/chain/route_repair.py) | Recover classification and page-vote gains by adjusting a shared final matrix. |
| [workshop_lab.chain.vote_guard](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/chain/vote_guard.py) | Fit one shared readout across caller-supplied page, segment or batch grouping conditions. |
| [wsp_tools.wsp_causebook](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_causebook.py) | Summarize same-prefix intervention evidence. |
| [wsp_tools.wsp_chaintrace](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_chaintrace.py) | Compare matched token runs and follow capability losses along a checkpoint tree. |
| [wsp_tools.wsp_circuit_tracer](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_circuit_tracer.py) | Trace the first distinguishing token and test hidden-state transfers in PyTorch. |
| [wsp_tools.wsp_live_interactions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_live_interactions.py) | Probe co-occurring live edits and undo every trial. |
| [wsp_tools.wsp_signal_tracer](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_signal_tracer.py) | Inspect LoRA subspace alignment and protected projection strength. |
| [wsp_tools.wsp_wire_tracer](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_wire_tracer.py) | Compute reader Grams, cross-layer coupling and space protected by anchor activations. |

## Combine edits

| Python module | Purpose |
|---|---|
| [neuronkit.angular_mix](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/angular_mix.py) | Identify competing writes for which positive scaling cannot protect both. |
| [neuronkit.binding](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/binding.py) | Balanced text continuations testing binding, word order and a perspective reversal. |
| [neuronkit.choice_graph](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/choice_graph.py) | Select interacting changes from an exact local response schedule. |
| [neuronkit.coalition](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/coalition.py) | Attribute a token fork to combinations of edited groups. |
| [neuronkit.collisions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/collisions.py) | Prove exact information loss on supplied activations, then compare new connections. |
| [neuronkit.common_bands](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/common_bands.py) | One threshold per donor direction across independently measured conditions. |
| [neuronkit.conflicts](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/conflicts.py) | Find the small set of previous successes that blocks an edit. |
| [neuronkit.floor_search](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/floor_search.py) | Refuse hard regressions, then lift the weakest score of a joint edit. |
| [neuronkit.gain_surface](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/gain_surface.py) | Search gain policies without scanning every signal at every setting. |
| [neuronkit.merge](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/merge.py) | Combine alternative output edits on calibration data, then attempt one replay. |
| [neuronkit.mix_guide](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/mix_guide.py) | Continuous hints with outward-rounded infeasibility checks on finite grids. |
| [neuronkit.mixtures](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/mixtures.py) | Select interacting weight edits under per-answer retention constraints. |
| [neuronkit.option_scope](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/option_scope.py) | Check which additional channels wake when stored weights are changed. |
| [neuronkit.paired_focus](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/paired_focus.py) | Assess identity at the sites which actually participated in a change. |
| [neuronkit.paired_gain](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/paired_gain.py) | Preserve both sides of a joint MLP and audit the cost of their relative gain. |
| [neuronkit.priority](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/priority.py) | Learn attention keys for an ordered sequence of internal events. |
| [neuronkit.scope_grid](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/scope_grid.py) | Plan shared experiments for edits with known per-trial dependencies. |
| [neuronkit.support_cover](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/support_cover.py) | Fit a small set of additional directions without covering any protected negative. |
| [neuronkit.support_cpu](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/support_cpu.py) | Optional exact CPU search for up to three voters on at most 63 remaining rows. |
| [neuronkit.support_series](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/support_series.py) | Screen many candidate tables with exact bottleneck bounds per study. |
| [wsp_tools.wsp_combinations](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_combinations.py) | Use complete, repeated ablation results to diagnose and order weight changes. |

## Connect across time

| Python module | Purpose |
|---|---|
| [neuronkit.anticipate](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/anticipate.py) | Infer a motion from two hidden observations and forecast the next state. |
| [neuronkit.chronology](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/chronology.py) | Separate a later state from a competing earlier one in a native linear map. |
| [neuronkit.conduit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/conduit.py) | Trial wiring into a gated expansion with a bounded causal state. |
| [neuronkit.continuity](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/continuity.py) | Identity consistency for a proposed latent movement. |
| [neuronkit.continuity_law](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/continuity_law.py) | Check object persistence with a low-rank invariant of the proposed action. |
| [neuronkit.echo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/echo.py) | Learn an additional neural edge from paired internal activations. |
| [neuronkit.history_wire](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/history_wire.py) | A causal neural state shared by multiple decoder depths. |
| [neuronkit.inner_vision](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/inner_vision.py) | Write anticipated sensory states into existing gated neurons. |
| [neuronkit.junction](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/junction.py) | Audit paired visual prediction across fully crossed paths and interventions. |
| [neuronkit.landmarks](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/landmarks.py) | Locate candidate neural events from changes in matched input sequences. |
| [neuronkit.moments](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/moments.py) | Reusable, weighted normal equations for tall activation streams. |
| [neuronkit.prefix](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/prefix.py) | Measure whether an observed prefix depends on the future or on row placement. |
| [neuronkit.prefix_bounds](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/prefix_bounds.py) | Find the exact stream, token and rival restricting a linear output edit. |
| [neuronkit.prefix_pool](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/prefix_pool.py) | Linear-time causal attention diagnostic for a fixed set of queries. |
| [neuronkit.prefixes](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/prefixes.py) | Look for internal predictions before any question reaches the network. |
| [neuronkit.pulse_cache](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/pulse_cache.py) | Follow the decoder's own KV cache for one or more coincidence circuits. |
| [neuronkit.recall](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/recall.py) | Learn how a shared hidden state drives intermittently active neurons. |
| [neuronkit.reentry](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/reentry.py) | Let deeper evidence revise an early sensory write before its readers. |
| [neuronkit.retime](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/retime.py) | Separate a common timing direction from opposing gated interaction rows. |
| [neuronkit.stateflow](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/stateflow.py) | Transport a latent vector while a decoder processes new observations. |
| [neuronkit.sustain](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/sustain.py) | Cached interchanges of internal activations during generation. |
| [neuronkit.thought](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/thought.py) | Paired text-only inference questions and paired-effect intervals. |
| [neuronkit.time_bank](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/time_bank.py) | Causal memory for a pair of observations and an anticipated third view. |
| [neuronkit.time_recall](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/time_recall.py) | Reactivate a temporal view through a shared visual sender inside the decoder. |
| [workshop_lab.flow.fit_clock198](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/flow/fit_clock198.py) | Fit a regularized temporal readout and score event order using labeled examples. |
| [workshop_lab.flow.guard198](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/flow/guard198.py) | Compare matched answers across baseline, edited and repaired checkpoints. |
| [workshop_lab.flow.numbers198](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/flow/numbers198.py) | A recurrent integer circuit with explicit register, speech and digit conversion functions. |
| [workshop_lab.flow.time198](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/flow/time198.py) | Pool continuous hidden states and route an event into a learned chronology. |
| [workshop_lab.flow.voicegate198](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/flow/voicegate198.py) | Collect voice features and segment an incoming stream with a recurrent gate. |
| [wsp_tools.wsp_backward_goal](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_backward_goal.py) | Track proposed operations with a reversible clock and compare them to a terminal condition. |
| [wsp_tools.wsp_metacog](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_metacog.py) | Estimate when to revise a partial response, revisit a step or finish. |
| [wsp_tools.wsp_pulse_clock](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_pulse_clock.py) | Represent elapsed steps using an oscillator basis. |
| [wsp_tools.wsp_time_sense](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_time_sense.py) | Represent wall time and step count on separate internal clocks. |

## Plan individual weight edits

| Python module | Purpose |
|---|---|
| [neuronkit.arc](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/arc.py) | Connect a normalized neuron edit, full vocabulary sweep and durable review. |
| [neuronkit.blend_bound](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/blend_bound.py) | Continuous search between two activation readers under additive shifts. |
| [neuronkit.blend_index](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/blend_index.py) | Compact endpoint scores and search a concave hidden-state gap on a grid. |
| [neuronkit.breakpoints](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/breakpoints.py) | Find a first miss, temporary losses, recoveries and the last sustained miss. |
| [neuronkit.cellscan](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/cellscan.py) | Screen individual connections inside a SiLU-gated MLP by their effect on a linear probe. |
| [neuronkit.chord](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/chord.py) | Act when several neural features agree across a short time window. |
| [neuronkit.curve_cpu](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/curve_cpu.py) | Optional CPU histogram for normalized strength scans with many alternatives. |
| [neuronkit.curves](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/curves.py) | Search a finite activation blend through three normalizations. |
| [neuronkit.grad_scaling](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/grad_scaling.py) | Check a suffix derivative at more than one power-of-two loss scale. |
| [neuronkit.guarded_mix](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/guarded_mix.py) | Jointly place several tested one-weight changes at representable strengths. |
| [neuronkit.joint](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/joint.py) | Score simultaneous sparse changes behind one shared MLP normalization. |
| [neuronkit.joint_factors](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/joint_factors.py) | Partial derivatives for the appended columns of a split linear readout. |
| [neuronkit.marginal_hull](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/marginal_hull.py) | Independent active sets for the environment product solver. |
| [neuronkit.needle](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/needle.py) | Rank exact single-coordinate proposals for a factored local model. |
| [neuronkit.needle_index](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/needle_index.py) | Compiled single-coordinate search for indexed binary16 response factors. |
| [neuronkit.needle_window](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/needle_window.py) | Compile a continuous range of exact single-coordinate searches. |
| [neuronkit.norm_path](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/norm_path.py) | Finite changes in a normalized MLP without replaying its full width. |
| [neuronkit.outer_bound](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/outer_bound.py) | Active-set edits from rank-one response derivatives. |
| [neuronkit.retention_curve](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/retention_curve.py) | Balance new contrast trials against older positive activations. |
| [neuronkit.scan](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/scan.py) | Explicit, bounded, causal state for streaming tensor programs. |
| [neuronkit.strength](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/strength.py) | Select a blend on complete cases, replay it, then check an untouched split. |
| [neuronkit.tailgrad](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/tailgrad.py) | Collect a local derivative after a physical intervention point. |
| [neuronkit.tangent](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/tangent.py) | Fit a small joint change to directional score gradients. |
| [workshop_lab.frontier.atlas](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/atlas.py) | Compute two-dimensional greedy-path regions for changes confined to the output head. |
| [workshop_lab.frontier.behavior](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/behavior.py) | Compare complete responses, accepted alternatives and task-specific response codes. |
| [workshop_lab.frontier.capture](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/capture.py) | Identify corresponding named encoding matrices on the training and validation splits. |
| [workshop_lab.frontier.codebook](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/codebook.py) | Validate a routing codebook, reassign symbols and extract masked encoder summaries. |
| [workshop_lab.frontier.constraints](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/constraints.py) | Fit static and input-dependent edits to selected rows from compact logit constraints. |
| [workshop_lab.frontier.delta](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/delta.py) | Compute reversible XOR bytes for equal-size blocks. |
| [workshop_lab.frontier.dispatch](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/dispatch.py) | Explicit task contracts for mixed CPU batches. |
| [workshop_lab.frontier.fullprobe](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/fullprobe.py) | Compare reference and candidate answers across matched task IDs. |
| [workshop_lab.frontier.pack](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/pack.py) | Compile the phase edit into a four-bit or eight-bit storage artifact. |
| [workshop_lab.frontier.phase](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/phase.py) | Compile decoder phase and encoder language contrasts separately by ridge regression. |
| [workshop_lab.frontier.play](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/play.py) | Apply per-example readout changes to a batch of hidden activations and logits. |
| [workshop_lab.frontier.precision2](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/precision2.py) | Repair projections onto an orthonormal basis on the actual storage grid. |
| [workshop_lab.frontier.readout](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/readout.py) | Compile a small, explicit classification head on frozen local encoder activations. |
| [workshop_lab.frontier.route_demo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/route_demo.py) | Test direct class-row changes on caller-supplied logits. |
| [workshop_lab.frontier.scale](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/scale.py) | Fit output directions from a sample matrix and continuous targets. |
| [workshop_lab.frontier.scope](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/scope.py) | Probe whether an edit respects a requested class code versus the class name. |
| [workshop_lab.frontier.score](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/score.py) | Paired answer scoring for a local JSONL evaluation, with no model judge. |
| [workshop_lab.frontier.voice](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/voice.py) | Quantize, fit and evaluate voice readouts and compare routing policies. |
| [workshop_lab.frontier.voice_rank](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/frontier/voice_rank.py) | Factor caller-supplied two-layer speech or classifier weights in a calibrated activation basis. |

## Arithmetic and requests

| Python module | Purpose |
|---|---|
| [neuronkit.arithmetic](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/arithmetic.py) | Prospective integer questions with pair separation and alternate wording. |
| [neuronkit.cross_arithmetic](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/cross_arithmetic.py) | Counterfactual arithmetic probes for internal transfers. |
| [neuronkit.ending](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/ending.py) | Study and repair a model's learned decision to finish an answer. |
| [neuronkit.expression](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/expression.py) | A bounded causal neural binding experiment. |
| [neuronkit.extended_arithmetic](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/extended_arithmetic.py) | Longer signed arithmetic. |
| [neuronkit.fuse](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/fuse.py) | Search joint edits in a small span and protect individual observations. |
| [neuronkit.intent_cases](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/intent_cases.py) | Matched controls for a transplanted, bounded arithmetic computation. |
| [neuronkit.intent_grid](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/intent_grid.py) | Perturb the requested operation and the surrounding words independently. |
| [neuronkit.numbers](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/numbers.py) | Grade completed integer responses without consulting the reference length. |
| [neuronkit.radix](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/radix.py) | Bounded base-B arithmetic compiled into a frozen network. |
| [neuronkit.request_audit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/request_audit.py) | Paired audit of numeric and nonnumeric requests. |
| [neuronkit.step_replay](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/step_replay.py) | Checked conditional suffix replay inside a decoder step. |
| [neuronkit.vocabulary](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/vocabulary.py) | Search a normalized hidden edit against a complete linear vocabulary. |
| [wsp_tools.wsp_automata](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_automata.py) | Represent small bracket, bitwise, graph and calendar computations using fixed neural operations. |
| [wsp_tools.wsp_bayes](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_bayes.py) | Combine conditional evidence in a compact causal model. |
| [wsp_tools.wsp_calc](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_calc.py) | Construct an arithmetic circuit and inject its results into a compatible hidden state. |
| [wsp_tools.wsp_coding](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_coding.py) | Compile bounded operations on sequences, code structure and registers. |
| [wsp_tools.wsp_compiler](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_compiler.py) | Compile a graph of scalar expressions into a recurrent circuit. |
| [wsp_tools.wsp_linalg](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_linalg.py) | Solve small systems and evaluate statistical computations within bounded circuits. |
| [wsp_tools.wsp_logic](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_logic.py) | Compare candidate assignments and evaluate Boolean constraints. |
| [wsp_tools.wsp_math_engine](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_math_engine.py) | Compile and evaluate a bounded numeric expression or sample a function at multiple points. |
| [wsp_tools.wsp_micro_sim](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_micro_sim.py) | Simulate a small set of physical state variables in a recurrent tensor calculation. |
| [wsp_tools.wsp_numtheory](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_numtheory.py) | Implement integer and polynomial operations through bounded numerical circuits. |

## Grow and connect a model

| Python module | Purpose |
|---|---|
| [neuronkit.attention](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/attention.py) | Local attention counterfactuals and value readers. |
| [neuronkit.channel_design](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/channel_design.py) | Choose a low-interference subspace for routing a group of neural signals. |
| [neuronkit.channel_report](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/channel_report.py) | Audit physical MLP rows separately from actual activation. |
| [neuronkit.checkpoint_density](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/checkpoint_density.py) | Read stored channel density and compare two safetensors checkpoints on CPU. |
| [neuronkit.coexist](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/coexist.py) | Append inside an existing tiled MLP and retain all earlier channels. |
| [neuronkit.crosswire](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/crosswire.py) | Compile intersecting sources into native grouped attention channels. |
| [neuronkit.directions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/directions.py) | Fit shared changes to outgoing columns from local answer gradients. |
| [neuronkit.dynamics](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/dynamics.py) | Learn transformations in a sensor's coordinates and compile them into SiLU weights. |
| [neuronkit.energy_guard](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/energy_guard.py) | Protect a neural link against rotations outside its measured subspace. |
| [neuronkit.gated](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/gated.py) | Separate a blocked gate from the upstream value it scales. |
| [neuronkit.geometry](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/geometry.py) | Investigate rounding changes caused by the leading shape of a projection. |
| [neuronkit.gqa](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/gqa.py) | Direct, reversible widening of a grouped-query attention block. |
| [neuronkit.gradual](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/gradual.py) | Progressive connection trials with per-case protection, recursive isolation and replay. |
| [neuronkit.implant](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/implant.py) | Fit new neurons through existing outgoing weights and two residual norms. |
| [neuronkit.imprint](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/imprint.py) | Transfer activity patterns into existing residual directions. |
| [neuronkit.insulation](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/insulation.py) | Fit a bounded, bias-free input gate in an existing hidden space. |
| [neuronkit.merged_cut](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/merged_cut.py) | Bounded suffix rehearsal at a coexist.Merge site. |
| [neuronkit.reach](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/reach.py) | How much class margin can a linear readout possibly express? For a chosen class k, a feasible hidden vector gives a lower bound on the best margin over a Euclidean ball. |
| [neuronkit.receiver](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/receiver.py) | Matched counterfactual receivers with varying intervention strengths. |
| [neuronkit.receptive](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/receptive.py) | Does a candidate path provide any way to reach the requested words? Use repeated restricted optimizations with a small set of rival tokens. |
| [neuronkit.recurrent_gain](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/recurrent_gain.py) | Let a measured signal protect older paths through recurrent visits. |
| [neuronkit.relay](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/relay.py) | Local inverse for transferring learned signals through a normalized residual. |
| [neuronkit.routes](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/routes.py) | Find the same causal route across repeats before changing a weight. |
| [neuronkit.splitting](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/splitting.py) | Alternating direction solver for coupled weight bounds. |
| [neuronkit.synapse](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/synapse.py) | Direct multiplicative connections from earlier neurons to later gate rows. |
| [neuronkit.tiles](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/tiles.py) | Precision control for physically widened, unit-normalized gated MLPs. |
| [neuronkit.transmit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/transmit.py) | Small, differentiable transmission models for a bank of MLP columns. |
| [neuronkit.value_path](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/value_path.py) | Add a value contribution to an existing experimental attention bank. |
| [neuronkit.width](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/width.py) | Temporarily append real gated MLP channels with exact object rollback. |
| [workshop_lab.graft.fit200](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/graft/fit200.py) | Measure response strength on a chosen development sample before grafting projections. |
| [workshop_lab.graft.probe200](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/graft/probe200.py) | Measure modality survival, layer separation and loss of left-right binding without test data. |
| [workshop_lab.graft.splice200](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/graft/splice200.py) | Identify MLP tensors, rank proposed links and score effects on a selected split. |
| [workshop_lab.graft.trial200](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/graft/trial200.py) | Grade paired or grouped trials, including counterfactual controls from a shared input. |

## Save, replay and roll back

| Python module | Purpose |
|---|---|
| [neuronkit.audit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/audit.py) | Audit staged wiring records and locate the first recorded loss of any individual case. |
| [neuronkit.batch_replay](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/batch_replay.py) | Verify a frozen suffix against native runs, keeping complete batch boundaries. |
| [neuronkit.branches](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/branches.py) | Predict *where* a final projection edit first changes greedy generation. |
| [neuronkit.campaign](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/campaign.py) | Resumable, content-addressed trials. |
| [neuronkit.cell_codec](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/cell_codec.py) | Compact encoding of exact coordinate before/after bytes. |
| [neuronkit.curve_store](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/curve_store.py) | Save a calibrated activation line without the original wide hidden states. |
| [neuronkit.example_order](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/example_order.py) | Use the actual batch boundaries from stored activations for every replay. |
| [neuronkit.gradient_archive](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/gradient_archive.py) | Attach factored response evidence and replayable proposals to a Ledger. |
| [neuronkit.graft](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/graft.py) | Trial edits of plain linear layers. |
| [neuronkit.graph_watch](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/graph_watch.py) | Check that a temporary surgery restored forward paths and hook order. |
| [neuronkit.group_keys](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/group_keys.py) | Change attention to entire spans at once, without replaying their keys. |
| [neuronkit.history_index](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/history_index.py) | Read-only, branch-specific index of individual weight histories. |
| [neuronkit.ledger](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/ledger.py) | Sparse, reversible parameter checkpoints backed by local content-addressed objects. |
| [neuronkit.object_store](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/object_store.py) | Local, content-addressed objects and one crash-safe branch pointer. |
| [neuronkit.reopen](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/reopen.py) | Discover and add missing directions using the worst current violations. |
| [neuronkit.replay](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/replay.py) | Locate newly discovered regressions along a previously saved path. |
| [neuronkit.rollout_store](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/rollout_store.py) | Keep raw greedy paths locally and reuse them across editing sessions. |
| [neuronkit.run_window](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/run_window.py) | Finish synchronous checkpointed work at a safe stage boundary. |
| [neuronkit.stability](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/stability.py) | Count exact retentions after matching identities across runs. |
| [neuronkit.storage_audit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/storage_audit.py) | Separate a transfer error from the rounding specified by a storage path. |
| [neuronkit.transfer_chain](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/transfer_chain.py) | Test selective use of representations across several depths. |
| [neuronkit.visits](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/visits.py) | Trace one token prefix through a full model, across batches and recurrent visits. |

## Evaluate and stress test

| Python module | Purpose |
|---|---|
| [neuronkit.bands](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/bands.py) | Constrain many receiver rows together in an activation metric. |
| [neuronkit.catalog](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/catalog.py) | Find an operation, its public arguments, local test file and linked tools. |
| [neuronkit.contestants](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/contestants.py) | A full vocabulary scan to discover neglected rivals of proposed writes. |
| [neuronkit.continuation](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/continuation.py) | Grade predictions against recorded next tokens without crossing segment boundaries. |
| [neuronkit.effects](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/effects.py) | Paired changes with cluster-aware uncertainty and explanations of repeats. |
| [neuronkit.envelope](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/envelope.py) | Fit gate margins over repeated recordings of the same cases. |
| [neuronkit.fold](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/fold.py) | Fold a low-dimensional shared state into plain native SwiGLU matrices on an isolated copy. |
| [neuronkit.frontier](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/frontier.py) | Find safe strengths by intersecting score inequalities, never a blind grid. |
| [neuronkit.full_rivals](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/full_rivals.py) | Vocabulary-wide comparisons of competing hypothetical output paths. |
| [neuronkit.holdout](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/holdout.py) | Withhold entire operations, including their repetitions across nouns and templates. |
| [neuronkit.integrals](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/integrals.py) | Compile approximate conserved quantities of finite-order weight maps. |
| [neuronkit.navigation](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/navigation.py) | Third spatial transfer study. |
| [neuronkit.orthants](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/orthants.py) | Compile two monotone signals into a small union of cooperating neurons. |
| [neuronkit.pair_trials](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/pair_trials.py) | Counterfactual tests of two-source selection with paired requests. |
| [neuronkit.recall_panel](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/recall_panel.py) | Pairs of instructions which only diverge after the first imagined change. |
| [neuronkit.rotation](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/rotation.py) | Balanced rigid rotations. |
| [neuronkit.screen](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/screen.py) | Paired evidence with explicit regressions. |
| [neuronkit.shutter_control](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/shutter_control.py) | Question-independent falsification panels for a physical action circuit. |
| [neuronkit.shutters](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/shutters.py) | Counterbalanced vision tests with two independent objects and one erasure. |
| [neuronkit.spatial_cases](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/spatial_cases.py) | Balanced, auditable movement challenges, with nouns and sentence frames split by role. |
| [neuronkit.stress_bank](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/stress_bank.py) | Try every permitted receptor at each hidden state, then train the worst violations. |
| [neuronkit.time_curriculum](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/time_curriculum.py) | Matched families of additions, corrections and non-requests about time. |
| [neuronkit.time_decisions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/time_decisions.py) | Contrasts between discarded references and genuine changes of mind. |
| [neuronkit.time_grid](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/time_grid.py) | A counterbalanced temporal test where three successive places can differ. |
| [neuronkit.time_language](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/time_language.py) | Contrastive requests about past, present and forecast pictures. |
| [neuronkit.trials](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/trials.py) | Share one verified parent run across alternative sparse live surgeries. |
| [neuronkit.turnbench](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/turnbench.py) | Second prospective language transfer challenge for spatial circuits. |
| [neuronkit.waypoints](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/waypoints.py) | Run matrix recurrence only when a state can change. |
| [neuronkit.window_cpu](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/window_cpu.py) | Optional fused CPU loop for repeated frontier calculations. |
| [workshop_lab.cross.history](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/cross/history.py) | Normalize matched cross-engine answers and open the shared multi-parent history. |
| [workshop_lab.cross.repeat](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/cross/repeat.py) | Grade paired free generations, isolate unstable cases, and trace a two-factor WSP experiment. |
| [workshop_lab.cross.safepool](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/cross/safepool.py) | Deduplicate SafeTensors using exact header and tensor byte ranges. |
| [workshop_lab.evidence.bounds](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/bounds.py) | Bound fractional credit and minimal flips without enumerating completions. |
| [workshop_lab.evidence.calibrate](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/calibrate.py) | Challenge the decision rule with sham edits, known positives, reversals and clustered duplicates. |
| [workshop_lab.evidence.clock](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/clock.py) | Compare repeated trial grades across named timing settings and independent control replays. |
| [workshop_lab.evidence.cube](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/cube.py) | Explain a complete switch experiment with paired baseline and joint controls. |
| [workshop_lab.evidence.deck](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/deck.py) | Register short-answer cases and collect paired trials without exposing answer keys to a runtime. |
| [workshop_lab.evidence.equivalence](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/equivalence.py) | A second, constrained semantic grader. |
| [workshop_lab.evidence.geometry](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/geometry.py) | Measure effective LoRA changes without expanding a dense layer. |
| [workshop_lab.evidence.health](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/health.py) | Flag unusually slow prompt processing on matched requests, independently of answer correctness. |
| [workshop_lab.evidence.identify](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/identify.py) | Diagnose known checkpoint behavior from graded answers using a minimum-depth decision tree. |
| [workshop_lab.evidence.lineage](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/lineage.py) | Link measured binary configurations to their one-switch predecessors. |
| [workshop_lab.evidence.portability](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/portability.py) | Check which predictions and edit effects survive a change of native build and hardware. |
| [workshop_lab.evidence.repair](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/repair.py) | Find minimal rollbacks and shortest guard-preserving paths inside a measured checkpoint cube. |
| [workshop_lab.evidence.sentinels](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/sentinels.py) | Minimize an early-warning panel while preserving every observed direction along every edit edge. |
| [workshop_lab.evidence.triplets](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/triplets.py) | Probe a model with a question, an equivalent rewrite and a minimal change that requires a new answer. |
| [workshop_lab.evidence.verdict](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/evidence/verdict.py) | Replay order-locked native trials. |
| [workshop_lab.sweep.conditions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/sweep/conditions.py) | Prepare reproducible clean, band-limited packet dropout and echo variants of mono 16 kHz audio. |
| [workshop_lab.sweep.lenses](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/sweep/lenses.py) | Learn complementary acoustic classifiers from fit-only statistics. |
| [workshop_lab.sweep.pages](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/sweep/pages.py) | Exact LID1 ⇄ LID2 compiler. |
| [workshop_lab.sweep.paired](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/sweep/paired.py) | Paired correctness and exact sign tests by source clip. |
| [workshop_lab.sweep.sweep_inputs](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/sweep/sweep_inputs.py) | Apply a deterministic bandpass and resampling test to a mono waveform. |
| [wsp_tools.code_checks](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/code_checks.py) | A bounded interpreter for short, pure Python functions. |
| [wsp_tools.code_witness](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/code_witness.py) | Reproduce a failure on smaller valid inputs without editing or re-scoring the original panel. |
| [wsp_tools.wsp_behavior](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_behavior.py) | Compare complete free-running outputs separately from teacher-forced head measurements. |
| [wsp_tools.wsp_bench](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_bench.py) | Generate portable math, code, planning and memory panels with explicit reference answers. |
| [wsp_tools.wsp_bench_hard](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_bench_hard.py) | Build a collection of challenging prompts and closed-output checks. |
| [wsp_tools.wsp_count_plan_bench](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_count_plan_bench.py) | Generate reproducible exact counting, batch transformations and multi-stage planning checks. |
| [wsp_tools.wsp_frontier_eval](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_frontier_eval.py) | Parse result spans and grade closed-answer tasks locally. |
| [wsp_tools.wsp_stress_bench_v2](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_stress_bench_v2.py) | Generate hard evaluation panels without a fixed model, service or GPU. |

## Vision and motion

| Python module | Purpose |
|---|---|
| [neuronkit.bilateral](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/bilateral.py) | Two-sided neural transitions with no square operator on a flattened scene. |
| [neuronkit.contraction](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/contraction.py) | Learn dissipative actions and compose them with reversible motion. |
| [neuronkit.contrast_metric](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/contrast_metric.py) | Protect selected score differences, allowing irrelevant movement. |
| [neuronkit.coupled](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/coupled.py) | Joint bounds on paths through a weight matrix, without flattening products. |
| [neuronkit.crossed](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/crossed.py) | Separate a transferred signal from its context with a balanced crossed experiment. |
| [neuronkit.crossroads](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/crossroads.py) | Counterbalanced movies and exact single-observation prediction ceilings. |
| [neuronkit.flux](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/flux.py) | Write normalized activation targets without bypassing shared L2 competition. |
| [neuronkit.forecast](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/forecast.py) | Fit a hidden visual forecast from paired view and transition demonstrations. |
| [neuronkit.future_wire](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/future_wire.py) | Give a host visual recurrence a one-step prediction before any text. |
| [neuronkit.gallery](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/gallery.py) | An offline audit of predicted pictures and the answers they support. |
| [neuronkit.grounding](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/grounding.py) | Measure whether a text prediction retrieves actual stimuli in a fixed sensory geometry. |
| [neuronkit.imagination](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/imagination.py) | CPU teaching example. |
| [neuronkit.impulse_pair](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/impulse_pair.py) | Test a proposed displacement against the *change* in a pair of latents. |
| [neuronkit.motion_book](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/motion_book.py) | Offline paired motion inspector for recorded interventions. |
| [neuronkit.optic](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/optic.py) | A compact camera made from an existing patch projection. |
| [neuronkit.photorelay](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/photorelay.py) | Learn a neural response to the distribution of contrast in a latent frame. |
| [neuronkit.pursuit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/pursuit.py) | Paired temporal interventions for a visual prediction experiment. |
| [neuronkit.surround](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/surround.py) | Suppress smooth backgrounds before reading out localized evidence. |
| [neuronkit.transport_bound](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/transport_bound.py) | Limit extra travel along a learned direction using held-out trajectories. |
| [neuronkit.travel](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/travel.py) | Localize loss of a stored reader along a measured hidden-state change. |
| [workshop_lab.mind.inner195](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/mind/inner195.py) | A recurrent, differentiable placement path. |
| [workshop_lab.mind.measure195](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/mind/measure195.py) | Normalize classification responses and calculate margins for the internal vision experiments. |
| [workshop_lab.mind.thought195](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/mind/thought195.py) | Process hidden states and visual evidence together in a configurable-width PyTorch module. |
| [workshop_lab.prism.bridge199](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/prism/bridge199.py) | Build a linear bridge between specified feature spaces. |
| [workshop_lab.prism.field199](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/prism/field199.py) | A learned coordinate decoder for an entire frame. |
| [workshop_lab.prism.optic199](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/prism/optic199.py) | Latent-space spatial binding. |
| [workshop_lab.vision.binary](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/binary.py) | Stream model storage metrics and decode E4M3 floating point bytes. |
| [workshop_lab.vision.changeatlas](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/changeatlas.py) | Compare layer sweeps by loss crossings and select nondominated changes. |
| [workshop_lab.vision.channel](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/channel.py) | Paired channel interventions for an ONNX classifier with a linear head. |
| [workshop_lab.vision.channelpath](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/channelpath.py) | Fit per-output channel fractions between compatible Conv2d checkpoints. |
| [workshop_lab.vision.counteraudit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/counteraudit.py) | Audit additions and losses at the same location, with one-to-one assignment. |
| [workshop_lab.vision.density](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/density.py) | Measure stored weight density and energy concentration, including Constant and packed tensors. |
| [workshop_lab.vision.edittrace](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/edittrace.py) | Find the first checkpoint, persistent onset and recovery for each case. |
| [workshop_lab.vision.evidence](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/evidence.py) | Compare evidence from two checkpoints without equating output drift with damage. |
| [workshop_lab.vision.fieldmap](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/fieldmap.py) | Score recognized words against locations, with one-to-one matching. |
| [workshop_lab.vision.gapcodec](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/gapcodec.py) | A Korean gap tagger's complete vocabulary. |
| [workshop_lab.vision.gapfit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/gapfit.py) | Train a tiny insertion-only tagger with independently replayable epochs. |
| [workshop_lab.vision.gapfront](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/gapfront.py) | Interpolate named weight groups safely and evaluate a temporary model in place. |
| [workshop_lab.vision.guardedit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/guardedit.py) | Fit and audit a bounded, directly edited FP32 ONNX classifier. |
| [workshop_lab.vision.history](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/history.py) | Append-only, content-addressed checkpoint history and per-case regression tracing. |
| [workshop_lab.vision.inferenceguard](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/inferenceguard.py) | Fail closed on hidden inference state and batch-dependent prediction. |
| [workshop_lab.vision.interactions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/interactions.py) | Exact effects of simultaneous edits on the same examples. |
| [workshop_lab.vision.marginmap](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/marginmap.py) | Explain a frozen direct classifier edit without training or saving any model. |
| [workshop_lab.vision.margintrail](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/margintrail.py) | Track continuous regressions across immutable model checkpoints. |
| [workshop_lab.vision.paperfit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/paperfit.py) | Mobile text, contour and substrate estimator with immutable epoch witnesses. |
| [workshop_lab.vision.readercheck](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/readercheck.py) | Measure app routing consequences on frozen script predictions, including abstentions. |
| [workshop_lab.vision.readout](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/readout.py) | Run an image-to-image ONNX model in overlapping tiles and compare reflected predictions. |
| [workshop_lab.vision.recompose](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/recompose.py) | Recompose measured vision changes in subsets and identify regressions against earlier predictions. |
| [workshop_lab.vision.reconcile](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/reconcile.py) | Retain the original recognized lines and use a second view to recover uncovered text only. |
| [workshop_lab.vision.scorefold](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/scorefold.py) | Calibrate FP32 classifier probabilities by folding a positive scale into the head. |
| [workshop_lab.vision.store](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/store.py) | Share byte-identical payloads across model snapshots and verify a fresh compact copy. |
| [workshop_lab.vision.text](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/text.py) | Build a byte-weighted, sparse multilingual page classifier. |
| [workshop_lab.vision.tillgrade](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/tillgrade.py) | Separate reading order, recognition, protected fields and visible translations. |
| [workshop_lab.vision.vision_inputs](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/vision/vision_inputs.py) | Shared, CPU-only local experiment dependencies. |
| [workshop_lab.world.echo197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/echo197.py) | A second, temporal-only pathway. |
| [workshop_lab.world.fall197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/fall197.py) | Visual-only prediction of future movement and impact spectra using the shared language weights. |
| [workshop_lab.world.future197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/future197.py) | Combine event context and prior observations in a recurrent future-prediction module. |
| [workshop_lab.world.games197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/games197.py) | Reversible puzzle mechanics. |
| [workshop_lab.world.layout](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/layout.py) | One explicit contract for shared visual, temporal and audio prediction layers. |
| [workshop_lab.world.least197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/least197.py) | Keep required response directions and remove unconstrained components of an update. |
| [workshop_lab.world.live197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/live197.py) | Predict future visual activity and place a label before seeing the future. |
| [workshop_lab.world.plan197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/plan197.py) | Learn a cost-to-go from near-goal states. |
| [workshop_lab.world.recurrent](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/recurrent.py) | An experimental shared-weight audiovisual network for training and causal probes. |
| [workshop_lab.world.rescue197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/rescue197.py) | Project a proposed edit to preserve selected old and new activation responses. |
| [workshop_lab.world.revise197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/revise197.py) | Learn a local update from prior observations and two imagined futures. |
| [workshop_lab.world.transfer197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/world/transfer197.py) | Learn which patches can transport appearance to a future site. |
| [wsp_tools.wsp_spatial3d](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_spatial3d.py) | Compose rotations and inspect a sequence of relative spatial transformations. |
| [wsp_tools.wsp_vision_transplant](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_vision_transplant.py) | Inspect a vision tower and test the impact of a mapped visual projection. |

## Run a first experiment

| Python module | Purpose |
|---|---|
| [neuronkit.circuit_demo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/circuit_demo.py) | A CPU experiment linking a neural arithmetic circuit to a trained digit counter. |
| [neuronkit.conflict_demo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/conflict_demo.py) | Explain failed combinations using measured pass flags and named scopes. |
| [neuronkit.connect_demo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/connect_demo.py) | Compare direct inhibition and a learned cross-depth link on CPU. |
| [neuronkit.demo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/demo.py) | Pure Python reconstruction of a local gate score from released projected values. |
| [neuronkit.experiment](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/experiment.py) | Two trained tiny classifiers, a real paired neuron edit, observed outcomes and exact rollback. |
| [neuronkit.feedback_demo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/feedback_demo.py) | Build and train a tiny recurrent network, then interrupt only selected writes. |
| [neuronkit.gradual_demo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/gradual_demo.py) | A transparent CPU example. |
| [neuronkit.implant_demo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/implant_demo.py) | Repeat a physical hidden-neuron experiment on a small CPU model. |
| [neuronkit.lesson](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/lesson.py) | One complete, repeatable experiment for a real or generated linear readout. |
| [neuronkit.weave](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/weave.py) | Jointly choose real readout columns on CPU. |

## Learn when to activate

| Python module | Purpose |
|---|---|
| [neuronkit.coincidence](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/coincidence.py) | Coordinate attention and later gated neurons by evidence, with no readout. |
| [neuronkit.committee](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/committee.py) | Learn small banks of protective directions for a heterogeneous capability. |
| [neuronkit.conjunction](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/conjunction.py) | A separation test for several cooperating, monotone neural gates. |
| [neuronkit.contact_union](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/contact_union.py) | Add a second firing region without another state-to-phase projection. |
| [neuronkit.cue_confidence](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/cue_confidence.py) | Condition a temporal contact on two pieces of hidden evidence. |
| [neuronkit.deference](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/deference.py) | Teach an existing route when to defer to the original response. |
| [neuronkit.environments](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/environments.py) | Separate two families under a product of measured nuisance changes. |
| [neuronkit.event_index](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/event_index.py) | Reuse the exact event rectangles when trial costs or protected sets change. |
| [neuronkit.event_repair](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/event_repair.py) | Repair timing and phase selection in one existing projection. |
| [neuronkit.inhibit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/inhibit.py) | Silence accidental firing without discarding useful neurons. |
| [neuronkit.invariance](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/invariance.py) | Find neural contrasts which survive changes inside paired families. |
| [neuronkit.paired_veto](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/paired_veto.py) | Give each counterexample family a chance to inhibit a learned route. |
| [neuronkit.phase_fit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/phase_fit.py) | Separate event detection from content using existing Workshop solvers. |
| [neuronkit.phase_intervals](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/phase_intervals.py) | Whole-trial thresholds for a neural event reader, without a dense grid. |
| [neuronkit.phase_surface](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/phase_surface.py) | Fit an event reader over whole trials using two ordered thresholds. |
| [neuronkit.polarity](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/polarity.py) | Separate a hidden activity from its strongest counterexamples. |
| [neuronkit.polarity_cpu](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/polarity_cpu.py) | Optional compiled pair updates for reusable CPU direction searches. |
| [neuronkit.prototypes](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/prototypes.py) | Compile a group of neural detectors and measure every supplied quiet row. |
| [neuronkit.refine](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/refine.py) | Ragged calibration of a measured channel, preserving the real unedited point. |
| [neuronkit.regions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/regions.py) | Intervals for alternative correct answers along an affine edit path. |
| [neuronkit.selective](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/selective.py) | Learn when a neural transplant should contribute, using matched controls. |
| [neuronkit.self_guard](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/self_guard.py) | Selective repair of an active neural subspace. |
| [neuronkit.synctime](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/synctime.py) | Condition a neural gate on local timing, latent energy and native evidence. |
| [neuronkit.threshold](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/threshold.py) | Use the partner row of a gated unit as a local reference, without adding a bias or route. |
| [wsp_tools.wsp_code_drag](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_code_drag.py) | Index a selected source folder and find call, import and symbol relationships locally. |
| [wsp_tools.wsp_route_demo](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_route_demo.py) | Fit, preview and journal named class-row changes with no prescribed model or label IDs. |

## Linear algebra and storage

| Python module | Purpose |
|---|---|
| [neuronkit.systems](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/neuronkit/systems.py) | Regularized least squares in the smaller of observation and feature space. |

## Adapters and merging

| Python module | Purpose |
|---|---|
| [workshop_core.absorb](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/absorb.py) | Read a static PEFT checkpoint as auditable Workshop operations. |
| [workshop_core.adapters](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/adapters.py) | Import ordinary PEFT or Workshop low-rank adapters without an inference runtime. |
| [workshop_core.merge](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/merge.py) | Merge named task directions across formats, preserving a frozen host and optional protected responses. |
| [workshop_core.spectrum](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/spectrum.py) | Design shape-aware gate ramps and singular-band updates to dense or factorized weights. |
| [wsp_tools.pack_strata_implants](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/pack_strata_implants.py) | Join user-supplied low-rank paths and construct bounded arithmetic and syntax circuits. |
| [wsp_tools.wsp_factors](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_factors.py) | Shared factor algebra. |
| [wsp_tools.wsp_spectral](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_spectral.py) | Measure effective rank and compress matrix differences into low-rank factors. |
| [wsp_tools.wsp_surgery_doctor](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_surgery_doctor.py) | Read-only structural, drift and stored-precision checks for local WSP adapters. |
| [wsp_tools.wsp_surgery_toolkit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_surgery_toolkit.py) | Diagnose overlapping adapter subspaces and compare matched answer panels. |

## Runtime and grading

| Python module | Purpose |
|---|---|
| [workshop_core.arithmetic](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/arithmetic.py) | Compile bounded arithmetic into neural stack instructions and audit observed results. |
| [workshop_core.criteria](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/criteria.py) | Score speech, OCR, images, acoustic features and other structured outputs. |
| [workshop_core.evaluation](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/evaluation.py) | Repeated, outcome-aware comparisons of materialized checkpoints. |
| [workshop_core.media](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/media.py) | Bind pinned image, waveform and array inputs to portable numeric runners. |
| [workshop_core.parity](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/parity.py) | Compare evidence on an identical task across engines, devices or repeated runs. |
| [workshop_core.rubric](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/rubric.py) | Audit the sensitivity of saved grades to additional accepted wording. |
| [workshop_core.runners](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/runners.py) | Runtime adapters. |
| [workshop_core.text_model](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/text_model.py) | Local causal and encoder-decoder probes. |
| [workshop_core.wasm_onnx](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/wasm_onnx.py) | ONNX Runtime Web adapter for the self-contained browser edition. |
| [workshop_lab.acoustic.consensus](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/acoustic/consensus.py) | Screen expert votes on training data. |
| [workshop_lab.device.front](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/device/front.py) | Search for structurally equivalent, smaller speech frontends. |
| [workshop_lab.device.history](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/device/history.py) | Compare local and device observations with a common stored model and answer rule. |
| [workshop_lab.device.impact](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/device/impact.py) | Attribute wins and regressions by source recording and checkpoint across one or more branches. |
| [workshop_lab.device.lossless](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/device/lossless.py) | Compact inline ONNX constants using measured symmetry, repetition or sparsity. |
| [workshop_lab.device.rescue](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/device/rescue.py) | Compare alternate checkpoints. |
| [workshop_lab.speech.branch](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/branch.py) | Search, merge, calibrate and serialize real 1.8.5 ONNX checkpoint branches. |
| [workshop_lab.speech.cases](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/cases.py) | Reopen a named NPZ feature split after checking its SHA-256 digest against integrity.json. |
| [workshop_lab.speech.confirm](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/confirm.py) | Replay every checkpoint with the CPU ONNX runtime on paired locked test recordings. |
| [workshop_lab.speech.design](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/design.py) | Capture speech activations and fit a weighted linear map on example matrices. |
| [workshop_lab.speech.diagnose](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/diagnose.py) | Model contracts, edge tests, grouped uncertainty and regression diagnostics. |
| [workshop_lab.speech.difficulty](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/difficulty.py) | Partition source waveforms and generate controlled variants for robust speech evaluation. |
| [workshop_lab.speech.gain](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/gain.py) | Compute when fixed-feature weight edits improve, preserve or lose labeled answers. |
| [workshop_lab.speech.guard](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/guard.py) | Restrict class changes to an explicit group in a pair of ONNX classifiers. |
| [workshop_lab.speech.history](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/history.py) | Store complete speech checkpoint snapshots and word-error measurements. |
| [workshop_lab.speech.interactions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/interactions.py) | Separate merge gains from losses, using both parent replays on the same answers. |
| [workshop_lab.speech.protect](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/protect.py) | Route a classifier back to baseline probabilities for specified baseline winners. |
| [workshop_lab.speech.reserve](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/reserve.py) | Estimate a word error interval with a paired source-level bootstrap. |
| [workshop_lab.speech.stabilize](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/stabilize.py) | Calibrate the compact checkpoint on screening data and handle invalid frame lengths. |
| [workshop_lab.speech.tdt](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_lab/speech/tdt.py) | Score a supplied token and duration transducer with explicit decoder, joiner and token table bindings. |
| [wsp_tools.live_results](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/live_results.py) | Offline result verification. |
| [wsp_tools.live_rubric](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/live_rubric.py) | Frozen whole-answer rules from lab187_repair and lab189_chain, isolated for offline replay. |
| [wsp_tools.tolkio_pulse_audit](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/tolkio_pulse_audit.py) | Audit recognition scores across sources, conditions and repeated inference passes. |
| [wsp_tools.wsp_native_ab](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_native_ab.py) | Paired independent model evaluation. |
| [wsp_tools.wsp_panels](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_panels.py) | Immutable correctness panels for screening many model variants. |
| [wsp_tools.wsp_precision](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_precision.py) | Quantify projection leakage and refine stored factors under rounding. |
| [wsp_tools.wsp_score](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_score.py) | Review independent JSON Lines of matched outputs or compare two live model artifacts. |

## Live model access

| Python module | Purpose |
|---|---|
| [workshop_core.bridge](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/bridge.py) | Export live patches and version trees to a persistent project without moving HEAD. |
| [workshop_core.port](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/port.py) | Thread-safe local live inputs, portable telemetry, bounded recall and explicit numerical actions. |
| [workshop_core.prefix](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/prefix.py) | Speculative prefill with checked token boundaries and paired timing evidence. |
| [workshop_core.probe](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/probe.py) | Preview one or more unlabelled inputs. |
| [workshop_core.resident](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/resident.py) | Lazy, branch-aware weight views for callers who supply their own forward function. |
| [wsp_tools.wsp_computer_use_loop](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_computer_use_loop.py) | Simulate a command policy on symbolic state. |
| [wsp_tools.wsp_continuous_runtime](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_continuous_runtime.py) | Queue token arrivals and test interruption in a running cognitive loop. |
| [wsp_tools.wsp_fastweights](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_fastweights.py) | Carry short-term key-value associations across repeated hidden-state updates. |
| [wsp_tools.wsp_live_port](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_live_port.py) | Schedule ordered stages and encode streaming status, note and movement state. |
| [wsp_tools.wsp_motherboard](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_motherboard.py) | Combine reusable experimental circuits into a shared state for controlled tests. |
| [wsp_tools.wsp_rolling_scratchpad](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_rolling_scratchpad.py) | Maintain a finite set of notes in recurrent key and value tensors. |
| [wsp_tools.wsp_router](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_router.py) | Route typed requests across a library of experimental circuits. |
| [wsp_tools.wsp_schedules](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/wsp_tools/wsp_schedules.py) | Track correctness across repeated batch layouts. |

## Workspace and examples

| Python module | Purpose |
|---|---|
| [workshop_core.browser](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/browser.py) | A single-session virtual workspace for the offline WebAssembly application. |
| [workshop_core.cli](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/cli.py) | Portable model commands shared by the source launcher and the installed CLI. |
| [workshop_core.common](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/common.py) | Shared integrity, numeric validation and local I/O for the portable workbench. |
| [workshop_core.lesson](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/lesson.py) | Independent end-to-end CPU exercise with disjoint training, repair and evaluation draws. |
| [workshop_core.pocket](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/pocket.py) | Move sparse weight histories between Pocket Workshop and the desktop. |
| [workshop_core.progress](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/progress.py) | Observe long, bounded disk passes and verify multiple hashes without extra reads. |
| [workshop_core.readiness](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/readiness.py) | Check local runtimes and the installed Workshop in an isolated child process. |
| [workshop_core.server](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/server.py) | Single-user Workshop console. |
| [workshop_core.studio](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/studio.py) | Local Workshop projects. |
| [workshop_core.workspace](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/NeuronWorkshop/workshop_core/workspace.py) | Verified, private Studio workspace transfers for a browser or desktop. |
