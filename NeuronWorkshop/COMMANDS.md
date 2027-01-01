# Terminal reference for Neuron Workshop 208

These 118 command forms come directly from this edition’s argument parser. Open **Tool library → Commands** to fill in arguments and copy a command for your shell. Use a new output path for each result.

Run source examples from the folder that contains `workshop.py`. On Windows a portable copy accepts `.\workshop.cmd`. On Linux use `./workshop.sh` from the extracted bundle. With the installed wheel use `neuron-workshop`. Append `--help` to any operation for current details.

The notation `[ ]` marks optional arguments. Choose one alternative separated by `|`. An ellipsis after `--process` means the remainder of the command names an executable and its arguments. Use only trusted executables, plans and models. A local runner has your file permissions.

[Start here](README.md) · [Portable edition](PORTABLE.md) · [Formats](FORMATS.md) · [Research](STUDY-208.md)

## Start and check

[`workspace save`](#workspace-save) · [`workspace pack`](#workspace-pack) · [`workspace check`](#workspace-check) · [`workspace open`](#workspace-open) · [`kit prepare`](#kit-prepare) · [`kit check`](#kit-check) · [`kit install`](#kit-install) · [`studio`](#studio) · [`try-tool`](#try-tool) · [`doctor`](#doctor) · [`first-run`](#first-run) · [`check-model`](#check-model) · [`inspect`](#inspect) · [`window`](#window) · [`tools`](#tools) · [`test`](#test) · [`unpack`](#unpack) · [`verify`](#verify)

### workspace save

Write a verified private workspace ZIP.

```text
python workshop.py workspace save [-h] [--max-bytes MAX_BYTES]
                                         workspace archive
```

| Argument | Value | Notes |
|---|---|---|
| `workspace` | path |  |
| `archive` | path | private Workshop workspace ZIP |
| `--max-bytes` | integer | optional cap on total unpacked bytes |

### workspace pack

Copy a CLI branch and selected reports into a new private workspace ZIP.

```text
python workshop.py workspace pack [-h] [--name NAME]
                                         [--reports REPORTS]
                                         [--scratch SCRATCH] [--trusted]
                                         [--max-bytes MAX_BYTES]
                                         model history revision archive
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path |  |
| `history` | path | checkpoint history directory |
| `revision` | text | full branch ID |
| `--name` | text | new Studio project name · Default `Imported branch` |
| `--reports` | path | JSON mapping names to a local file and runtime settings |
| `--scratch` | path | temporary folder outside the model and history |
| `--trusted` | flag | permit trusted model containers |
| `archive` | path | private Workshop workspace ZIP |
| `--max-bytes` | integer | optional cap on total unpacked bytes |

### workspace check

Verify a private ZIP without extracting.

```text
python workshop.py workspace check [-h] [--sha256 SHA256]
                                          [--max-bytes MAX_BYTES]
                                          archive
```

| Argument | Value | Notes |
|---|---|---|
| `archive` | path | private Workshop workspace ZIP |
| `--sha256` | text | expected archive SHA-256 from a trusted source |
| `--max-bytes` | integer | optional cap on total unpacked bytes |

### workspace open

Restore to a fresh folder.

```text
python workshop.py workspace open [-h] [--sha256 SHA256]
                                         [--max-bytes MAX_BYTES]
                                         archive workspace
```

| Argument | Value | Notes |
|---|---|---|
| `archive` | path | private Workshop workspace ZIP |
| `workspace` | path | new workspace folder |
| `--sha256` | text | expected archive SHA-256 from a trusted source |
| `--max-bytes` | integer | optional cap on total unpacked bytes |

### kit prepare

Stage an offline kit for the same OS, CPU and Python version.

Choose a matching OS, CPU and CPython version. Only prepare --download requests package downloads.

```text
python workshop.py kit prepare [-h] [--profile PROFILE]
                                      (--wheels WHEELS | --download)
                                      output
```

| Argument | Value | Notes |
|---|---|---|
| `output` | path | path for a new result |
| `--profile` | repeatable | one optional pyproject extra. Repeat as needed |
| `--wheels` | path | a dedicated folder containing exactly one wheel per package |
| `--download` | flag | allow pip to fetch packages now from PyPI |

### kit check

Verify all source and package files in a kit.

Choose a matching OS, CPU and CPython version. Only prepare --download requests package downloads.

```text
python workshop.py kit check [-h] [--any-host] folder
```

| Argument | Value | Notes |
|---|---|---|
| `folder` | path | working directory |
| `--any-host` | flag | allow checking a kit built for another host |

### kit install

Create a local environment using only the kit and standard Python.

Choose a matching OS, CPU and CPython version. Only prepare --download requests package downloads.

```text
python workshop.py kit install [-h] folder output
```

| Argument | Value | Notes |
|---|---|---|
| `folder` | path | working directory |
| `output` | path | path for a new result |

### studio

Open the local Workshop dashboard in your browser.

```text
python workshop.py studio [-h] [--inputs INPUTS] [--port PORT]
                                 [--no-open] [--trusted] [--engine ENGINE]
                                 [--timeout TIMEOUT] [--process ...]
                                 [folder]
```

| Argument | Value | Notes |
|---|---|---|
| `folder` | path | working directory |
| `--inputs` | path | optional separate folder of model inputs |
| `--port` | integer | loopback port, default selects a free one · Default `0` |
| `--no-open` | flag | print a private local link without launching a browser |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `--engine` | text | session name for an explicitly trusted local inference program |
| `--timeout` | number | seconds per external process call · Default `300` |
| `--process` | argument list | trusted engine command for --engine, always last |

### try-tool

Replay a supplied library example in a temporary verified copy.

This runs a supplied example in a temporary copy. See the module page for custom inputs.

```text
python workshop.py try-tool [-h] [--show] [--timeout TIMEOUT] module
```

| Argument | Value | Notes |
|---|---|---|
| `module` | text | module name or alias from the Tool library |
| `--show` | flag | show the test source and exact target without running it |
| `--timeout` | integer | maximum replay seconds · Default `600` |

### doctor

Inventory runtimes and optionally test actual imports in a child process.

```text
python workshop.py doctor [-h]
                                 [--probe {numpy,scipy,safetensors,torch,onnx,openvino,onnxruntime,gguf,zstandard,h5py,keras,numba,msgpack,onnxscript,transformers,peft,Pillow,tflite,ai-edge-litert,ml-dtypes,jax,flax,soundfile,opencv-python-headless,scikit-learn,rapidfuzz,tokenizers,psutil}]
                                 [--audit] [--timeout TIMEOUT]
```

| Argument | Value | Notes |
|---|---|---|
| `--probe` | repeatable | load a runtime, repeat to combine · numpy, scipy, safetensors, torch, onnx, openvino, onnxruntime, gguf, zstandard, h5py, keras, numba, msgpack, onnxscript, transformers, peft, Pillow, tflite, ai-edge-litert, ml-dtypes, jax, flax, soundfile, opencv-python-headless, scikit-learn, rapidfuzz, tokenizers, psutil |
| `--audit` | flag | import all trusted Workshop modules and installed backends |
| `--timeout` | number | seconds for the entire child process · Default `300` |

### first-run

Train, trial, reject a bad edit, bake and undo on CPU.

```text
python workshop.py first-run [-h] output
```

| Argument | Value | Notes |
|---|---|---|
| `output` | path | new experiment directory |

### check-model

Plan or execute a disposable edit, native export and recovery check.

Without --run this only plans a test. Full checks use temporary copies and never authorize a release.

```text
python workshop.py check-model [-h] [--trusted] [--tensor TENSOR]
                                      [--run] [--scratch SCRATCH]
                                      [--member-mib MEMBER_MIB]
                                      [--inputs INPUTS] [--out OUT]
                                      [--runner RUNNER | --process ...]
                                      [--timeout TIMEOUT]
                                      model
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `--tensor` | repeatable | specific tensor, repeat for more. Default samples each storage family |
| `--run` | flag | enable writing to a temporary folder for the full check |
| `--scratch` | path | existing working directory outside the model |
| `--member-mib` | integer | read budget for one sampled virtual member · Default `256` |
| `--inputs` | path | optional ungraded runtime input JSON, use with --runner or --process |
| `--out` | path | new output path |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### inspect

List exact weight names, shapes, storage types and restrictions.

```text
python workshop.py inspect [-h] [--trusted] [--match MATCH] [--hash]
                                  [--out OUT]
                                  model
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `--match` | text | substring of a tensor name · Default `` |
| `--hash` | flag | also read and identify the full model |
| `--out` | path | new output path |

### window

Read a small interval from a tensor or compare two saved revisions.

```text
python workshop.py window [-h] [--trusted] [--index INDEX]
                                 [--count COUNT] [--history HISTORY]
                                 [--revision REVISION] [--against AGAINST]
                                 [--read-mib READ_MIB]
                                 model tensor
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `tensor` | text | exact tensor name from inspect |
| `--index` | text | zero-based flat index or coordinate list in JSON · Default `0` |
| `--count` | integer | Default `32` |
| `--history` | path | checkpoint history directory |
| `--revision` | text | checkpoint ID or base · Default `base` |
| `--against` | text | reference checkpoint · Default `base` |
| `--read-mib` | integer | upper bound for a container member read in MiB · Default `64` |

### tools

Search by purpose, API or Live Surgery method without importing PyTorch.

```text
python workshop.py tools [-h] [--top TOP] [--details] [--json]
                                [terms ...]
```

| Argument | Value | Notes |
|---|---|---|
| `terms` | list | keywords or API names |
| `--top` | integer | number of results to display · Default `12` |
| `--details` | flag | show usage information |
| `--json` | flag | write a machine-readable answer to standard output |

### test

Run all tests including CPU tensor tests.

```text
python workshop.py test [-h]
```

### unpack

Copy the verified source, tests and clients to a new folder.

```text
python workshop.py unpack [-h] folder
```

| Argument | Value | Notes |
|---|---|---|
| `folder` | path | working directory |

### verify

Check packaged files against SHA256SUMS.

```text
python workshop.py verify [-h] [--strict]
```

| Argument | Value | Notes |
|---|---|---|
| `--strict` | flag | also reject extra files in a clean extraction |

## Weight history

[`init`](#init) · [`reserve`](#reserve) · [`stage-batch`](#stage-batch) · [`stage`](#stage) · [`from-pocket`](#from-pocket) · [`to-pocket`](#to-pocket) · [`branch`](#branch) · [`history`](#history) · [`layer-map`](#layer-map) · [`survey`](#survey) · [`diff`](#diff)

### init

Pin a model and its sidecars in a new history.

Keep the base and history in separate locations. A history is bound to the source hashes.

```text
python workshop.py init [-h] [--trusted] model history
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |

### reserve

Fingerprint training or validation inputs for an edit.

```text
python workshop.py reserve [-h] panel output
```

| Argument | Value | Notes |
|---|---|---|
| `panel` | path | cases and evaluation policy |
| `output` | path | path for a new result |

### stage-batch

Stage a JSON list of independent recipes against one parent.

Each recipe starts at the same parent. Use separate stage calls for successive edits.

```text
python workshop.py stage-batch [-h] [--trusted] [--parent PARENT]
                                      model history plans
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `plans` | path | JSON list of edit recipes |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |

### stage

Record an edit recipe, leaving the base unchanged.

Keep the new revision ID. The base is unchanged until and after export.

```text
python workshop.py stage [-h] [--trusted] [--parent PARENT]
                                model history recipe
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `recipe` | path | JSON recipe with an edits array |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |

### from-pocket

Replay a Pocket notebook against the original file into a new history.

```text
python workshop.py from-pocket [-h] model notebook history
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | original SafeTensors, NPY or binary map file |
| `notebook` | path | saved Pocket Workshop notebook |
| `history` | path | new history directory |

### to-pocket

Export sparse checkpoints for the offline single-file browser editor.

```text
python workshop.py to-pocket [-h] [--trusted] [--also ALSO]
                                    model history revision output
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `output` | path | new .pocket.json file |
| `--also` | repeatable | additional branch tip, repeat as needed |

### branch

Copy the selected revision and its ancestry without the base or sibling trials.

```text
python workshop.py branch [-h] history revision output
```

| Argument | Value | Notes |
|---|---|---|
| `history` | path | checkpoint history directory |
| `revision` | text | checkpoint ID or base |
| `output` | path | path for a new result |

### history

List the edit tree and optionally check compressed payloads.

```text
python workshop.py history [-h] [--deep] history
```

| Argument | Value | Notes |
|---|---|---|
| `history` | path | checkpoint history directory |
| `--deep` | flag | also verify stored edit payloads |

### layer-map

Compare exact stored activity, concentration and row changes by layer.

Weight density measures stored coefficients. Use labeled tests to measure model behavior.

```text
python workshop.py layer-map [-h] [--trusted] [--against AGAINST]
                                    [--also ALSO] [--match MATCH]
                                    [--groups GROUPS] [--out OUT]
                                    model history revision
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `--against` | text | original weights or a sibling checkpoint · Default `base` |
| `--also` | repeatable | additional revision to compare with the same reference |
| `--match` | text | literal substring in tensor names · Default `` |
| `--groups` | path | JSON mapping exact tensor names to layer labels |
| `--out` | path | new output path |

### survey

Measure stored weight density, active rows, changed coordinates and new zeros.

```text
python workshop.py survey [-h] [--trusted] [--against AGAINST]
                                 [--match MATCH] [--top TOP] [--out OUT]
                                 model history revision
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `--against` | text | another checkpoint or base |
| `--match` | text | substring of weight names · Default `` |
| `--top` | integer | number of results to display · Default `8` |
| `--out` | path | new output path |

### diff

Compare any two revisions, including siblings.

```text
python workshop.py diff [-h] [--trusted] model history before after
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `before` | text | earlier checkpoint |
| `after` | text | later checkpoint |

## Models and formats

[`link-strata`](#link-strata) · [`mirror`](#mirror) · [`capture`](#capture) · [`compact-onnx`](#compact-onnx) · [`pack-onnx`](#pack-onnx) · [`grow`](#grow) · [`combine`](#combine) · [`crossfit`](#crossfit) · [`influence`](#influence) · [`crosslink`](#crosslink)

### link-strata

Copy a drafter and its matched vector codebook into a new folder.

```text
python workshop.py link-strata [-h] drafter base output
```

| Argument | Value | Notes |
|---|---|---|
| `drafter` | path |  |
| `base` | path | matched base .strata with the vector table |
| `output` | path | path for a new result |

### mirror

Read an external model into an editable project or rebuild a native checkpoint.

A codec is a trusted local executable. Pass each program argument as a separate item.

```text
python workshop.py mirror [-h] --name NAME [--revision REVISION]
                                 [--scratch SCRATCH] [--timeout TIMEOUT]
                                 --codec ...
                                 model folder
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | native file or dedicated model folder |
| `folder` | path | two linked histories, array and native |
| `--name` | text | name and version of the external format contract |
| `--revision` | text | rebuild a native candidate from this tensor revision |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--timeout` | number | Default `300` |
| `--codec` | argument list | trusted reader/writer command, always last |

### capture

Record structural edits from another runtime or training tool.

An external program writes the new candidate separately. The structural history records file-level changes.

```text
python workshop.py capture [-h] [--trusted] [--parent PARENT]
                                  [--label LABEL] [--reserve RESERVE]
                                  model history candidate
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `candidate` | path | edited file or a dedicated model directory |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--label` | text | human-readable checkpoint name · Default `structural edit` |
| `--reserve` | path | input fingerprints from the reserve command |

### compact-onnx

Compare compact graph candidates with exact constant reconstruction.

```text
python workshop.py compact-onnx [-h] [--trusted] [--out OUT]
                                       [--parent PARENT] [--scratch SCRATCH]
                                       model history plan
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `plan` | path | plan JSON for this tool |
| `--out` | path | new output path |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--scratch` | path | existing temporary working area with enough free space for the model |

### pack-onnx

Plan and stage a mixed precision graph inside a structural archive.

```text
python workshop.py pack-onnx [-h] [--trusted] [--out OUT]
                                    [--parent PARENT] [--scratch SCRATCH]
                                    model history plan
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `plan` | path | selected constants and storage bounds |
| `--out` | path | new report file including every evaluated choice |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--scratch` | path | existing temporary working area with enough free space for the model |

### grow

Append donor channels and update a SafeTensors architecture in a structural archive.

```text
python workshop.py grow [-h] [--trusted] [--parent PARENT]
                               [--scratch SCRATCH]
                               model history donor plan
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `donor` | path |  |
| `plan` | path | plan JSON for this tool |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--scratch` | path | space for temporarily rebuilt model weights |

### combine

Build a single native stack with several original weight blocks at each depth.

```text
python workshop.py combine [-h] [--trusted] plan output
```

| Argument | Value | Notes |
|---|---|---|
| `plan` | path | JSON with streams and layers |
| `output` | path | path for a new result |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |

### crossfit

Train only cross-stream entries on separate fitting and validation sets.

```text
python workshop.py crossfit [-h] [--trusted] [--settings SETTINGS]
                                   model history revision layout training
                                   validation output
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `layout` | path |  |
| `training` | path | training examples |
| `validation` | path | validation examples for candidate selection |
| `output` | path | path for a new result |
| `--settings` | path | JSON keyword settings for fit() |

### influence

Measure pairwise responses after changing one input stream at a time.

```text
python workshop.py influence [-h] [--trusted] [--against AGAINST]
                                    [--shift SHIFT] [--epsilon EPSILON]
                                    model history revision layout examples
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `layout` | path |  |
| `examples` | path | NPZ with input.NAME arrays |
| `--against` | text | reference checkpoint · Default `base` |
| `--shift` | repeatable |  |
| `--epsilon` | number | Default `1e-06` |

### crosslink

Stage cross-block weights or prepare a group search for a woven model.

```text
python workshop.py crosslink [-h] [--trusted] [--parent PARENT]
                                    [--groups GROUPS]
                                    model history layout links
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `layout` | path |  |
| `links` | path |  |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--groups` | path | only write a Campaign plan to a new file |

## Find and repair

[`review-plan`](#review-plan) · [`run-plan`](#run-plan) · [`signals`](#signals) · [`pair-signals`](#pair-signals) · [`spectrum`](#spectrum) · [`wire`](#wire) · [`graft`](#graft) · [`lora`](#lora) · [`forecast`](#forecast) · [`screen-path`](#screen-path) · [`transmission`](#transmission) · [`review-answers`](#review-answers) · [`harvest`](#harvest) · [`bias`](#bias) · [`merge-models`](#merge-models) · [`preference`](#preference) · [`fit`](#fit) · [`repair-votes`](#repair-votes) · [`repair-head`](#repair-head) · [`fit-head`](#fit-head)

### review-plan

Inspect a tool graph and requested inputs without executing it.

Static review lists tools and dependencies. It cannot certify arbitrary program behavior.

```text
python workshop.py review-plan [-h] plan
```

| Argument | Value | Notes |
|---|---|---|
| `plan` | path | plan JSON for this tool |

### run-plan

Run a trusted local library plan and prepare a model-bound recipe.

Review the plan and trust all selected routines before enabling execution with your permissions.

```text
python workshop.py run-plan [-h] [--trusted] [--assets ASSETS]
                                   [--variables VARIABLES] --allow-tools
                                   [--stage]
                                   model history revision plan output
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `plan` | path | plan JSON for this tool |
| `output` | path | path for a new result |
| `--assets` | path | base for relative files, defaults to plan folder |
| `--variables` | path | JSON overrides for declared parameter defaults |
| `--allow-tools` | flag | execute trusted plan code with your permissions |
| `--stage` | flag | also create a reversible revision from the numeric results |

### signals

Capture stable layer observations on independent fit and check events.

```text
python workshop.py signals [-h] [--trusted] [--scratch SCRATCH]
                                  (--runner RUNNER | --process ...)
                                  [--timeout TIMEOUT]
                                  model history revision plan output
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `plan` | path | JSON with cases, layers and optional repeat settings |
| `output` | path | new recording directory |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### pair-signals

Align recorded signals by event and generate a wiring plan.

```text
python workshop.py pair-signals [-h] [--different-inputs]
                                       host donor plan output
```

| Argument | Value | Notes |
|---|---|---|
| `host` | path |  |
| `donor` | path |  |
| `plan` | path | named paired layer and weight roles |
| `output` | path | path for a new result |
| `--different-inputs` | flag | allow different representations of a matched event |

### spectrum

Prepare or stage singular bands on named weights and gate offsets.

```text
python workshop.py spectrum [-h] [--trusted] [--parent PARENT]
                                   [--prepare PREPARE]
                                   [--max-elements MAX_ELEMENTS]
                                   model history settings
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `settings` | path | gate and band definitions in JSON |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--prepare` | path | write recipe and switch plan without staging |
| `--max-elements` | integer | Default `33554432` |

### wire

Find channel matches on separate paired activations and create a group plan.

```text
python workshop.py wire [-h] [--trusted] [--parent PARENT]
                               model history donor plan output
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `donor` | path |  |
| `plan` | path | plan JSON for this tool |
| `output` | path | new directory for wiring and group JSON |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |

### graft

Stage connected donor channels with named weights, cross-width maps and guards.

```text
python workshop.py graft [-h] [--trusted] [--parent PARENT] [--out OUT]
                                model history donor plan
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `donor` | path |  |
| `plan` | path | plan JSON for this tool |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--out` | path | optional new JSON report filename |

### lora

Preview or stage static PEFT adapters and Workshop factors.

```text
python workshop.py lora [-h] [--trusted] [--map MAP] [--parent PARENT]
                               [--strength STRENGTH] [--preview]
                               [--expect EXPECT] [--scale SCALE]
                               model history adapter
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `adapter` | path | folder or file containing low-rank adapter weights |
| `--map` | path | JSON target map |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--strength` | number | multiplier on the proposed change · Default `1.0` |
| `--preview` | flag | check factor assignment without staging a revision |
| `--expect` | text | require an exact match to a preview plan_sha256 |
| `--scale` | number | for a standalone file without any scaling metadata |

### forecast

Preview distinct stored outcomes for a sparse direction on a model.

```text
python workshop.py forecast [-h] [--trusted] [--detail DETAIL]
                                   [--stage-index STAGE_INDEX] [--out OUT]
                                   model history revision plan
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `plan` | path | direction and strengths as a JSON document |
| `--detail` | integer | maximum number of per-coordinate result cells · Default `4096` |
| `--stage-index` | integer | stage one verified outcome by its zero-based index |
| `--out` | path | new report JSON |

### screen-path

Share activation computations across edited candidates in a declared dense path.

```text
python workshop.py screen-path [-h] [--trusted] [--stage] [--check-all]
                                      [--out OUT]
                                      model history revision plan validation
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `plan` | path | plan JSON for this tool |
| `validation` | path | validation examples for candidate selection |
| `--stage` | flag | save only the selected and replayed revision |
| `--check-all` | flag | audit predictions with direct dense passes |
| `--out` | path | new report JSON |

### transmission

Trace complete linear paths and measure adjacent connections separately.

```text
python workshop.py transmission [-h] [--trusted] [--out OUT]
                                       model history revision plan
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `plan` | path | maps and ordered route lists |
| `--out` | path | new report JSON |

### review-answers

Resume independently restarted answer revisions on training prompts.

```text
python workshop.py review-answers [-h] [--trusted] [--output OUTPUT]
                                         [--steps STEPS] [--seconds SECONDS]
                                         [--attempts ATTEMPTS]
                                         [--rounds ROUNDS] [--minimum MINIMUM]
                                         [--blind] [--scratch SCRATCH]
                                         (--runner RUNNER | --process ...)
                                         [--timeout TIMEOUT]
                                         model history revision panel folder
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `panel` | path | cases and evaluation policy |
| `folder` | path | resumable private journal |
| `--output` | path | export lessons once all restarts are complete |
| `--steps` | integer | Default `128` |
| `--seconds` | number |  |
| `--attempts` | integer | Default `3` |
| `--rounds` | integer | Default `2` |
| `--minimum` | integer | Default `2` |
| `--blind` | flag | provide earlier answers without grade feedback |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### harvest

Collect confirmed answer alternatives and preference pairs on training inputs.

```text
python workshop.py harvest [-h] [--trusted] [--minimum MINIMUM]
                                  [--scratch SCRATCH] (--runner RUNNER |
                                  --process ...) [--timeout TIMEOUT]
                                  model history panel output
                                  revisions [revisions ...]
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `panel` | path | cases and evaluation policy |
| `output` | path | path for a new result |
| `revisions` | list | base or one or more checkpoint IDs |
| `--minimum` | integer | Default `2` |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### bias

Shift a vector by explicit index and verify each stored movement.

```text
python workshop.py bias [-h] [--trusted] [--parent PARENT]
                               model history target deltas
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `target` | text |  |
| `deltas` | text | comma-separated index:delta list |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |

### merge-models

Combine mapped task directions from multiple donor models.

```text
python workshop.py merge-models [-h] [--trusted] [--parent PARENT]
                                       [--scratch SCRATCH]
                                       model history plan
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `plan` | path | plan JSON for this tool |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--scratch` | path | existing temporary working area with enough free space for the model |

### preference

Fit one-step categorical preference pairs and verify protected choices.

```text
python workshop.py preference [-h] [--trusted] [--parent PARENT]
                                     [--bias BIAS] [--transpose] [--rank RANK]
                                     [--beta BETA] [--steps STEPS]
                                     [--max-norm MAX_NORM]
                                     [--max-drift MAX_DRIFT]
                                     model history target samples
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `target` | text | readout tensor |
| `samples` | path | NPZ with features, chosen, rejected and matching _val fields |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--bias` | text |  |
| `--transpose` | flag | use the opposite matrix orientation |
| `--rank` | integer | dimension of the low-rank approximation |
| `--beta` | number | Default `0.1` |
| `--steps` | integer | Default `64` |
| `--max-norm` | number | Default `1.0` |
| `--max-drift` | number | Default `1e-05` |

### fit

Fit a protected low-rank correction and validate after storage rounding.

```text
python workshop.py fit [-h] [--trusted] [--parent PARENT] [--transpose]
                              [--rank RANK] [--ridge RIDGE]
                              [--max-drift MAX_DRIFT] [--min-gain MIN_GAIN]
                              [--max-worsened MAX_WORSENED]
                              model history target samples
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `target` | text | linear projection tensor |
| `samples` | path | NPZ or SafeTensors with X, Y_delta, X_val, Y_val and protect |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--transpose` | flag | use the opposite matrix orientation |
| `--rank` | integer | dimension of the low-rank approximation · Default `8` |
| `--ridge` | number | regularization strength · Default `0.01` |
| `--max-drift` | number | Default `1e-05` |
| `--min-gain` | number | Default `0.0` |
| `--max-worsened` | integer | Default `0` |

### repair-votes

Recover readout gains and protect decisions across multiple group layouts.

```text
python workshop.py repair-votes [-h] [--trusted] [--parent PARENT]
                                       model history plan
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `plan` | path | plan JSON for this tool |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |

### repair-head

Fit a recorded linear head with protected states and independent checks.

```text
python workshop.py repair-head [-h] [--trusted] [--parent PARENT]
                                      model history recording settings
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `recording` | path |  |
| `settings` | path | JSON target, layer, labels, protect, optional projection settings |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |

### fit-head

Fit and stage a protected linear readout from a training NPZ.

```text
python workshop.py fit-head [-h] [--trusted] [--parent PARENT]
                                   [--transpose] [--bias BIAS]
                                   [--margin MARGIN] [--passes PASSES]
                                   [--max-drift MAX_DRIFT]
                                   model history target samples
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `target` | text | tensor name |
| `samples` | path | NPZ with features and classes and optional anchors |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--transpose` | flag | use the opposite matrix orientation |
| `--bias` | text | tensor name of the fixed bias |
| `--margin` | number | Default `0.25` |
| `--passes` | integer | Default `40` |
| `--max-drift` | number | Default `1e-05` |

## Run experiments

[`chain verify`](#chain-verify) · [`chain pinpoint`](#chain-pinpoint) · [`chain compare`](#chain-compare) · [`chain challenge`](#chain-challenge) · [`signature`](#signature) · [`identify`](#identify) · [`pin-media`](#pin-media) · [`campaign`](#campaign) · [`diagnose`](#diagnose) · [`confirm`](#confirm) · [`prefix-probe`](#prefix-probe) · [`challenge`](#challenge) · [`ab`](#ab) · [`intervene`](#intervene) · [`preview`](#preview) · [`evaluate`](#evaluate) · [`parity`](#parity) · [`audit-grades`](#audit-grades) · [`regrade`](#regrade)

### chain verify

Replay grades for all checkpoints without loading a model.

Follow the same case through repeated passes and ancestors. Differences in wording can still pass the grade.

```text
python workshop.py chain verify [-h] --file FILE [--history HISTORY]
                                       [--html HTML] [--json JSON] [--id ID]
                                       [--include-answers]
```

| Argument | Value | Notes |
|---|---|---|
| `--file` | path | Workshop evaluation JSON |
| `--history` | path | also list edited tensors or changed files |
| `--html` | path | new standalone report path |
| `--json` | path | new structured trace path |
| `--id` | text | focus on a single case |
| `--include-answers` | flag | include private input, output and token details |

### chain pinpoint

Locate a single question and review every recorded repeat.

Follow the same case through repeated passes and ancestors. Differences in wording can still pass the grade.

```text
python workshop.py chain pinpoint [-h] --file FILE [--history HISTORY]
                                         [--html HTML] [--json JSON] --id ID
                                         [--include-answers]
```

| Argument | Value | Notes |
|---|---|---|
| `--file` | path | Workshop evaluation JSON |
| `--history` | path | also list edited tensors or changed files |
| `--html` | path | new standalone report path |
| `--json` | path | new structured trace path |
| `--id` | text | focus on a single case |
| `--include-answers` | flag | include private input, output and token details |

### chain compare

Measure a staged revision and all its ancestors in a fresh runtime.

Follow the same case through repeated passes and ancestors. Differences in wording can still pass the grade.

```text
python workshop.py chain compare [-h] [--trusted] --out OUT
                                        [--scratch SCRATCH] (--runner RUNNER |
                                        --process ...) [--timeout TIMEOUT]
                                        [--id ID] [--include-answers]
                                        model history revision panel
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `panel` | path | cases and evaluation policy |
| `--out` | path | new directory for full evidence and a report |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |
| `--id` | text | focus on a single case |
| `--include-answers` | flag | include private input, output and token details |

### chain challenge

Build a portable reasoning and code panel.

Follow the same case through repeated passes and ancestors. Differences in wording can still pass the grade.

```text
python workshop.py chain challenge [-h] --out OUT
                                          [--split {train,validation,test}]
                                          [--seed SEED]
                                          [--difficulty DIFFICULTY]
                                          [--size SIZE] [--batch BATCH]
                                          [--repeats REPEATS]
```

| Argument | Value | Notes |
|---|---|---|
| `--out` | path | new output path |
| `--split` | text | role of these examples · train, validation, test · Default `validation` |
| `--seed` | integer | random seed for reproducible draws · Default `8741` |
| `--difficulty` | integer | Default `2` |
| `--size` | integer | Default `6` |
| `--batch` | repeatable | batch size, repeat the option for multiple sizes |
| `--repeats` | integer | independent passes per setting · Default `3` |

### signature

Select a small set of cases that distinguishes checkpoint grades.

```text
python workshop.py signature [-h] [--trusted] [--include INCLUDE]
                                    [--errors ERRORS] [--erasures ERASURES]
                                    [--nodes NODES] [--scratch SCRATCH]
                                    [--runner RUNNER | --process ...]
                                    [--timeout TIMEOUT]
                                    model history output reports [reports ...]
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `output` | path | path for a new result |
| `reports` | list | reports on the same training or validation panel |
| `--include` | repeatable | only include these revisions, one per --include |
| `--errors` | integer | maximum number of mistaken grades · Default `0` |
| `--erasures` | integer | maximum number of missing grades · Default `0` |
| `--nodes` | integer | Default `100000` |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### identify

Replay a verified behavioral signature on a checkpoint or enter graded bits.

```text
python workshop.py identify [-h] (--bits BITS | --model MODEL)
                                   [--archive] [--scratch SCRATCH] [--trusted]
                                   [--runner RUNNER | --process ...]
                                   [--timeout TIMEOUT]
                                   signature
```

| Argument | Value | Notes |
|---|---|---|
| `signature` | path |  |
| `--bits` | text | observed 0, 1 and ? in signature ID order |
| `--model` | path | a file or dedicated model directory |
| `--archive` | flag | preserve arbitrary complete artifact using a temporary archive |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### pin-media

Verify media under one folder and add content hashes to a case panel.

```text
python workshop.py pin-media [-h] assets panel output
```

| Argument | Value | Notes |
|---|---|---|
| `assets` | path | base directory for relative data paths |
| `panel` | path | cases and evaluation policy |
| `output` | path | path for a new result |

### campaign

Try and resume grouped edits on a validation panel.

```text
python workshop.py campaign [-h] [--trusted] [--parent PARENT]
                                   [--steps STEPS]
                                   [--strategy {search,credit}]
                                   [--seconds SECONDS] [--freeze] [--effects]
                                   [--scratch SCRATCH] (--runner RUNNER |
                                   --process ...) [--timeout TIMEOUT]
                                   model history plan validation folder
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `plan` | path | plan JSON for this tool |
| `validation` | path | validation examples for candidate selection |
| `folder` | path | working directory |
| `--parent` | text | start the proposed edit from this checkpoint · Default `base` |
| `--steps` | integer | maximum additional trials · Default `1` |
| `--strategy` | text | search for higher quality or reduce joint binary-credit uncertainty · search, credit · Default `search` |
| `--seconds` | number | soft time limit between completed trials |
| `--freeze` | flag | lock one eligible measured winner |
| `--effects` | flag | include paired switch comparisons |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### diagnose

Trace one validation question through measured switch combinations.

```text
python workshop.py diagnose [-h] [--trusted] [--focus FOCUS]
                                   [--against AGAINST] [--part PART |
                                   --metric] [--limit LIMIT]
                                   [--source-dir SOURCE_DIR]
                                   (--runner RUNNER | --process ...)
                                   [--timeout TIMEOUT]
                                   model history folder case
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `folder` | path | working directory |
| `case` | text | validation case ID |
| `--focus` | text | measured switch mask, default most recent stable trial |
| `--against` | text | comparison mask, default all off |
| `--part` | integer | zero-based function test or item index |
| `--metric` | flag | compare negative worst observed error |
| `--limit` | integer | Default `20` |
| `--source-dir` | path | original recipe directory for relative edit inputs |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### confirm

Open a disjoint final test panel for an already frozen search.

```text
python workshop.py confirm [-h] [--trusted] [--source-dir SOURCE_DIR]
                                  [--scratch SCRATCH] (--runner RUNNER |
                                  --process ...) [--timeout TIMEOUT]
                                  model history folder panel
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `folder` | path | working directory |
| `panel` | path | cases and evaluation policy |
| `--source-dir` | path | original recipe directory for relative edit inputs |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### prefix-probe

Compare real decoder cache reuse with full prompt processing.

```text
python workshop.py prefix-probe [-h] [--trusted]
                                       [--max-tokens MAX_TOKENS]
                                       [--repeats REPEATS] [--reserve RESERVE]
                                       [--tolerance TOLERANCE]
                                       [--device DEVICE] [--scratch SCRATCH]
                                       model history revision cases output
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `cases` | path | JSON array of id, draft and final prompt records |
| `output` | path | new JSON timing report |
| `--max-tokens` | integer | Default `8` |
| `--repeats` | integer | independent passes per setting · Default `5` |
| `--reserve` | integer | Default `1` |
| `--tolerance` | number | Default `1e-05` |
| `--device` | text | local runtime device · Default `cpu` |
| `--scratch` | path | existing temporary working area with enough free space for the model |

### challenge

Create a repeatable code, math, planning and memory panel.

```text
python workshop.py challenge [-h] [--stress | --fixed]
                                    [--split {train,validation,test}]
                                    [--seed SEED] [--difficulty DIFFICULTY]
                                    [--size SIZE] [--group GROUP]
                                    [--repeats REPEATS] [--batch BATCH]
                                    output
```

| Argument | Value | Notes |
|---|---|---|
| `--stress` | flag | include long retrieval, multi-step and item checks |
| `--fixed` | flag | 40 fixed exercises, validation only. Supports --batch, --repeats, --group |
| `output` | path | path for a new result |
| `--split` | text | role of these examples · train, validation, test · Default `validation` |
| `--seed` | integer | random seed for reproducible draws · Default `8741` |
| `--difficulty` | integer | Default `2` |
| `--size` | integer | examples per non-code task · Default `6` |
| `--group` | repeatable | only include this group, repeat as needed |
| `--repeats` | integer | independent passes per setting · Default `3` |
| `--batch` | repeatable | batch size, repeat as needed |

### ab

Compare any two model files or dedicated directories on the same questions.

```text
python workshop.py ab [-h] --left-runner LEFT_RUNNER
                             [--right-runner RIGHT_RUNNER] [--scratch SCRATCH]
                             [--trusted]
                             left right panel out
```

| Argument | Value | Notes |
|---|---|---|
| `left` | path |  |
| `right` | path |  |
| `panel` | path | cases and evaluation policy |
| `out` | path | new output path |
| `--left-runner` | path |  |
| `--right-runner` | path | defaults to the left runtime |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |

### intervene

Test hidden states on two revisions with readback and self-copy controls.

```text
python workshop.py intervene [-h] [--trusted] --runner RUNNER
                                    [--against AGAINST] [--out OUT]
                                    [--scratch SCRATCH]
                                    model history revision plan
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `plan` | path | plan JSON for this tool |
| `--runner` | path | dense, ONNX or local causal transformer settings |
| `--against` | text | reference checkpoint · Default `base` |
| `--out` | path | new output path |
| `--scratch` | path | existing temporary working area with enough free space for the model |

### preview

Compare inputs on two checkpoints without grades or a bake.

Use unlabeled example inputs. Preview results do not authorize a graded export.

```text
python workshop.py preview [-h] [--trusted] [--against AGAINST]
                                  [--scratch SCRATCH] (--runner RUNNER |
                                  --process ...) [--timeout TIMEOUT]
                                  model history revision inputs
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `inputs` | path | JSON object with inputs, batch_size and repeats |
| `--against` | text | reference checkpoint · Default `base` |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### evaluate

Compare a branch to every ancestor with repeated runs.

Use a fresh report path. A validation result cannot authorize a graded export.

```text
python workshop.py evaluate [-h] [--trusted] [--scratch SCRATCH]
                                   (--runner RUNNER | --process ...)
                                   [--timeout TIMEOUT]
                                   model history revision panel out
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `panel` | path | cases and evaluation policy |
| `out` | path | new output path |
| `--scratch` | path | parent directory with space for a temporary model |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |

### parity

Compare the same evaluation across runtimes, devices or repeated trials.

```text
python workshop.py parity [-h] [--detail DETAIL] [--out OUT]
                                 reference trial
```

| Argument | Value | Notes |
|---|---|---|
| `reference` | path | earlier complete evidence JSON |
| `trial` | path | second complete evidence JSON |
| `--detail` | integer | maximum number of first-difference examples · Default `24` |
| `--out` | path | unused path for the comparison JSON |

### audit-grades

Review hidden losses, incomplete answers and related cases without rerunning inference.

Inspect alternative wording, missing answers and related cases. Derived panels are for validation only.

```text
python workshop.py audit-grades [-h] [--policy POLICY]
                                       [--detail DETAIL] [--show-answers]
                                       [--out OUT] [--panel-out PANEL_OUT]
                                       evidence
```

| Argument | Value | Notes |
|---|---|---|
| `evidence` | path | complete evaluation JSON |
| `--policy` | path | JSON wording forms, groups or alternatives. Omit for suggested English forms |
| `--detail` | integer | maximum number of case examples · Default `24` |
| `--show-answers` | flag | include matched answer excerpts in this private review |
| `--out` | path | new file for the diagnostic JSON |
| `--panel-out` | path | new private validation-only panel with added alternatives |

### regrade

Recompute a recorded grade and show failures without running a model.

Check the recorded evidence. A full evaluation is still necessary after changing weights.

```text
python workshop.py regrade [-h] evidence
```

| Argument | Value | Notes |
|---|---|---|
| `evidence` | path |  |

## Finalize and restore

[`seal`](#seal) · [`delivery`](#delivery) · [`make-delta`](#make-delta) · [`apply-delta`](#apply-delta) · [`carry`](#carry) · [`check-transfer`](#check-transfer) · [`resume`](#resume) · [`bake`](#bake) · [`verify-recovery`](#verify-recovery) · [`restore-original`](#restore-original) · [`verify-bake`](#verify-bake) · [`undo`](#undo)

### seal

Prepare byte patches from the matching Workshop bake.

```text
python workshop.py seal [-h] [--trusted]
                               model history revision baked output
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `baked` | path | export folder containing model and receipt.json |
| `output` | path | path for a new result |

### delivery

Reconstruct or reverse a verified set of model files.

```text
python workshop.py delivery [-h] --sha256 SHA256 [--reverse]
                                   source folder output
```

| Argument | Value | Notes |
|---|---|---|
| `source` | path | input folder or one source file |
| `folder` | path | sealed update with delivery.json |
| `output` | path | new folder |
| `--sha256` | text | SHA-256 of delivery.json |
| `--reverse` | flag | apply the stored patch in reverse |

### make-delta

Create one reversible binary transformation without grading.

```text
python workshop.py make-delta [-h] original final output
```

| Argument | Value | Notes |
|---|---|---|
| `original` | path | input file before editing |
| `final` | path | finished file |
| `output` | path | new .nwd file |

### apply-delta

Apply or reverse one verified .nwd file.

```text
python workshop.py apply-delta [-h] --sha256 SHA256 [--reverse]
                                      source patch output
```

| Argument | Value | Notes |
|---|---|---|
| `source` | path |  |
| `patch` | path | reversible .nwd file |
| `output` | path | new file |
| `--sha256` | text | SHA-256 of the patch |
| `--reverse` | flag | apply the stored patch in reverse |

### carry

Package one branch with the base or a completed bake for transfer.

The transfer includes model data. Check permissions and keep private inputs local.

```text
python workshop.py carry [-h] [--trusted] [--baked BAKED]
                                [--scratch SCRATCH]
                                model history revision output
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `output` | path | path for a new result |
| `--baked` | path | include a finished model and exact original recovery data |
| `--scratch` | path | existing temporary working area with enough free space for the model |

### check-transfer

Verify transferred weights and history.

```text
python workshop.py check-transfer [-h] [--trusted] folder
```

| Argument | Value | Notes |
|---|---|---|
| `folder` | path | working directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |

### resume

Restore the exact base and history from a transfer to a fresh folder.

Use a new output and keep the original transfer intact.

```text
python workshop.py resume [-h] [--scratch SCRATCH] [--trusted]
                                 folder output
```

| Argument | Value | Notes |
|---|---|---|
| `folder` | path | working directory |
| `output` | path | path for a new result |
| `--scratch` | path | existing temporary working area with enough free space for the model |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |

### bake

Write a standalone model into a fresh directory and verify it.

Use a matching test report with its runtime or explicitly choose weights only. Private recovery can reconstruct original data.

```text
python workshop.py bake [-h] [--trusted] (--evidence EVIDENCE |
                               --weights-only) [--guard REPORT]
                               [--runner RUNNER | --process ...]
                               [--timeout TIMEOUT] [--with-recovery]
                               model history revision output
```

| Argument | Value | Notes |
|---|---|---|
| `model` | path | checkpoint file, .wsp.json map or SafeTensors directory |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |
| `history` | path | edit history directory |
| `revision` | text | full revision ID or a unique prefix of at least 8 characters |
| `output` | path | path for a new result |
| `--evidence` | path | passing test report. Supply the same runner for fresh replay. |
| `--weights-only` | flag | explicitly export an ungraded research checkpoint |
| `--guard` | repeatable | also verify and replay this other test of the same weights and runtime. Repeat as needed. |
| `--runner` | path | built-in runtime settings JSON |
| `--process` | argument list | trusted executable and its arguments, always last |
| `--timeout` | number | seconds per external process call · Default `300` |
| `--with-recovery` | flag | include private, reversible patches to recreate every original file without history |

### verify-recovery

Check reverse patches against a pinned receipt.

Compare with the recovery SHA-256 saved separately when the export was made.

```text
python workshop.py verify-recovery [-h] --sha256 SHA256 baked
```

| Argument | Value | Notes |
|---|---|---|
| `baked` | path | export folder containing model and receipt.json |
| `--sha256` | text | recovery index pin saved when the model was baked |

### restore-original

Recover original files from a self-contained bake.

Supply an intact export and the saved recovery pin. This reconstructs the initial files in a new folder without history.

```text
python workshop.py restore-original [-h] --sha256 SHA256 baked output
```

| Argument | Value | Notes |
|---|---|---|
| `baked` | path | export folder containing model and receipt.json |
| `output` | path | path for a new result |
| `--sha256` | text | recovery index pin saved when the model was baked |

### verify-bake

Reopen exported files and confirm their identity.

```text
python workshop.py verify-bake [-h] [--trusted] baked
```

| Argument | Value | Notes |
|---|---|---|
| `baked` | path | export folder containing model and receipt.json |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |

### undo

Recover original tensors into a new directory from a bake and its history.

Keep the exported model and its history. Choose an ancestor on this branch.

```text
python workshop.py undo [-h] [--to TO] [--trusted] baked history output
```

| Argument | Value | Notes |
|---|---|---|
| `baked` | path | export folder containing model and receipt.json |
| `--to` | text | ancestor to restore from the current branch · Default `base` |
| `history` | path | checkpoint history directory |
| `output` | path | path for a new result |
| `--trusted` | flag | allow a trusted .pt state dict or HDF5/Keras file |

## Earlier studies

[`relay`](#relay) · [`session`](#session) · [`density`](#density) · [`conflict`](#conflict) · [`weave`](#weave) · [`circuit`](#circuit) · [`implant`](#implant) · [`arc`](#arc) · [`merge`](#merge) · [`strength`](#strength) · [`connect`](#connect) · [`teach`](#teach) · [`demo`](#demo) · [`rank`](#rank) · [`gates`](#gates) · [`repair`](#repair) · [`surgery`](#surgery) · [`gradual`](#gradual) · [`anchor`](#anchor) · [`feedback`](#feedback) · [`imagine`](#imagine) · [`stability`](#stability) · [`trace`](#trace) · [`audit`](#audit)

### relay

Measure which paths actually carry a decision with matched signal swaps.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py relay [-h] [--source SOURCE] [--seed SEED]
                                new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |
| `--source` | path | numeric NPZ with states, weight, direct, columns, target and stratum |
| `--seed` | integer | random seed for reproducible draws · Default `6693` |

### session

Pause and resume six checkpointed CPU stages.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py session [-h] [--resume] [--seconds SECONDS]
                                  [--max-new MAX_NEW]
                                  folder
```

| Argument | Value | Notes |
|---|---|---|
| `folder` | path | working directory |
| `--resume` | flag | continue an interrupted run |
| `--seconds` | number | Default `30.0` |
| `--max-new` | integer |  |

### density

Audit saved gated projections without loading a model.

This earlier command expects gated SafeTensors projections. Use layer-map for a general project.

```text
python workshop.py density [-h] [--previous PREVIOUS] [--site SITES]
                                  [--out OUT] [--require-growth]
                                  checkpoint
```

| Argument | Value | Notes |
|---|---|---|
| `checkpoint` | path | safetensors file or directory of non-overlapping shards |
| `--previous` | path | earlier checkpoint for comparison |
| `--site` | repeatable |  |
| `--out` | path | new JSON report |
| `--require-growth` | flag | require unchanged prefixes and connected additions at every selected site |

### conflict

Explain incompatible requirements and replay their alternatives.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py conflict [-h] [--source SOURCE]
                                   [--max-calls MAX_CALLS]
                                   new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |
| `--source` | path | NPZ with dependencies, settings and passed |
| `--max-calls` | integer | Default `512` |

### weave

Choose interacting readout columns, replay and export after verification.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py weave [-h] [--source SOURCE] [--checks CHECKS]
                                [--max-runs MAX_RUNS]
                                new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |
| `--source` | path | NPZ with weight, options, states, accepted, group and split |
| `--checks` | integer | Default `9` |
| `--max-runs` | integer | Default `4096` |

### circuit

Graft a bounded arithmetic circuit into a counter, swap internal states and restore.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py circuit [-h] [--expression EXPRESSION] [--seed SEED]
                                  [--case-seed CASE_SEED]
                                  new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |
| `--expression` | text | optional unsigned inputs of up to three digits, e.g. (37+58)*4 |
| `--seed` | integer | random seed for reproducible draws · Default `729005` |
| `--case-seed` | integer | Default `776531` |

### implant

Learn new hidden neurons and check their effect on a CPU model.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py implant [-h] [--source SOURCE] [--margin MARGIN]
                                  [--sweep SWEEP]
                                  new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |
| `--source` | path | NPZ with normalized MLP parameters and split examples |
| `--margin` | number | Default `0.25` |
| `--sweep` | integer | search this many strength intervals and keep a private calibration cache · Default `0` |

### arc

Reopen the saved search from implant --sweep.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py arc [-h] --receipt RECEIPT [--steps STEPS]
                              [--radius RADIUS] [--margin MARGIN]
                              paths
```

| Argument | Value | Notes |
|---|---|---|
| `paths` | path |  |
| `--receipt` | text | trusted digest printed by implant |
| `--steps` | integer | Default `1000000` |
| `--radius` | integer | Default `1000` |
| `--margin` | number | Default `0.0` |

### merge

Combine multiple readout edits and replay a single finalist.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py merge [-h] [--source SOURCE] [--margin MARGIN]
                                [--budget BUDGET] [--signed]
                                new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |
| `--source` | path | NPZ with weight, candidates, states, accepted, split and group |
| `--margin` | number | Default `0.12` |
| `--budget` | number | Default `1.0` |
| `--signed` | flag |  |

### strength

Explore blend strengths, protect answers and replay one selection.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py strength [-h] [--source SOURCE] [--margin MARGIN]
                                   new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |
| `--source` | path | NPZ with weight, proposed, states, accepted, split and group |
| `--margin` | number | Default `0.01` |

### connect

Compare a direct gate repair with a learned cross-depth connection.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py connect [-h] [--source SOURCE] [--rank RANK]
                                  [--movement MOVEMENT]
                                  new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |
| `--source` | path | numeric NPZ with source, states, gate, wanted, group, split |
| `--rank` | integer | dimension of the low-rank approximation · Default `4` |
| `--movement` | number | Default `0.01` |

### teach

Fit, replay, trace and roll back a linear readout on CPU.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py teach [-h] [--source SOURCE] [--resume]
                                [--repeats REPEATS] [--steps STEPS]
                                [--ridge RIDGE] [--margin LEVELS]
                                folder
```

| Argument | Value | Notes |
|---|---|---|
| `folder` | path | working directory |
| `--source` | path | numeric NPZ with weight, states, accepted, split and group |
| `--resume` | flag | reuse compatible completed trial grades |
| `--repeats` | integer | independent passes per setting · Default `2` |
| `--steps` | integer | Default `192` |
| `--ridge` | number | regularization strength · Default `0.08` |
| `--margin` | repeatable |  |

### demo

Score the recorded Dory gate projections with standard Python.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py demo [-h]
```

### rank

Rank your activation columns from a numeric NPZ.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py rank [-h] [--top TOP] [--risk RISK] [--out OUT]
                               source
```

| Argument | Value | Notes |
|---|---|---|
| `source` | path |  |
| `--top` | integer | number of results to display · Default `5` |
| `--risk` | number | Default `1.0` |
| `--out` | path | new output path |

### gates

Fit and rank candidate gate matrices from NPZ calibration and validation states.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py gates [-h] [--risk RISK] source new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `source` | path |  |
| `new_folder` | path | directory to create for this run |
| `--risk` | number | Default `2.0` |

### repair

Refit only the gate rows, then check separate data.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py repair [-h] [--margin MARGIN]
                                 [--tolerance TOLERANCE] [--ridge RIDGE]
                                 [--boundary BOUNDARY] [--max-shift MAX_SHIFT]
                                 [--max-steps MAX_STEPS]
                                 source new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `source` | path |  |
| `new_folder` | path | directory to create for this run |
| `--margin` | number | Default `4.0` |
| `--tolerance` | number | Default `0.02` |
| `--ridge` | number | regularization strength · Default `0.2` |
| `--boundary` | number | Default `0.0` |
| `--max-shift` | number | Default `0.05` |
| `--max-steps` | integer | Default `128` |

### surgery

Train two small networks, test transplants and verify rollback.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py surgery [-h] new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |

### gradual

Introduce small groups of connections and replay the first failing step.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py gradual [-h] new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |

### anchor

Keep prior successes while restoring one incoming row in small steps.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py anchor [-h] new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |

### feedback

Cut or swap one visit of a shared projection.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py feedback [-h] new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |

### imagine

Learn a tiny internal forecast and swap its coordinates on CPU.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py imagine [-h] new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |

### stability

Audit per-case retention across arbitrary run orders and batch sizes.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py stability [-h] [--source SOURCE] new_folder
```

| Argument | Value | Notes |
|---|---|---|
| `new_folder` | path | directory to create for this run |
| `--source` | path | numeric NPZ file, omit to try the CPU example |

### trace

Locate first token changes and losses across a JSON checkpoint history.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py trace [-h] nodes out
```

| Argument | Value | Notes |
|---|---|---|
| `nodes` | path |  |
| `out` | path | new output path |

### audit

Verify a staged wiring journal and trace a case.

Historical experiment. Check the supplied scripts and task assumptions before using your own data.

```text
python workshop.py audit [-h] [--case CASE] folder
```

| Argument | Value | Notes |
|---|---|---|
| `folder` | path | working directory |
| `--case` | text |  |


## Checkpoint storage

See the [storage guide](../STORAGE.md).

### checkpoint pack

Compress and verify a file or folder.

    python workshop.py checkpoint pack source archive

### checkpoint verify

Verify every file in a checkpoint archive.

    python workshop.py checkpoint verify archive

### checkpoint restore

Restore the collection into a fresh directory.

    python workshop.py checkpoint restore archive destination

### checkpoint collect

Collect and verify a checkpoint archive in one operation. Omit the destination for a timestamped archive beside the input.

    python workshop.py checkpoint collect source [destination]
