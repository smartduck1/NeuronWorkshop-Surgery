# Neuron Workshop 207

A portable kit for finding neural connections, trying edits and tracing losses. Start with the viewer and move to real weight changes on two tiny local models. You can use the same APIs on your own compatible PyTorch layers.

## Start here

[Explore measured wins and losses](START%20HERE.html) · [Follow a repair](REPAIR.html) · [Search the tools](TOOLBOX.html) · [Field guide](FIELDGUIDE.md) · [Study and limits](STUDY-207.md)

Open the offline pages after extracting the ZIP. Change the question, picture panel and batch order. The original [connection finder](CONNECTIONS.html) and every earlier lab are still included.

```text
python workshop.py verify --strict
python evidence/frontier.py
python workshop.py tools "relay" --details --top 3
```

After installing the requirements, try `python workshop.py relay first-path` to measure where decisions travel and `python workshop.py weave first-fit` to combine readout edits. In [the conflict experiment](CONFLICT.html) two requirements need different strengths of the same connection. Test a different direction and see which answers survive. Use `python workshop.py session my-trial --max-new 1` and then `python workshop.py session my-trial --resume` to rehearse a clean stop.

The private model runs are experimental. A perfect replay on familiar cases still left losses on fresh pictures. The archive includes runnable small experiments and counts for independent checks. No full model or private media are included.

## Version 206

[Inside a turn](IMAGINATION.html) · [How to fit and test the wiring](IMAGINATION.md) · [Research report](STUDY-206.md)

Run `python workshop.py imagine forecast-01` in a fresh folder to learn a visual transition on CPU. Follow a measured prediction before a question, swap a single coordinate or cut the relay in the recorded trials. Inspect which answers were gained and lost. Run `python evidence/imagination.py`, `python evidence/grounding.py` and `python evidence/precision.py` to check the counts from the saved decisions. The Dory checkpoint stays local.

## Version 205

[Inspect batch stability](STABILITY.html) · [Try the new tools](STABILITY.md) · [Read the study](STUDY-205.md)

Run `python workshop.py stability first-run` for a CPU demonstration or `python evidence/stability.py` to recount the decisions. Fit gate rows across several shapes, preserve the behavior of ordinary text, forecast arithmetic changes and measure the effect of removing sensory connections. Keep the old successes visible alongside new gains.

## Version 204

[Explore the results](FEEDBACK.html), [follow a shared projection](FEEDBACK.md) or [read the two-pass study](STUDY-204.md). Run `python workshop.py feedback visit-01` to train a small network and interrupt individual visits. Run `python evidence/feedback.py` for a recount of three disjoint photo panels. The new modules fold shared coordinates into native weights, swap selected signals and fit earlier successes together.

## Version 203

[Try the connection repair](ANCHORS.md) or [read the new speaker study](STUDY-203.md). Run `python workshop.py anchor my-anchor-01` for a CPU demonstration. Use `python evidence/retention.py` to recount the recorded experimental results. The new tools compare each previously correct decision, isolate incoming rows, protect fragile examples and check stability across batch sizes.

## Version 202

Try a connection in stages and find the first group that breaks a previously correct answer. The [staged wiring guide](WIRING.md) includes commands, examples and instructions for applying a saved step to your own model. The [research record](RESEARCH.md) shows the measured Dory trials, including the losses. The connection finder below still reproduces the original 201 experiments.

## Original connection finder

1. Extract the entire ZIP to a writable folder. Open **START HERE.html** in a modern browser with JavaScript enabled. The page includes all its own data. You can disconnect from the internet.
2. Choose **Original connection finder** and click **Rank 10 choices**. Switch from block 33 to 34 and try again. Watch the difference between the local score and the full-model trials.
3. Select **Trace the failure**. Check block 33, then reset and check block 34. The first Python token changes. Scroll down and try cutting the truck connection on its own.
4. For a terminal version, open a terminal in the extracted folder. The demo, file verification and checkpoint trace only use standard Python.

```text
python workshop.py verify
python workshop.py demo
python workshop.py trace examples/history.json my-trace.json
```

The trace example uses illustrative token IDs. See evidence/dory.json for measured results. The ZIP includes no Dory, CLIP or Whisper checkpoint, raw photos, recordings, personal project directories, credentials or cloud launcher. The recorded full-size trials cannot be rerun from this ZIP alone. You can recompute the local gate approximation using the included projections, run all the small network experiments and work on your own model.

## Install the optional Python tools

Use a recent 64-bit Python with compatible NumPy, safetensors and PyTorch wheels. Python 3.11 or 3.12 is a good starting point. This build was tested on Windows with Python 3.13, PyTorch 2.14.1, NumPy 2.5.4 and safetensors 0.8.0. A CPU works. The first pip installation requires internet access unless you have cached the packages. PyTorch can be a large download.

**Windows PowerShell** in the extracted folder

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe workshop.py test
.\.venv\Scripts\python.exe workshop.py surgery my-run
```

**macOS or Linux** in the extracted folder

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python workshop.py test
.venv/bin/python workshop.py surgery my-run
```

In the commands below substitute your virtual environment's Python for `python`. The package does not need a server, model service, API key or GPU. An existing environment with the dependencies also works. Keep all folders together. Use the module commands from this directory so sibling imports resolve.

## Your first real transplant

`python workshop.py surgery my-run` trains two small classifiers on generated numeric inputs, ranks donor channels, stages several blends, validates every proposal and checks the original weights after rollback. Use a new output directory each time.

* **separated** is a positive control. Inputs occupy separate rotated subspaces. The host grows silent cells and an input projection protects the old subspace.
* **overlap** is deliberately harder. The tasks share coordinates and the procedure reuses existing host cells. If every trial loses an earlier success, the selector abstains. You can still inspect the labeled diagnostic trial.

Inspect each run's report.json for individual win and loss IDs, candidate ranking, rollback status and patch digest. The base.safetensors file stores the tiny host. The trial.safetensors file stores the chosen or diagnostic edit. A saved trial can be rejected. Its presence does not certify an improvement. The output folders include numeric NPZ examples for the ranking CLI.

## Use a tool on its own

| Command | Purpose |
| --- | --- |
| `python workshop.py gradual my-steps` | Ramp groups, split failures, save accepted checkpoints and verify rollback on a small CPU network. |
| `python workshop.py audit my-steps --case "shared negative"` | Check the recorded transitions and file hashes and find the first failing step. |
| `python workshop.py repair examples/repair.npz my-repair` | Fit an incoming gate, check separate examples and export a proposal only if the local checks pass. |
| `python workshop.py rank examples/routes.npz --top 3` | Find class-selective channels with lower activity on protected examples. |
| `python workshop.py rank my-run/overlap/activations.npz --risk 2 --out routes.json` | Rank a real donor activation matrix with optional output alignment. |
| `python workshop.py gates examples/gates.npz my-gates` | Fit ten gate proposals from a training split and rank them on separate calibration cases. |
| `python examples/connect.py` | Expand a PyTorch layer, transfer paired rows and columns, measure responses and roll back. |
| `python examples/timeline.py my-ledger` | Save a revision, roll back, replay that revision and restore the original. |
| `python workshop.py trace examples/history.json trace.json` | Locate the first observed regression and later repair in a checkpoint history. |
| `python -m wsp_tools.wsp_surgery --verify` | Exercise the low-rank editor and KL guard on CPU. |
| `python -m wsp_tools.wsp_surgery_doctor --help` | Inspect supported adapter factors and precision. |
| `python workshop.py test` | Run the complete CPU regression suite. |
| `python workshop.py verify` | Verify the published files against SHA256SUMS. Extra local files are ignored. |

## Bring your own data

Use numeric NPZ arrays with consistent row ordering and no pickled objects.

- **rank** expects `task` shaped N × neurons, integer `labels` of length N and `protected` shaped M × neurons. Use at least two examples per class and consecutive labels 0 through C−1. Optionally add `alignment`, the cosine of each neuron's output column with each class direction, shaped neurons × C. Without alignment, positive and negative correlations both count. Inspect the direction before choosing a connection.
- **gates** expects `train`, `train_guard`, `dev` and `dev_guard` matrices with the same input width D. Provide `train_labels` and `dev_labels`, one integer per task example. The starting `gate` has shape C × D. The measured partner projection `up` has shape dev examples × C. Each class owns one tested gate. The command writes `options.npz` with a candidate × C × D matrix and a ranking.json report. Use the reported index to select a candidate to try. The command never edits a model.
- **trace** expects a parent-first JSON list. Each entry has a unique name, a parent name or null, and graded rows. Keep prompts, tokenizer identity, stopping conditions, rubric and context comparable. The example illustrates a failure and a repaired descendant. A changed correct answer is tracked separately from a regression.

## Use your own model

In examples/connect.py replace the two networks, layer names and indices. Use models in evaluation mode and a bounded, reproducible batch. The pair is the hidden input projection followed by its output projection. A gated MLP may pass a third projection name for the gate. Unequal dimensions need explicit maps. The input map has shape donor input × host input. The output map has shape host output × donor output. No automatic claim of semantic compatibility is made.

For mapped or direct edits use `neuronkit.graft.transplant`. It stages the selected input rows, hidden biases and matching output columns. The output bias stays with the host. `Surgery.stage` also supports direct indexed changes. `with plan.trial():` restores the touched slices even on exceptions. After leaving the trial use `plan.save(path)` and `Surgery.load(model, path)` for a portable delta. Reload checks only the original affected slices. Preserve and identify the entire base model separately. Use `expand_pair` only on plain Linear → pointwise activation → Linear paths with no hidden-width normalization, tied tensors or external shape bookkeeping. It returns a separate copy and requires enough memory for that copy.

To cut connections in a reversible trial, use an evaluation-only function that returns ordinary scalar or JSON-like results.

```python
from neuronkit.graft import cut_sweep
# model and x are defined in examples/connect.py
rows = cut_sweep(model, [('2', 3), ('2', 8)],
                 lambda m: m(x)[0].tolist(), order=2, budget=4)
```

Use the high-level operations on materialized floating-point layers in one process with exclusive ownership. Do not use active optimizers, concurrent generation, quantized, offloaded or sharded layers, tied weights, or compiled graphs. Keep an untouched base, isolate the trial and validate on fresh data before any deployment. After training mode changes, cached attention states must be regenerated for an honest comparison.

## Tool map

| Module | Role |
| --- | --- |
| neuronkit.paths | Connection scoring, gate library and proxy ranking. |
| neuronkit.graft | Paired transplantation, activation capture, expansion, ablation and reversible patches. |
| neuronkit.screen | Measure wins and losses per panel. A strict vote can decline all proposals. |
| neuronkit.demo and neuronkit.experiment | Recompute Dory projection scores or run the two live CPU tasks. |
| wsp_tools.wsp_live_surgery | Compare matched answers, repeated trials and protected cases using LiveChain. |
| wsp_tools.wsp_surgery and wsp_weight_lab | Protected low-rank edits, WeightVersionTree, MultiDirectionArena and replayable ledgers. |
| wsp_tools.wsp_live_interactions | Test combinations of candidate edits and identify interactions. |
| wsp_tools.wsp_chaintrace and wsp_causebook | Follow token divergences, first observed failures and evidence across branches. |
| wsp_tools.wsp_wire_tracer and wsp_circuit_tracer | Inspect writer-reader coupling, causal patching and token directions in compatible transformers. |
| wsp_tools.wsp_factors, wsp_signal_tracer and wsp_surgery_doctor | Inspect supported adapter factors, subspace alignment and precision. |
| wsp_tools.code_checks, code_witness, live_results and live_rubric | Score bounded function tasks, reduce counterexamples and check answer equivalence. The interpreter supports a limited subset. Review unscored outputs separately. |

This portable edition includes selected WSP libraries and a new connection finder. Hardware-specific launchers, account integrations and unrelated local projects stay outside the archive. See **METHODS.md** for the Dory evidence, limits and evaluation rules.



