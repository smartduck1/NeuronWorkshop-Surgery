# Neuron Workshop field guide

Use this guide to run a reversible edit, test whether it helped, and find a broken connection. A CPU is enough for every example here. For measurements from the full research model, open the [results](START%20HERE.html) and [study](STUDY-207.md). The model, private traces and original media stay outside this kit.

## First run

Extract the entire archive to a fresh folder. Open `START HERE.html` to explore results without installing Python. Choose **All eight must pass** and then **Both · strict retention**. Compare the count of picture pairs with the count of individual answers. Open [Two answers, one connection](CONFLICT.html) to try a real conflict. The [blend explorer](BLEND.html) is a separate synthetic exercise.

From the extracted `NeuronWorkshop` directory, use 64-bit Python 3.10 or newer. The first three commands need only the standard library. Compare the ZIP digest to a trusted release record before running code. The internal manifest detects damage. Anyone who replaces the whole package could also replace its manifest.

```text
python workshop.py verify --strict
python evidence/frontier.py
python workshop.py tools "relay" --details --top 3
```

Run `--strict` before creating a virtual environment or experiments inside the kit. Later, use `verify` alone to check only the listed files. On Windows you can compare the archive with `Get-FileHash -Algorithm SHA256 .\NeuronWorkshop-207.zip`. On Linux use `sha256sum NeuronWorkshop-207.zip`.

Create an isolated environment. The following commands use PowerShell. The package installation needs network access unless packages are cached. All experiments run locally.

```powershell
python -m venv ..\nw-env
& ..\nw-env\Scripts\python.exe -m pip install -r requirements.txt
& ..\nw-env\Scripts\python.exe workshop.py test
& ..\nw-env\Scripts\python.exe workshop.py weave first-edit
```

On macOS or Linux run `python3 -m venv ../nw-env`, then `source ../nw-env/bin/activate` and `python -m pip install -r requirements.txt`. The rest of this guide uses `python` for that environment. Optional CPU acceleration uses Numba. A clean installation runs portable versions and skips tests for missing optional compilers.

## Choose an experiment

Use a fresh folder per experiment. An explicit resume or review command reopens existing work. Each command below has a bundled example and prints the location of its results.

| Goal | Run | Inspect |
|---|---|---|
| Keep all previous wins while combining edits | `python workshop.py weave columns-1` | The chosen columns, the independent replay and the test split in `report.json` |
| See why a strength search failed | `python workshop.py conflict conflict-1` | The conflicting requirements and omission witnesses, then the measured changed direction |
| Swap just one route | `python workshop.py relay route-1` | Joint, ordinary and direct path transfers with same-category controls |
| Fit a linear readout | `python workshop.py teach lesson-1` | Held-out gains, lost cases and repeated responses |
| Find a useful strength | `python workshop.py strength dose-1` | Acceptable intervals and the full selected replay |
| Combine entire proposals | `python workshop.py merge mix-1` | Which mixture cleared the constraints and which export was withheld |
| Add hidden neurons | `python workshop.py implant cells-1 --sweep 1000000` | Calibration selection, actual activations and physical replay |
| Compare an earlier connection against local gate changes | `python workshop.py connect link-1` | Activations and false openings. Task accuracy needs a separate check |
| Test a numerical circuit | `python workshop.py circuit count-1 --expression "(37+58)*4"` | The result 380, signal exchanges, disabled control and restored counter |
| Find where a loss began | `python workshop.py gradual branch-1` | Checkpoints and per-case transitions |
| Examine internal visual prediction | `python workshop.py imagine turn-1` | Forecast before a question, intervention and answer |

The arithmetic demo uses a deliberately engineered circuit in a small fitted digit model. It accepts unsigned inputs of one to three digits for addition, subtraction, multiplication and a parenthesized sum or difference times a third input. It measures unrestricted generated symbols in its own vocabulary. It does not measure general mathematical reasoning.

## Stop and resume safely

```text
python workshop.py session long-1 --max-new 1
python workshop.py session long-1 --resume --seconds 60
python workshop.py session long-1 --resume
```

The first command commits one step and exits. The second resumes the fit and test pairs. The third should reuse completed work. No background service stays running. The time budget controls admission to the next step. A running step finishes under its own control. Leave time for cleanup, and split long model jobs into recoverable batches.

For your own teacher, use `neuronkit.run_window.Step` and `advance` with a `Campaign`. Give the run a stable identity containing model and tokenizer hashes, data split, decoder settings, precision, evaluation code, seeds and batch order. `consume=True` gives a step the last receipt. Verify artifacts by digest before loading them. A successful cache hit is a replay of evidence, never an extra independent trial.

Use `python workshop.py teach lesson-1 --resume` to reopen an identical lesson. A changed input or rubric belongs in a new folder. Keep calibration caches private because they can contain features and scores. Close a trial before switching branches. For an existing Live Surgery workflow, `LiveChain.journal` and `WeightVersionTree.sparse` open the sparse weight history. See [the checkpoint walkthrough](WIRING.md) and the [tool library](TOOLBOX.html#history_index).

## Inspect stored neurons

```text
python workshop.py density model.safetensors --out stored.json
python workshop.py density new-folder --previous old-folder --site model.layers.34.mlp --require-growth --out extension.json
```

Use your own file or a directory of non-overlapping safetensors shards. Names are examples. Start without `--site` to discover recognized layers. Repeat `--site` to include several. Unprefixed keys appear as `<root>`. The reader recognizes separate `gate_proj.weight`, `up_proj.weight` and `down_proj.weight`, also `gate/up/down` or `g/u/d`. Optional scale pairs are `suv_gate/suv_up` or `sg/su`. It does not unpack fused or quantized matrices.

- A connected channel needs nonzero incoming gate and up rows, a nonzero outgoing column, and nonzero scales if present. Other entries can still be zero.
- `--require-growth` checks that every selected site retains its earlier bytes and adds at least one channel, with every added channel connected. A deliberate change to earlier rows falls outside that check.
- Use `channel_report.Activity` on actual forwards to distinguish an existing connection from a firing one. Use `relay_swap` and full-model behavior to test what the firing controls. A finite sample cannot prove a channel never fires.

## Bring a readout

The following script creates a valid synthetic panel using the same format as private readouts. Save it as `make_panel.py` alongside `workshop.py`. Use fresh filenames. The same group, duplicate feature vectors and near-duplicate observations belong in a single split.

```python
import numpy as np
from neuronkit.lesson import sample

p = sample()
keys = ("weight", "states", "accepted", "split", "group")
data = {k: getattr(p, k).contiguous().cpu().numpy() for k in keys}
with open("panel.npz", "xb") as out:
    np.savez(out, **data)
```

```text
python make_panel.py
python workshop.py teach private-1 --source panel.npz
```

For a real linear classifier, replace `sample()` with aligned captures. Let N be the number of decisions, D the input width and C the number of classes. Use dense, C-contiguous NumPy arrays without pickles. All matrix values must be finite and all arrays must use the documented keys only. Rows of `states` are actual inputs to the readout. The linear demos use scores `states @ weight.T` without a bias. Handle bias explicitly, for example by adding a constant input and its weight column. Protect that column if it must stay fixed.

| Key | Shape and dtype | Meaning |
|---|---|---|
| `weight` | C × D, float32 or float64 | Existing readout |
| `states` | N × D, same dtype | One independent decision per row |
| `accepted` | N × C, Boolean | Every allowed token or label, at least one accepted and one rejected per row |
| `split` | N, int64 | 0 fit, 1 development, 2 final test. Include all three |
| `group` | N, int64 | Shared problem, scene or speaker identity to prevent leakage |

Use `--source file.npz` for the following variants. For readout proposals supply absolute weights, including the unchanged portions. Do not supply differences.

| Command | Changes to the panel |
|---|---|
| `strength` | Add `proposed` of shape C × D |
| `merge` | Add `candidates` of shape alternatives × C × D |
| `weave` | Add `options` of shape alternatives × C × D. Each column may choose its own option. Base is automatically level zero. The CPU demonstration accepts at most 512 columns |
| `implant` | Replace `weight` with `read` of shape D × C. Add `gate` and `up` of shape H × D, `down` of shape D × H, `rate` of length D and Boolean `active` of length N. Use float32 and include target and quiet cases in each split. This is the unit-normalized MLP used in the demo |
| `connect` | Use only `states`, `source` of shape N × earlier width, `gate` of shape H × D, Boolean `wanted` of length N, `group` and `split`. Use float32 |
| `relay` | Use only `states`, `weight`, `columns` of length K, `direct` of shape C × K, `target` and `stratum` of length N. All indices are zero-based int64. The tested score is `states @ weight.T + states[:, columns] @ direct.T` |

For `implant --sweep`, save the receipt printed by the original trial independently. A successful run may export `bank.safetensors`. Try `python workshop.py arc cells-1/paths --receipt YOUR_SAVED_DIGEST --steps 1000000` to review calibration without repeating the model. The sweep covers a normalized interval, scaled to an actual multiplier by the saved maximum. A changed setting still needs a physical replay.

## Trace a wrong answer

1. Give one problem a stable ID. Compare free outputs under matching context, tokenizer, precision and stop rules. For code, run tests in your own isolated evaluator. For mathematics compare the value and the requested format separately. For other tasks record accepted alternatives in advance. Keep unresolved outputs visible.
2. Find the first changed token with `wsp_chaintrace` or `margin_trace`. Follow its activations with `cascade`, `visits` and `relay_audit.trail`. A matching early mistake narrows the search. It does not prove cause.
3. Use an independently specified signal readout. In `relay_audit.design`, group the controls by nuisance condition, such as prompt form. Use one observation per independent scene per stratum. Each category needs at least two examples and cannot exceed half of a stratum. No correct answers enter partner selection.
4. Test the unmodified model, a self-copy, a different signal with the same category and a signal from another category. Compare the donor's measured signal with the donor's actual answer. Check that a changed output followed the intended direction. A large change rate under the same-category control is a warning.
5. On a model with direct readers, try the two paths separately. The example below records one token per row. Supply your evaluation-mode module, a fixed ordered batch and a no-argument `run_batch` that resets all caches each time. `columns` and `positions` are CPU int64 vectors. `read_signal` maps measured rows to an independently defined category.

```python
import torch
from neuronkit import relay_swap, relay_audit

with torch.no_grad():
    with relay_swap.split_input(site, columns, positions) as capture:
        original = run_batch().detach().cpu().clone()
    raw = capture["signal"]
    signal = read_signal(raw)
    partners = relay_audit.design(signal, stratum, seed=91)

    def observe(donor):
        with relay_swap.split_input(site, columns, positions,
                expected=raw, readers=donor, native=donor):
            return run_batch().detach().cpu().clone()

    self_copy = observe(raw)
    assert torch.equal(original, self_copy)
    result = relay_audit.transfer(signal, stratum, partners,
        original.argmax(-1), self_copy.argmax(-1),
        observe(raw[partners.sham]).argmax(-1),
        observe(raw[partners.cross]).argmax(-1))
```

Use `readers=donor, native=None` to change only pre-existing local input readers and `readers=None, native=donor` to change only the ordinary module. These calls require eager inference with the input tensor in the first positional argument. The other local pre-hooks must be observers. Global hooks, unrelated branches, compiler fusion and repeated calls require separate analysis. The receipt checks the original activation bytes and expected visit count. Wrap a temporary surgery in `campaign.restored(model)` to detect parameter, buffer or hook drift. That guard checks restoration. Your edit context must implement the undo.

For crossed speech and vision tests, `switch_grid.verify_inputs` checks which features can change along each edge. `switch_grid.review` checks both the response pattern and the correct identities. A system that consistently flips between two wrong names can pass the pattern check.

## Check a disputed loss

Start with `neuronkit.request_pairs.make(seed, count=12, exclude=previous_pairs)`. Supply an integer seed and a list of operand pairs. Save the ordered list and the digest from `request_pairs.seal(rows)` before generation. Give the model only each row's `question`. Split by wording family for new studies. Repeating the same template with new numbers tests a narrower kind of transfer.

Use `LiveChain.check_response_contracts` after generation. Inputs are three parallel lists. Each rubric is a pair of contract name and expected value. Each response is a pair of text and finish reason, which must be `stop`, `length` or `error`. The result for `all` is a three by three table. Earlier grades define the rows, later grades define the columns. The index order is unresolved, wrong, correct. A correct alternate spelling stays correct. A missing stop stays unresolved. Use only a contract that matches the request. For example, `object` permits a single JSON key with a numeric value or integer string.

```python
import torch
from neuronkit.conduit import Permission
from wsp_tools.wsp_live_surgery import LiveChain

labels = [("integer", 12), ("yes_no", False), ("fraction", 5)]
earlier = [("12", "stop"), ("No", "stop"), ("5/1", "stop")]
later = [("+12", "stop"), ("Yes", "stop"), ("10/2", "stop")]
score = LiveChain.check_response_contracts(labels, earlier, later)
assert score["all"]["transitions"][2] == [0, 1, 2]

states = torch.tensor([[1.,1.], [1.,-1.], [-1.,1.], [-1.,-1.]])
compatible = states > 0
plan = LiveChain.fit_deference(states, compatible, states[:1])
original = Permission(torch.tensor([1.,0.]), -2., -1.)
gate = plan.bind(original)
assert torch.equal(gate(states[None]).flatten(), torch.tensor([1.,0.,0.,0.]))
print(plan.report)
```

In a real trial, the columns of `compatible` describe separate reasons for allowing a route. Use development records only. A protected state keeps full allowance because the fitted edge sits below the weakest measured protected signal. The original controller may still be quiet. The bound applies to those calibration states. Inspect `plan.report` for remaining risks, test separate wording and repeat generation. Supply the new gate as a `Route` controller for an isolated trial. Keep the original object for rollback.

When a loss survives a quiet route, compare two full versions. Use `neuronkit.visits.trace` with named modules, an evaluation runner, token IDs, row and prefix length to collect a record per version. Save only the prefix used for the changed token. Start a clean forward for every trial. In the older model run `LiveChain.sweep_boundary(sites, run, ids, row, older, newer)`. In the later model supply its own modules and runner and reverse the record arguments. The runner returns scores shaped like batch by vocabulary. `LiveChain.pair_boundaries` checks that both sweeps used the same records and events. A reciprocal exchange flips both decisions. A third answer, a tie or one-way movement deserves separate inspection. A failed self-copy invalidates the sweep. See `tests/test_boundary_sweep.py` for a full recurrent example.

## Compare reordered runs

Give each question a stable ID. A digest of the exact input, context and scoring rule works well. Reuse it across both checkpoints and every layout. Put the output in `neuronkit.repeat_outcomes.Answer(text, grade, active)`, where a grade is `True`, `False` or `None` for unresolved. The optional `active` flag records whether the path transmitted a signal. An interrupted response stays unresolved.

Pass `LiveChain.compare_runs([old1, old2], [new1, new2])` two lists of dictionaries mapping IDs to these objects. The dictionaries can arrive in any order. Every run must contain exactly the same IDs. Supply the same batch sizes and decoding seeds on both sides when possible. Call `summary()` on the result. It reports the pass, fail and unresolved patterns along with risks to any earlier win. A correct rewrite is counted separately. A risk can be a definite failure or a missing grade. Iterate over `failures()` to recover the ID, first affected trial, grade and signal. Use these to locate a prefix for the boundary sweep. Include independent checks on each side before calling a result repeatable.

## Protect a recurrent path

1. Measure the same layer before and after changing the task in pairs of examples. Store compatible and incompatible states in two matching matrices. Keep a third matrix of earlier successes. `LiveChain.fit_veto(positive, negative, groups, protected)` takes these matrices and an int64 family label per pair. It fits a separate direction for each distinguishable opposing family. A request at inference needs only its hidden state. The learned constraint can only lower the controller's permission.
2. Inspect `plan.report` for accepted and skipped families, measured clearances and the number of rejected examples. The fit raises if none separate. Use `plan.bind(original)` to wrap an existing controller. Recheck in the original precision and batch shapes. The measured guarantee applies to stored states. A different upstream connection can change them.
3. To modulate a repeated projection, use `LiveChain.connect_recurrent(root, source, slots, schedule, gain, floor=1.0)` as a context manager. Set all modules to evaluation mode. Use one source visit per root call. Pass a vector of int64 channel indices, a fitted `neuronkit.synapse.Gain` and the ordered sequence of `Target(module, start, width)` objects. Include each repeated visit separately. Use `before=True` to read the source input. All rows and token positions must correspond.
4. First verify the identity control at a floor of one. Then try a smaller positive floor. It limits attenuation of the selected activations. Tiny values can still round away. Stored weights stay intact. Retest all earlier wins and unrelated tasks with fresh caches. Exit the context and check the original state again. `tests/test_recurrent_gain.py` includes an exception and a repeated visit. `tests/test_paired_veto.py` includes two opposing reasons to inhibit the same connection.

### A blind direction in an energy measurement

A low-rank sensor can miss an active vector that falls into its null space. Use `LiveChain.reinforce_energy(gain, live, quiet, contraction=2)` only when **all** sufficiently energetic directions should be admitted. The result retains the old rows and adds projections on weak directions. Use `result.gain` with the recurrent connection. Inspect `result.report` for the new row count and the minimum source norm the measurement should cover. The contraction parameter allows the weakest live vector to shrink by this factor.

The fit fails if a measured quiet vector starts to pass. Test independent quiet states, actual host precision and rare inputs. A genuinely silent source has no direction to recover. When the source represents several kinds of content, prefer a discriminating model over an energy test. See `tests/test_energy_guard.py` for rotated inputs, quiet-state rejection and a full-rank identity control.

## Choose a joint edit

`weave` measures combinations of columns that can jointly affect each fixed readout case. `scope_grid.plan` covers all local assignments, then `choice_graph` solves the shared discrete problem. `floor_search` protects pass flags before optimizing the worst score. Exactness depends on correct dependencies. An unobserved connection can become active after a change, especially after rounding. Include normalization, every recurrent visit and downstream consumers. Test extra mixtures on the full host. For densely coupled problems a complete search may exceed the configured budget.

For `conflict --source` use exactly `dependencies` (Boolean cases × variables), `settings` (int64 runs × variables) and `passed` (Boolean runs × cases). Generate settings with `scope_grid.plan(dependencies, levels).settings` and evaluate them in that order. Keep repeated local settings. Each row of the dependency table is one requirement. An irreducible conflict is one subset in which every member is necessary. It need not be the smallest such subset. If no strength clears the guards, add a measured alternative direction and test again.

For coordinates rather than whole columns, search the [tool library](TOOLBOX.html#cellscan) for `cellscan`, `needle_index`, `joint_factors`, `guarded_mix` and `merged_cut`. Derivatives and cached suffixes prioritize experiments. Hidden-state reuse requires the same inputs, ordering, prefix weights, precision and cache policy. A model-wide claim needs complete forwards.

## Live Surgery and timing

The standalone package exposes `wsp_tools.wsp_live_surgery.LiveChain`. Its static methods can be called without creating a chain. For example, `LiveChain.inspect_checkpoint("weights.safetensors")` reads stored channels and `LiveChain.explain_conflict(schedule, passed)` diagnoses a failed schedule. The installed host also exposes the 207 tools through `wsp_frontier.py`. Use the standalone folder in a fresh interpreter if an older `wsp_tools` package is already imported.

For many independent directions with one common protection set, build one `ProtectedMetric`. Each row in `queries` is solved separately. Use `coupled` if multiple targets must hold simultaneously.

```python
import torch
from neuronkit.protect import ProtectedMetric

rng = torch.Generator().manual_seed(114)
protected = torch.randn(32, 512, generator=rng)
queries = torch.randn(16, 512, generator=rng)
metric = ProtectedMetric(protected)
result = metric.anchors(queries)
print(result.report())
```

Run a short comparison from the extracted directory. The first two timing commands use synthetic data on this installed version. Point the first command at a separate 206 extraction in place of `.` for a version comparison. Choose new output names. The 13-column exhaustive run is much longer than the seven-column example.

```text
python benchmarks/anchors.py . serial-1 serial --repeats 3
python benchmarks/anchors.py . packed-1 packed --repeats 3
python benchmarks/check_anchors.py serial-1 packed-1 check-1.json
python benchmarks/weave.py --columns 7 --repeats 3 --out search-1.json
```

Read `speed` for the median comparison including setup and `conservative` for the fastest reference divided by the slowest candidate. Inspect the singular-value reference error before interpreting speed. Use your real widths, data and thread count. A gain in one search or projection need not carry through to generation.

## What to keep

Keep original bytes, a sparse change record, data identities, trial order, results and the first failing case. Test a fresh reload. A parent success lost in one repeat deserves review even if other cases improve. A different correct answer is allowed by a suitable rubric. Use [the study](STUDY-207.md) for measured gains, failures, and the limits of the evidence. The [tool library](TOOLBOX.html) links functions, arguments, Live Surgery methods, source files and tests.
