# Inside a turn · Lab guide

Start with [the recorded experiment](IMAGINATION.html). Select a panel and filter for regressions. A dot is the task label. Numbers are similarities between a measured internal signal and the four reference states. The largest score picks a corner. These grids illustrate a measurement. They never enter the model.

## Try it on CPU

From the extracted NeuronWorkshop directory, use an environment with the packages in `requirements.txt`. Keep the output directory name new.

```sh
python workshop.py verify
python workshop.py test
python workshop.py imagine my-first-forecast
python evidence/imagination.py
python evidence/precision.py
python evidence/grounding.py
```

`imagine` trains a small synthetic example with a known signal and distractors. Open `my-first-forecast/demo.json`. Compare `correct` with `removed`. A relevant swap should change the answer. An irrelevant swap should leave it alone. The example uses encoded vectors rather than natural language. The evidence scripts use only standard Python and recount saved decisions from separate Dory experiments. They cannot rerun the private network.

## Fit a new path

1. **Make paired trials.** `rotation.make_cases` returns a complete grid in each split. Reserve nouns, source material and descriptions. Duplicate only the question suffix. The shared prefix must tokenize identically with and without the question. Record the state at the last shared token. Verify a second time with no question in the input.
2. **Find anchors.** `forecast.visual_basis(views, rank)` expects position × texture × feature, with matched textures across positions. It returns codes, a map from codes into the sensory space and a training center. Use a small rank. Save the center with the map. Rank alone cannot show the model uses a signal.
3. **Fit the writer.** `forecast.forecast_rows(X, before, motion, after, trigger)` takes aligned training states and feature matrices. The trigger is a learned width × 1 direction selecting relevant hidden events. One option is to transpose the first output from `class_gate.class_gates` fitted on those events, with unrelated examples as negatives. The solver first learns present features and motion. It fits their gated products to later observations. It adds `2 * (present_rank + motion_rank + 1) ** 2` rows, capped by `max_rows`, by default 2,048. Reduce the rank first if memory is tight.
4. **Find a receiver.** For the same training prefixes, vary the supplied state across all balanced possibilities. Capture later states and call `interchange.fit_interchange(worlds, targets)`. Supply interventions × prompts × width and interventions × features. Center the targets across interventions. Increasing `centering` penalizes responding from prompt context alone. Test on unforced states. Keep all decisions about gain and placement on development data.
5. **Measure causes.** Compare original, unforced, erased, same-state and changed-state runs on identical inputs. Change one coordinate at a time. Compare the old and new positions on the recipient question. Count the correct answers that actually switched. Restore a later relay after cutting the earlier signal to test whether it can recover a lost answer.
6. **Try the other direction.** `grounding.rank_views` compares the predicted sensory contrast with a shuffled panel of actual features, and returns -1 for ties. `grounding.embed_views` maps an individual stimulus to the fixed coordinates. Try a second experiment with an equally strong but misaligned signal. Retrieval and substitution are diagnostic procedures.

```python
import torch
from neuronkit.forecast import forecast_rows, visual_basis
from neuronkit.interchange import fit_interchange

# Aligned training arrays, never derived from the held-out question.
codes, axes, center = visual_basis(views, rank=3)
G, U, W, initial_map = forecast_rows(
    X, codes[start_id], motion, codes[end_id], trigger
)
# Inspect the fitted rows before quantizing or mounting them.
z = (torch.nn.functional.silu(X @ G) * (X @ U)) @ W
receiver = fit_interchange(worlds, centered_targets, centering=2)
```

These examples assume floating-point tensors on one device. The first solve forms a width × width matrix. The final solve uses a row-count × row-count matrix in double precision. Inspect noise, off-task activity, scale and memory before expanding the basis. A failed Cholesky factorization calls for inspecting the input rank and increasing the ridge parameter on development data.

## Install and interrupt a trial

`tiles.tiled` targets the Dory-style bias-free gated MLP with per-channel multipliers, a shared L2 norm and a field named `mlp` on each layer. Inspect the architecture before adapting this to a different network. First check zero additions with the model in evaluation mode. The original and appended columns share a single denominator. Executing them as two tiles keeps the original projection sizes. Both participate on every token. This can cost extra kernel launches.

```python
from neuronkit.tiles import tiled
from neuronkit.interchange import exchange

model.eval()
# Shapes of gate, up, down, and two channel scale vectors
# [R,D], [R,D], [D,R], [R], [R]
with torch.no_grad(), tiled(model.model.layers, edits) as active:
    clean = model(**batch)
    projection = active[3].down_proj
    with exchange(projection, 0, positions) as record:
        repeat = model(**batch)
    donor = record["write"][donor_indices]
    with exchange(projection, 0, positions, replacement=donor):
        changed = model(**batch)
    with exchange(projection, 0, positions, remove=True):
        cut = model(**batch)
# Both hooks and the original layer objects are restored, including after exceptions.
```

Use `positions` as one zero-based token index per example, in a long tensor. Start at zero for a dedicated tile, or use the first added column in a joint projection. For repeated blocks specify `visit` and `expected` so the hook changes only the intended pass. The cut subtracts the outgoing column contribution after normalization. It leaves earlier computations intact. Recomputed contributions can differ in low precision, so repeat with the same state and with no hook. Avoid concurrent inference through a shared model during a trial.

`interchange.donors(rows, mode)` builds the one-turn grid of natural donors. Modes are `same`, `relevant` and `irrelevant`. For longer trajectories include every turn in the matching key. `causal.summarize` takes paired boards as in `evidence/imagination.json`. Each pair is two unrestricted next tokens encoded as L/R and T/B, with ? for other tokens. The paired selective count requires a correct full answer, an opposite word on the relevant swap, and a correct irrelevant control. The recorded two-turn swap operates at the first turn and scores the expected final axis after the second.

## Decide whether to keep a change

Use [the stability guide](STABILITY.md) for varying batch sizes and token orders. Compare an unchanged host, a wider silent control, the actual edit, and the tiled edit. Compare each case ID, including old mistakes. Keep the full checkpoint lineage and test unforced outputs. Never count a mere changed output as an improvement. Use independent problems and executable checks for wider claims. See [the study](STUDY-206.md) for the limits of this particular experiment.

## Check an apparently blocked second event

Start with experiment 09 in the viewer. Compare the first and second grid, then switch to 10 for the same prompts after the timing intervention. Experiments 11 through 13 show the earlier successes and the new wording checks. A larger timing score alone is insufficient. Read the actual answers below it.

For the paired gates returned by `forecast_rows`, the average of each positive and negative pair estimates the shared timing direction. `retime.decompose` checks whether that direction is consistent across pairs. Supply the gate weights in native output-row order, not the transposed mathematical design. `retime.retime` keeps the contrasts between the rows while replacing the common direction.

```python
from neuronkit.retime import decompose, retime
from neuronkit.class_gate import class_gates

old_direction, contrast = decompose(native_gate_rows)
direction, info = class_gates(
    event_states, event_mask, avoid=[(background, 0.9, 80.0)]
)
candidate = retime(native_gate_rows, direction)
```

Train an event mask using only event boundaries on the training split. Reserve unrelated text and sensory inputs as negative controls. Save a new checkpoint, recompute full decisions, and inspect failures at every signal. A gate that opens in the right place may transmit the wrong state. Hooks should be absent during normal scoring.

## Try to break a good score

`holdout.operation_folds(train, probe)` takes two long tensors. Each row specifies a complete operation such as a starting column, starting row and turn direction. Feed the same operation IDs for paraphrases and all repeated questions. Every fold returns its held-out key, the training indices that exclude it and the matching probe indices. Refit the predictor inside the fold. If an upstream component used labels for the held-out operation, identify the experiment as a partial holdout. Test intact language outputs separately from hidden-state readouts.

`causal.trace_failures` locates the first wrong decoded axis, including the change of axis between successive quarter turns. `causal.grouped_change` reports how much the gain varies across resampled groups of nouns or movement conditions. Signal similarity can be misleading, so compare the cuts and interventions too.

```sh
python evidence/diagnostics.py
python evidence/holdout.py
```

The first command recounts the prefix isolation and revised timing trials. The second checks the membership and outcomes of all eight missing-operation folds. For true reproduction keep your own model, feature caches, frozen selection record and input splits in addition to the portable decision log.
