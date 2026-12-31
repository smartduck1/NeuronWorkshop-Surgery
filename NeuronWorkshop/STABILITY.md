# Keep the same wins when the batch changes

[View the measurements](STABILITY.html) · [Research notes](STUDY-205.md) · [Return to the workshop](README.md)

A higher total can hide a lost answer. Start with a permanent integer ID for each case, an independent correctness check and an immutable copy of the original model. Use separate data to fit, select and test an edit. Keep the failed attempts in your research record.

## Run a small experiment

Extract the archive and run these commands from NeuronWorkshop.

```sh
python workshop.py verify
python evidence/stability.py
python -m pip install -r requirements.txt
python workshop.py stability first-run
python workshop.py test
```

The recount needs only standard Python. The CPU example creates `first-run/comparison.json` and refuses to reuse an existing directory. It fits a tiny gate, forecasts a constrained edit and reorders four runs of six synthetic decisions. Case 42 drops out even though case 97 improves. The example is separate from the recorded model experiments.

## Audit your own runs

Collect the model outputs before scoring. In this example the third row of input may appear anywhere in another run. The IDs keep the decisions paired.

```python
import numpy as np
np.savez("runs.npz",
    keys=[18, 34, 56], truth=[5, 1, 2], previous=[5, 1, 9],
    order=[[56, 18, 34], [18, 34, 56]],
    answers=[[2, 5, 1], [5, 8, 2]])
```

```sh
python workshop.py stability audit-01 --source runs.npz
```

Use signed int32 or int64. The first three arrays have one entry per reference case. Each row of `order` lists those same IDs in the order of one run. The corresponding row of `answers` contains predictions in that order. Missing, extra and duplicate IDs cause an error. Case 34 drops out once. Case 56 improves both times. The JSON contains row offsets and original IDs. For math or programs, score the complete answer with your own validator first and encode pass as 1, fail as 0 and truth as 1. Keep inconclusive answers separate. An exact string match can miss valid alternatives.

## Fit only the connections that need to change

```python
import torch
from neuronkit.envelope import gate_envelope
from neuronkit.isolate import isolate
from neuronkit.tangent import margin_step

X = torch.eye(4)
W = torch.zeros(2, 4)
edited, fit = gate_envelope(X, W, torch.tensor([0, 1, -1, -2]))
protected, report = isolate(edited, X[:3], X[:3] @ edited.T,
                            X[3:], clearance=40)
step, forecast = margin_step(torch.eye(3), torch.tensor([-.1, .5, 1.]),
                             target=.4, budget=.02)
print(fit, report, forecast)
```

* **Gate fit** uses one row per output class, one column per input feature. Concatenate hidden states for multiple batch sizes, repeating the class targets in matching order. Use a nonnegative class index to open one gate, −1 to approximate the old response, or −2 to close the entire edit. The optional anchor matrix penalizes movement in directions supported by those traces.
* **Isolation** takes states to preserve, their expected gate inputs, and a separate matrix of states where these connections should stay closed. It uses one matrix for all inputs. Include actual generated continuations and code syntax. Measure peak drive and answer quality again on separate data. A negative training peak alone can hide leakage elsewhere.
* **Margin forecast** expects one gradient row per decision in a common parameter order. Differentiate the correct score minus its strongest rival with respect to those parameters. For a sequence, start at the weakest correct token. A positive forecast can still miss after rounding, a rival switch or a nonlinear change. Apply several scaled copies to a scratch model, rerun it, and compute fresh gradients before the next step.
* **Sparsely adding rows** uses `neuronkit.class_gate.class_gates` with a boolean example-by-class mask. Supply an `avoid` list of triples containing hidden states, fit weight and required negative margin. To give difficult views more influence, repeat those rows in the fitting matrix with matching targets. Check that the host uses compatible projections, normalization and scale factors. Preserve both input branches and the matching output columns as a unit. See [the folding guide](FEEDBACK.md).
* **Paired reasoning** uses `neuronkit.thought.problems(seed, 28)` and `neuronkit.binding.scenes(seed, 40)`. Send only the premise and question, or only the continuation prompt. Keep truth, options and pair IDs with the evaluator. Compare an ordinary run against an intervention at each visit using `neuronkit.feedback.intervene`. Use `paired_effect(before, after, truth, pair_ids)` for a paired bootstrap in percentage points. A single changed answer is weak evidence. Look for repeated gains when restoring the path, few losses, and confirmation on new task families.

* **Mix individual rows** with `neuronkit.rowmix.row_mix(fallback, candidates, quiet, signals, targets)`. Supply a conservative matrix, a list of matrices with identical row meanings, a quiet control matrix, a stack of signal views shaped as views by cases by width, and a row index per case. It tries fractions of each candidate, discards rows that open too much on the quiet controls and maximizes the count of strong signals in every view. A tie favors the fallback. Check the combined matrix through the full model. The selection assumes compatible downstream weights and tests the gate drive only.

## Audit weak signals and alternative answers

Use `neuronkit.threshold.relative_gate(G, U, threshold=8., scale=2.5)` to try a common activation threshold against the partner of a gated feed-forward unit. Both matrices must already use the same effective scaling. When the partner is negative, the interpretation as a lower bound on a ratio fails. Inspect actual activations. The shipped example values are a research setting that still lost new answers.

Use `neuronkit.binding.paired_alignment(states, prototypes, labels)` to compare the difference between two hidden vectors with the corresponding difference between their prototypes. Rows 0 and 1 must share a premise, as must 2 and 3, and so on. Report all tested depths. A sign agreement says nothing about whether downstream computations needed that feature.

Use `neuronkit.meaning.direction_reference("the van's direction", {"van":"right","bike":"left"})` to resolve a short direction reply before checking correctness. Supply the stated relationships from the premise only. Responses that disagree internally, use an unknown possessive or remain ambiguous return no answer. This rule covers the short English direction test. It is unsuitable as a general language evaluator.

## Verify the proposed edit

Use the original model and identical inputs to establish a baseline. Cache inputs to the earliest affected layer only when everything upstream is unchanged. Replay the whole network after combining edits. Try original batches, other shapes, random order, incomplete tails and singleton cases. Test fresh material once the candidate is fixed. Note which tasks informed the fit. If the release fails, keep the earlier version active. Never load an untrusted model or run arbitrary generated code in the host interpreter.
