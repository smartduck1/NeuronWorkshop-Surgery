# Follow one connection across two passes

Start in the extracted NeuronWorkshop folder. Install the packages in `requirements.txt` once. Use a fresh output directory for each run.

```sh
python workshop.py verify
python workshop.py test
python workshop.py feedback visit-01
python evidence/feedback.py
```

The feedback command trains a small CPU network from scratch. It sees two noisy symbol vectors and a selection cue. Each pair reverses only the cue. Three blocks execute twice with shared parameters. The report in `visit-01/feedback.json` compares four interventions, lists gains and losses by index, and measures the change entering the second pass. A harmful interference, an improvement after a cut, and a harmless change are all possible. The last command recounts the separate full-size experiment from stored decisions. It performs no inference.

## Add a shared representation to an ordinary SwiGLU block

```python
import torch
from neuronkit.fold import fold_swiglu
from neuronkit.feedback import intervene, paired_changes

# block is your eval-mode SwiGLU. Learn these four factors on training data only.
new, edge = fold_swiglu(block.eval(), gate_rows, up_rows, factors, axes, gain=0.2)
with torch.no_grad():
    normal = new(new(x))
    with intervene({"cell": edge}, 2, targets=[("cell", 0)], action="cut") as trace:
        edited = new(new(x))
    print(trace["cell", 1].shape)
    print(paired_changes(head(normal).argmax(-1), head(edited).argmax(-1), truth))
```

Use one batch of two-dimensional inputs and a head that returns one score vector per example. The block needs bias-free gate_proj, up_proj and down_proj linear layers with no ties. The operation copies the block and freezes the three enlarged matrices. The two row matrices are [new cells, input width]. The factors are [new cells, code width] and the axes are [code width, output width]. The product is folded into down_proj. Install the new block once wherever the shared block is called. Preserve your original model and record architecture changes before saving. Check the full forward result against the unfused computation. Models with per-cell scales, fixed hidden sizes, normalization across cells, quantization or custom tensor parallelism need a matching implementation. The full-scale study includes Dory-specific scale and normalization handling.

## Test a direction

* An Edge describes the new suffix of a linear projection. Its factors must reproduce the installed columns at storage precision. Use matching device and float32 factors. Set the model to evaluation mode.
* Wrap a single pass through the model in `torch.no_grad()` and `intervene`. Keys identify the site and zero-based visit. Records are taken before that intervention. Without targets the pass is observation only. Pass `targets=[("cell", 0)], action="swap", columns=[1, 2]` to exchange only two components across adjacent batch members. Pair related examples and change one input variable. An arbitrary shuffle tests a different hypothesis.
* Interventions change the contribution after the input to the projection has been normalized. They leave upstream normalization in place. Full cuts subtract the installed columns. Partial cuts use the unrounded factors, so check a no-op or identical-pair control before interpreting small effects. Hooks are diagnostic and removed on exit. Run in one process without concurrent inference on the same module.
* Compare the unaltered, interrupted and restored model. A changed state alone says little about usefulness. Report previously correct answers lost, new correct answers and both halves of paired questions. A gain from a cut can reveal interference.

## Recover older capabilities

Use `neuronkit.retain.protect(truth, old, new)` for the union of earlier successes. Inputs must be aligned case by case. Replays used in repairs become calibration data. Reserve an additional split before proceeding.

```python
from neuronkit.retain import protect, drive_step, fold_repair
from neuronkit.margin import margins
from neuronkit.graft import Surgery
keep = protect(truth, old_predictions, new_predictions)
margin = margins(logits, truth)
weak = keep & (margin < 0.42)
if weak.any():
    shift = drive_step(score_weak, truth[weak], width=len(row_ids))
    update, report = fold_repair(hidden_inputs, keep, margin, shift)
    rows = layer.weight.detach()[row_ids]
    trial = Surgery(model).stage(weight_name, 0, row_ids, rows + update.to(rows))
    with trial.trial():
        evaluate_all_panels(model)
```

Supply your own differentiable function `score_weak(delta)`. It adds the proposed change to the selected cell drives in weak examples and returns one full logit vector per example. Keep the exact example order. This local solver assumes independent batch elements. A closed gate or a zero gradient can make a repair infeasible. Inspect the drive, gradient and final margin. The fold minimizes interference on background activations and holds nearby successes fixed in the linear approximation. It can fail on contradictory constraints. Check the actual rounded weights, repeated full passes, untrained data, language behavior and rollback. See [the research notes](STUDY-204.md) for measured failures.

## Try class-specific corrections when the gate is already closed

```python
from neuronkit.class_gate import class_gates
positive = weak[:, None] & (truth[:, None] == class_ids[None, :])
gates, audit = class_gates(hidden_inputs, positive,
    avoid=[(other_tasks, 0.58, 42.), (ordinary_text, 0.68, 105.)])
print(audit)
```

Use class IDs from the training split only. Each row of the Boolean matrix identifies at most one weak target. Other cases provide negative examples. Each extra tuple supplies negative activations, a relative weight and a margin. The function returns gate rows and counts of sign and margin failures. Inspect both. Reserve new inputs for generalization tests. A perfectly separated fit on the old panel can still corrupt text generation. The gates alone do not supply the other matrices or train the output direction. Fit those on the actual downstream layers, then use a reversible model copy. The Dory experiment tracked the effect of this change separately from its recurrent edits.
