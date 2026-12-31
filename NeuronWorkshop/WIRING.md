# Gradual wiring and gate repair

## Try it in five minutes

From the extracted NeuronWorkshop directory, use an environment with the packages in requirements.txt. Each command that writes a directory needs a fresh name.

```sh
python workshop.py verify
python workshop.py test
python workshop.py gradual steps-01
python workshop.py audit steps-01 --case "shared negative"
python workshop.py repair examples/repair.npz repair-01
```

The gradual demo uses a four-cell ReLU network on six synthetic inputs. Two cells share a margin on a negative example. At 75% gain their joint change flips that example. The two half trials reveal the interaction. The accepted steps keep it correct. Inspect the proposed fractions in steps-01/report.json. An incomplete run is useful evidence.

The repair demo uses a different fixture with three gate rows and separate evaluation matrices. Its signal and guard directions are deliberately easy to separate. A proposal can clear these local checks and still fail inside a full network.

## Stage a real PyTorch edit

Start with a copy in eval mode. Use an isolated process, fixed examples, deterministic decoding and no optimizer. This example assumes an unbiased gated MLP named block with up, gate and down Linear modules. Substitute the names, IDs, proposed weights, inputs and labels from your own network. Work in native parameter coordinates.

```python
from neuronkit.graft import Surgery
from neuronkit.gradual import gradual

net.eval()
p = Surgery(net)
p.stage("block.gate.weight", 0, ids, new_gate_rows)
p.stage("block.up.weight",   0, ids, new_up_rows)
p.stage("block.down.weight", 1, ids, new_down_columns)
labels = [f"cell-{i}" for i in ids]
tie = {e.name: labels for e in p.edits}

def measure(model):
    predicted = model(x).argmax(-1)
    return dict(zip(case_ids, predicted.eq(y).tolist(), strict=True))

candidate, report = gradual(
    p, measure, tie=tie, group_size=4,
    steps=(1/128, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 3/4, 1.0),
    budget=128, pair_budget=6, retry_rounds=2, folder="wiring-01"
)
if candidate is not None:
    with candidate.trial() as temporary:
        print(measure(temporary))
```

- **Group identity** comes from the labels in each tensor's edit order. Repeat one label for all rows of a shared gate to keep the whole bank together. Give rows distinct labels when you want to isolate individual connections. Use the same label across tensors to move a neuron's up row, gate row and down column as a unit. Include only the tensors you want to change. The Dory experiment changed gate rows alone.
- **Explicit groups** override group_size. For example, with four distinct labels use `groups=[labels[:2], labels[2:]]`. The groups must partition the distinct labels. Automatic groups follow edit order. They have no inherent anatomical meaning.
- **Grading** requires a fixed nonempty dictionary with unique case IDs and Python booleans. A case can mean a correct function, a preserved valid behavior, or an accuracy check. Use executable tests or semantic rubrics where several outputs are acceptable. Give repeats separate IDs. Reject an incomplete evaluation outside the callback. Do not silently count ungraded cases as passes.
- **Acceptance** compares each trial to the last accepted vector. Earlier gains become protected. One lost case rejects the step even if the total rises. A failed group is bisected. Both halves are probed against the same parent, then retried in sequence. A joint-only loss can indicate an interaction. A failing singleton is evidence about that connection in the tested context.
- **Recovery** tries pairs of stalled units within pair_budget. After peers move, retry_rounds revisits incomplete groups without skipping a level. The search is greedy and order dependent. A local refusal leaves the last accepted fraction intact. Try another order on discovery data and reserve an untouched panel for the chosen edit.
- **Precision** uses interpolation from the original slices on every trial. The target storage dtype can round a small step back to the original weights. A nominal fraction need not change predictions. Full strength uses the exact target. If a model requires a different scale, handle it before proposing the edit.
- **Limits** include a fixed exploration budget, plus one baseline, a final candidate replay and a baseline rollback check. No new weights persist in memory after a trial. A failure during scoring can leave a partial journal. The staged example uses CPU PyTorch and has no cloud dependency.

## Find a regression later

Use `python workshop.py audit wiring-01 --case CASE_ID` for the first observed failure and its parent. Omit --case for all cases. The audit verifies the journal against the report, hashes the saved slices and replays the recorded score transitions. It cannot prove the original grading was correct. Preserve the full original checkpoint separately. A patch checks only its edited slices.

```python
from neuronkit.graft import Surgery
trial = Surgery.load(net, "wiring-01/step-0001.safetensors")
with trial.trial() as restored:
    print(measure(restored))
```

Accepted steps are cumulative patches against the original model. Load exactly one on the unchanged source. target.safetensors stores the intended edit. selected.safetensors stores the last accepted proposal, if any. Rejected attempts have no saved patch. Reconstruct them with `interpolate(p, strengths, tie=tie)` from the parent strengths plus the trial's group and level. Keep the run directory private if your model or case IDs are private.

## Trace a test that did not exist when you made the edit

Use a new callback with the same dictionary format. Check the new cases on the original weights and on every accepted checkpoint. The returned timeline records the first loss, recoveries and losses that persist through the final step. For example, a case can first fail at step 3 and return at step 6. The original run remains unchanged.

```python
from neuronkit.replay import replay_steps
result = replay_steps(net.eval(), "wiring-01", new_measure, output="followup.json")
print(result["first_loss"], result["net_lost"])
```

Compare the offending step and its recorded parent. To isolate one connection, move just that row forward, then restore just that row in the failing state. A result that depends on the surrounding weights is evidence for an interaction. Rechecking on new data matters because a case used to steer a repair cannot then serve as an independent test of that repair.

## Repair the incoming gate

`neuronkit.gate_repair.quiet_projection` projects the strongest violating input toward a negative gate margin. The inverse of a ridge-regularized signal covariance gives cheaper directions to move. It rechecks after storage rounding. The support_rows field records the constraining guard examples. This solver is designed for a SiLU gate whose large negative drives should be quiet. It does not model arbitrary nonlinear or biased gates.

The command `python workshop.py repair input.npz new-output` takes these float16 or float32 matrices, without object arrays or pickle.

| Key | Shape | Meaning |
|---|---|---|
| weight | rows × width | Proposed incoming gate rows, including any desired gain |
| signals | examples × width | Input states whose gate response should be retained |
| guards | examples × width | States whose gate should remain quiet |
| eval_signals | new examples × width | Separate signal checks |
| eval_guards | new examples × width | Separate guard checks |

Use the projection input immediately before the Linear. Use the same basis across the matrices. `record_inputs` in neuronkit.graft can capture rows for a bounded probe. Split by independent sources before capture. Evaluation rows never participate in fitting. Choose --margin and --tolerance in the scale of your preactivations. --ridge stabilizes the solve. --max-shift is a per-row relative RMS cap. --boundary weights near-threshold signals. --max-steps limits corrections per unique gate. Read report.json even for a rejected proposal. Inconsistent constraints can stop the solve before export.

```python
from neuronkit.repair import repair_plan
plan, local = repair_plan(
    net.eval(), "block.gate", ids, signals.cpu(), guards.cpu(),
    eval_signals.cpu(), eval_guards.cpu(), gain=1., margin=4.
)
if plan is not None:
    proposal, history = gradual(plan, measure, folder="recheck-01")
```

The strict wrapper rejects new signal sign flips, excessive relative shift and missed margins. Its local comparison uses the proposed gain as the reference. Compare against the original model again with the full test suite. The alternative refit_gate is a softer least-squares experiment. Its output has no acceptance check. compare_edits separates inherited, restored, new and changed-again predictions using three token streams. It never filters generated tokens.
