# Individual connection repair

## Start on a CPU

Install the dependencies as described in README.md. Then run these commands in the extracted NeuronWorkshop directory.

```sh
python workshop.py verify
python workshop.py test
python workshop.py anchor my-anchor-01
python evidence/retention.py
```

The CPU example gives one row two jobs. The original weights pass three cases. The proposed row passes four, but displaces a previous success. A gradual correction of one incoming connection recovers all five. Inspect report.json. proposal.safetensors contains the original experimental edit. selected.safetensors is written only after the corrected state passes the union of both sets of successes. The experiment restores the starting network.

Use a new directory for each run. The example is synthetic. The separate retention command recounts the recorded Dory trials with standard Python.

## Try your own gate

1. Record one wrong decision, its correct parent answer and the alternative that won. Save a reproducible set of earlier successes, including newly gained ones. Separate entire groups such as speakers or images before fitting.
2. Use a copied model in evaluation mode. Stage a proposed gate weight edit through Surgery. Use record_inputs during the proposed edit to capture the projection input immediately before the implicated layer. For a sequence, select the token that produces the disputed prediction. Preserve the layer visit if the network is recurrent.
3. Collect other activation rows at the same layer and in the same coordinate system. Use text, audio, vision or other tasks whose behavior matters. The solver has no input-type switch. An activation that is active in multiple tasks can affect all of them.
4. Provide a deterministic function returning one Python boolean per stable case ID. Each case must mean the same thing for every trial. Use full function checks or meaning-aware rubrics if several answers are valid.

```python
from neuronkit.graft import Surgery
from neuronkit.individual import individual

model.eval()
proposal = Surgery(model).stage("block.gate.weight", 0, row_ids, proposed_rows)
candidate, log = individual(
    proposal, grade,
    tensor="block.gate.weight", rows=list(row_ids),
    query=failed_input, protected=other_inputs,
    feature_limits=(16, 128, None), ridge=0.1,
    steps=(1/512, 1/256, 1/128, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1.0),
    budget=256, folder="anchor-trial-01"
)
if candidate is not None:
    with candidate.trial() as temporary:
        print(grade_unseen(temporary))
```

Row IDs are absolute row numbers in the model, supplied as Python integers. The query is a vector of width D and other_inputs is N by D. Both are floating tensors on the same device. A feature limit cannot exceed D. Candidate tensors use the original storage precision. The example assumes a plain bias-free Linear. The method also needs the correct coordinate system if upstream rotations or gains are fused into the weight.

**Reading the result.** The search starts from the same proposal for each row and feature budget. It stops a branch when a passing case is lost. It returns the best complete option it found by total successes, then less activation drift, then smaller weight change. The limit applies to exploratory measurements. Read exhausted, history, selected and rollback. An empty selection means this search found no complete repair. A successful search still needs an independent test.

## Protect other paths

Calling `anchor_direction(query, protected)` from neuronkit.anchor gives an input direction with unit response on the failing activation. The solver minimizes squared response on protected rows plus a ridge penalty. For a limited feature budget it ranks coordinates by query power relative to protected power. If a sufficiently strong coordinate subspace is exactly silent across the controls, the implementation uses that subspace directly. Zero activity on sampled data does not imply silence elsewhere.

`rewire_row(old, proposed, query, direction, fraction)` moves the proposed response partway toward the response the original row would have on the same input. It returns a new row and a report of the actual change after rounding. A fraction is a share of the old-to-proposed drive difference. It is not a percentage of model parameters. `replace_connection` creates a new cumulative Surgery proposal without mutating the prior one.

## Repair interacting inputs

For multiple failures, place one activation per row in Q. Put protected examples into X. Put the most fragile previously correct states into P. The method uses the inverse of the regularized second moment of X to build D so that Q times D is approximately the identity and P times D is approximately zero. These equalities hold at captured inputs before storage rounding. Every downstream outcome must still be checked.

```python
from neuronkit.margin import disjoint_directions, margins, certify
from neuronkit.anchor import rewire_row, replace_connection

D, fit = disjoint_directions(Q, X, pins=P, ridge=0.08)
row, effect = rewire_row(original_row, proposed_row, Q[i], D[:, i], 0.0625)
next_plan = replace_connection(proposal, tensor_name, row_id, row)
```

The queries and pins must be compatible. If they are dependent, select distinct directions or re-evaluate the relevant upstream layer. An overconstrained solve stops. Avoid silently deleting hard cases. A width D fit constructs a D by D matrix and performs a Cholesky solve. Try a smaller feature budget in the single-row tool when memory is tight.

## Check numerical stability

Use `margins(logits, expected)` to measure the expected token's logit minus the best competing logit. The shape is cases by vocabulary. For each deployment batch size or precision, collect the same case IDs in a dictionary. A negative margin means the expected token lost. A tiny positive margin is fragile.

```python
runs = {"single": {"p1": 0.04}, "batch-32": {"p1": 0.72}}
print(certify(runs, minimum=0.2))
```

This example fails because of the single-item run. The 0.2 threshold was an experimental choice on this host, not a universal confidence score. Keep repeated checks distinct. Verify both protected outcomes and margins with actual forward passes. The batch checks cover only the supplied cases.

For the separate gradual group editor, use WIRING.md. Its audit and replay commands expect a gradual journal. The individual tool writes a different report with trial-level drive values and a selected patch. Never stack cumulative patches on an already edited host.
