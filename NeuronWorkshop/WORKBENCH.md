# A complete edit, test and export

[Start](README.md) · [Tools](TOOLBOX.html) · [Installation](PORTABLE.md) · [Formats](FORMATS.md) · [Terminal reference](COMMANDS.md)

## Run without an existing model

Open Studio and select **Run example**. To follow the same underlying edit in a terminal, run these commands in the source directory with a fresh output location. The [installation guide](PORTABLE.md) gives the equivalent launchers for a CPU bundle or wheel.

```text
python workshop.py first-run ../FirstModel
python workshop.py check-model ../FirstModel/example.wsp.json --run
python workshop.py window ../FirstModel/example.wsp.json classifier --index 0 --count 8
python workshop.py history ../FirstModel/history --deep
```

Open `../FirstModel/summary.json`. Keep the value of `correction.revision`. Throughout this guide replace `REV` with this ID. Read its label and parent before editing. Commands accept `base` for the original weights and an unambiguous ID prefix of at least eight hexadecimal characters for a revision. Use the full ID when sharing or automating a study.

The experiment creates a fresh classifier, a rank-one correction and a deliberately destructive comparison branch. Both fix the same five mistakes. Only the correction preserves the other 91 on this panel. The example includes the model and data it generates, `runtime.json`, the complete grading outputs and a baked export. Try

```text
python workshop.py diff ../FirstModel/example.wsp.json ../FirstModel/history base REV
python workshop.py layer-map ../FirstModel/example.wsp.json ../FirstModel/history REV --against base
python workshop.py chain pinpoint --file ../FirstModel/negative-control-evaluation.json --id case-000 --history ../FirstModel/history --html ../case.html
```

Open `case.html` locally. Read the outcome on the earlier weights and the first observed change. Keep the same model input, grading policy, tokenizer, execution context and generation budget when comparing branches.

## Stage a change and keep the baseline

For another model first check [the format](FORMATS.md). Open a dedicated tensor history with `init MODEL HISTORY`. Keep your source and assets outside that history. The examples here use the previous lesson and can be run independently after `first-run`.

- **Weights → Layer map** compares occupancy, magnitudes, sign changes, rows and changed coordinates. Density and direction indicate where to inspect. They cannot establish that a change is useful.
- **Weights → Coordinates** shows a small window. Pick **Edit** for one position or **Forecast** to test different strengths. A whole-layer scan can be much larger than this window.
- **Live Surgery → Direct weights** supports `add`, `set`, `scale`, `blend`, `task`, `low_rank`, `rotate`, `channels`, `scatter`, `clamp` and `project_out`. Multiple edits in one recipe run in order on a shared accumulator for each tensor, then go through that tensor's writer.
- **Stage batch** creates independent siblings against the same selected parent. A single recipe combines edits. A list of recipes tests independent alternatives. To chain edits, stage again with the desired parent selected.

Here are two real independent branches and a storage rehearsal.

```text
python workshop.py stage-batch ../FirstModel/example.wsp.json ../FirstModel/history examples/batch.json
python workshop.py forecast ../FirstModel/example.wsp.json ../FirstModel/history base examples/forecast.json
python workshop.py forecast ../FirstModel/example.wsp.json ../FirstModel/history base examples/forecast.json --stage-index 3
```

The terminal batch input is a JSON list. Studio's **Stage batch** editor wraps that list in `{"recipes":[…]}`. Only complete revisions are published. After interruption, inspect history first. You may see a completed subset of a batch. Identical recipes are safe to retry against the same parent. A new stage is ungraded until it has evidence.

A recipe can look like [one of these entries](examples/batch.json).

```json
{
  "label": "Shift the second class",
  "edits": [
    {"op":"add","target":"classifier","slice":[1,2],"value":0.02}
  ],
  "limits":{"erased":0,"collateral":0,"max_abs":0.021}
}
```

Save this object as `../shift.json`. Run `python workshop.py stage ../FirstModel/example.wsp.json ../FirstModel/history ../shift.json --parent REV` to build on the correction. With no `--parent` the terminal starts from `base`. Indices are zero-based. Use one entry per axis. `null` selects the full axis and `[begin,end]` or `[begin,end,step]` selects a positive-step range with an exclusive end. Use `"broadcast":true` explicitly to broadcast a scalar where supported.

For a large array pass `{"file":"updates.npz","key":"right"}` instead of inline numbers. Referenced files are relative to the recipe directory. Keep input files unchanged. A staged revision stores the encoded difference, so a later bake can work without the recipe's original donor file. Keep donor provenance for research.

**Check the storage metrics.** `changed` counts stored values that moved. `intended` counts moves in the accumulator. `erased` counts intended moves that became unchanged after encoding. `collateral` counts values that moved outside the intended set. `max_rounding` compares encoding to the accumulator. Limits apply per edited tensor and can include `max_abs`, `max_rounding`, `changed`, `rms` and `relative_norm`. An all-erased tensor cannot count as a useful edit.

## Predict before running the model

**Storage forecast** takes a list of `target`, `index` and `delta` entries plus candidate strengths. Use [forecast.json](examples/forecast.json) as a template. At each strength add every scaled delta to its coordinate on the selected parent. Inspect the graph of requests and stored outputs. Choose another coordinate in the dropdown to see the effect on a neighbor. The reported smallest move is the smallest absolute strength that moved that coordinate **among the supplied trials**.

The forecast protects other values. In coupled encodings it tries the requested coordinates together on the real parent block. It counts identical numeric outcomes once, handles out-of-range requests separately and shows erased changes even if another coordinate survives. Stage a selected group only after reviewing the entire direction. Workshop checks the resulting change set against the forecast before it commits. A storage forecast alone says nothing about answers.

**Test strengths** accepts an ordered dense path with weights, optional biases, activations and transposes. Provide either a sparse direction or another checkpoint to move toward, then a validation panel. The path screen shares work across equivalent strengths and activation changes. It reruns ambiguous decisions and checks a proposed winner in the ordinary dense runner across the requested batch sizes and orders. Select **Replay every candidate independently** for a numerical audit. This shortcut only applies to the declared path. A full model may include other branches, recurrent paths, normalization, routing and preprocessing.

**Trace path** measures how changes propagate through declared linear operators. **Live preview** displays model outputs on inputs without the answer key. Both help choose experiments. Use independent tests with your actual runtime for decisions.

## Use your own inference program in Studio

Run a trusted program in its own environment from the local dashboard. Workshop starts the exact command supplied by the operator at launch. The browser sees a name and a fingerprint. A project, panel or browser request cannot register a new command. The default session has no external engines.

To try a complete round trip in the source folder, choose one command. The first needs Python 3.10+ and NumPy for Workshop. The second also needs Node. The worker scripts themselves use only their language’s standard library.

```text
python workshop.py studio ../WorkerLab --engine Reference --process python -I -S -B examples/standalone_worker.py
python workshop.py studio ../NodeLab --engine JavaScript --process node examples/runtime.mjs
```

For a bundled Windows copy use PowerShell at the bundle root. The separate process here uses the included interpreter.

```powershell
.\workshop.cmd studio --engine Reference --process .\Runtime\python.exe -I -S -B .\NeuronWorkshop\examples\standalone_worker.py
```

For a Linux bundle run this from its root.

```sh
./workshop.sh studio --engine Reference --process ./Runtime/bin/python3 -I -S -B ./NeuronWorkshop/examples/standalone_worker.py
```

Choose **Run example → Evidence → New test**. Select the button marked **Reference · session** or **JavaScript · session** and choose **Run tests**. Review the newly saved report. Choose **Finalize** and bake. In this example Workshop rechecks both the original built-in test and the independently run test for the correction. A missing or changed program stops replay. Restore the original launch environment to replay an old result. Test a replacement engine in a separate project before relying on it.

For your own model, change `load` and `infer` in a copy of [standalone_worker.py](examples/standalone_worker.py), or implement the [stdio protocol](FORMATS.md#program-contract) in your language. The `-S` example disables Python site packages. Drop it for a worker that imports packages. Use absolute paths to your target Python or executable and script, including spaces inside quotes. Place `--process` last. Use `--timeout SECONDS` before it to set a per-call limit. Your model loader must honor the supplied path, input order, batch width and context rules. Each request begins with a new process. The same runtime selection works in live previews, input probes, compatible campaigns, grading and replay.

The identity covers the launch arguments, executable and explicit file arguments. It does not capture every linked library, configuration, service, driver or environment variable. Record these yourself. Never put credentials on a command line. A worker receives the model path and inputs, and runs with your permissions and environment. The training labels from the case panel are excluded from the request. This is not a security boundary against a malicious worker. Choose trusted programs and check the data they read or transmit.

## Grade answers

A panel supplies independent IDs, inputs and accepted answers. Choose case IDs unrelated to the intended answers. Here is a sample for a model that returns numbers, free text or generated code. Your engine must actually implement the tasks in the panel.

```json
{
  "split":"test",
  "repeats":3,
  "batches":[1,4],
  "context":"fresh",
  "min_gains":1,
  "cases":[
    {"id":"r1","input":"Compute 7 times 8.","accept":[56],"grade":"numeric","tolerance":0},
    {"id":"r2","input":"Give one synonym for fast.","accept":["quick","rapid"],"grade":"fold"},
    {"id":"r3","input":"Transcribe clip A","accept":["the red lamp is on"],"grade":"wer","tolerance":0.2,"max_drift":0}
  ]
}
```

- `exact` compares canonical JSON. `text` normalizes Unicode and whitespace. `fold` additionally ignores case. `numeric` uses absolute tolerance. Choose matching answer types. Add legitimate alternatives before the evaluation.
- `items` tracks individual checks. `function` uses a restricted Python exercise grader with hidden examples. See [code_checks.py](wsp_tools/code_checks.py) for the supported subset. Arbitrary generated programs need a separately isolated evaluator. The `challenge` command builds practice panels for compatible models.
- `wer` and `cer` measure word and character error. `mae`, `rmse`, `max_abs`, `cosine_distance` and `box_error` cover numerical tasks. Set `tolerance` explicitly. With `max_drift` an earlier better worst-case result can veto deterioration even inside tolerance. `min_improvement` lets a measured reduction count as improvement.
- Repeated equivalent answers can be rewrites. A change in wording is insufficient evidence for a loss or a win. For open-ended work, use blind human review or an independent validated grader. These rules cannot guarantee semantic equivalence of arbitrary prose.
- Use `families` to group related inputs such as crops of the same photograph and `min_sources` when counting independent gains. Mark critical questions `protect` and keep the same criterion throughout. Preserve failures, incomplete generations and run-order changes.

```text
python workshop.py evaluate ../FirstModel/example.wsp.json ../FirstModel/history REV ../FirstModel/cases.json ../answers.json --runner ../FirstModel/runtime.json
python workshop.py regrade ../answers.json
python workshop.py chain compare ../FirstModel/example.wsp.json ../FirstModel/history REV ../FirstModel/cases.json --out ../Trace --runner ../FirstModel/runtime.json
```

`evaluate` writes the report even when the panel fails and returns status 2 for a failing grade. `regrade` validates stored evidence. `chain compare` runs fresh inference and writes an interactive `trace.html`, `trace.json` and raw `evidence.json`. `chain pinpoint` reads existing evidence. A first differing token is reported only when the engine supplied token IDs. Otherwise the trace can identify a differing **JSON byte**. Layers require actual recorded activations. Include answers in a trace only if needed. Raw evidence can contain private input and output.

A first observed failure is a boundary between checkpoints. To test causality, isolate groups, revert a proposed connection, swap a measured activation or replay sibling branches. A single trace cannot prove which weight caused a loss.


## Review grading

If a model goes from “Reply A” to “B”, a test accepting only “A” can mark both answers wrong. The apparent absence of a regression then hides a previously correct choice. Whether “Reply A” is allowed depends on the task. A machine-readable single-letter protocol and a conversation with a human can have different requirements.

Open **Evidence → Saved reports → Review grading**. The review checks a saved recording's identity and recomputes its grades from the observed outputs. It then tries additional acceptable wording for the same answers across **all** ancestors, batch widths, repeats and the selected checkpoint. It needs no inference engine. Review the affected answers and the actual task. Wording patterns cannot establish meaning by themselves.

1. Review or change the suggested English forms. Use one literal `{answer}` placeholder in each form. A form such as `Reply {answer}` works with every accepted reference in scope. The review matches whole answers using their existing grading mode. It does not accept a reference merely because it occurs inside an unrelated sentence.
2. Choose **Review answers**. Check newly visible losses, removed gains, incomplete cases and changed grades. Open individual questions to inspect the original record. Incomplete attempts remain unresolved. The related-case totals group inputs using shared family IDs and pinned assets. If variants have no shared identifier, the review cannot infer that connection.
3. If you refine the rules, select **Check again**. **Create validation draft** produces a separate validation panel. It cannot change a saved grade or grant permission to bake. Repeat with fresh independent test examples before using the revised criterion to approve a model.

For the terminal, save your policy as JSON. The following example applies only to a group named `support`. It also adds an acceptable team name for the question with ID `ticket7`. Replace these identifiers with your own. Leave out `groups` to try the forms on all eligible cases. An empty JSON object checks source families and incomplete outputs without adding wording.

```json
{
  "groups": ["support"],
  "forms": ["Reply {answer}", "The answer is {answer}."],
  "alternatives": {"ticket7": ["the accounts team"]}
}
```

```text
python workshop.py audit-grades ../answers.json
python workshop.py audit-grades ../answers.json --policy ../policy.json --out ../review.json --panel-out ../validation.json
```

Only `text`, `fold` and string-only `exact` cases take additional answers. Existing references are retained. Wording forms expand original references up to 4,096 characters. Limits include 32 forms, 128 explicit alternatives per case, 200,000 added references and 16 MiB of added encoded text per review. Use smaller groups for large panels. The default terminal report omits answer excerpts. Use `--show-answers` for a private review. Keep identifiers, policies, reports and panels private when working with sensitive examples.

From Python, `LiveChain.audit_grades(evidence, policy, include_answers=True)` and `workshop_core.rubric.audit_grades` expose the same checks. The result is a diagnostic. A separate validation draft is available with `include_panel=True`. Retain the original evidence, including failed checks, when judging a branch.

## Compare two runs

A score can stay the same while individual cases trade places. Use **Evidence → Repeat this test**. Check the proposed runtime settings, choose a new report name and run the same questions. Select a saved report as the reference, choose a second report for that checkpoint and select **Compare runs**. The order matters. A new failure means the reference was right on that observation and the trial was wrong or incomplete.

In the terminal, repeat the evaluation from the previous section with another output file. Change the runner to the target runtime when migrating.

```text
python workshop.py evaluate ../FirstModel/example.wsp.json ../FirstModel/history REV ../FirstModel/cases.json ../again.json --runner ../FirstModel/runtime.json
python workshop.py parity ../answers.json ../again.json --out ../comparison.json
```

Both files must be complete reports. The comparison regrades each one, verifies the model, lineage, panel and requests, then aligns every case across all checkpoints, batch sizes and repeats. Different test panels or grading rules must be evaluated separately. In Python use `LiveChain.runtime_parity(reference, trial)`. The earlier `LiveChain.compare_runs` API still accepts its original run collections.

- **Affected cases** are distinct case IDs. **Observations** include every checkpoint, batch and repetition. One lost answer can produce many observations.
- **Accepted rewrites** pass the same rubric with a different answer. The tool also counts lost subchecks on partly wrong answers. The first changed token and first differing recorded layer can help locate a problem when the runtime returned those details.
- **Numerical comparisons** use reported top-two scores only when the token pair, prompt IDs and emitted prefix align. Check vocabulary identity yourself. Differences in traces can reflect the selected measurement points. A shared runtime ID does not prove identical library versions, devices or drivers.
- **Approval** still requires replay during graded export. The comparison is a diagnostic. Two matching failures are still failures. Keep the authoritative history and all test reports. Repeating an old test after looking at its errors does not create an independent holdout.

## Bring a command-line branch into Studio

After the first experiment, save this short mapping as `../FirstModel/reports.json`. The file path inside it is relative to that JSON file. Each runtime entry must reconstruct the recorded identity.

```json
{
  "Native correction": {
    "file": "correction-evaluation.json",
    "runtime": {"type":"dense","layers":[{"weight":"classifier"}],"trace":true}
  }
}
```

Replace `REV` with the **full** correction ID. Keep the reported archive hash separately.

```text
python workshop.py workspace pack ../FirstModel/example.wsp.json ../FirstModel/history REV ../Private.workspace.zip --reports ../FirstModel/reports.json --name "My experiment"
python workshop.py workspace check ../Private.workspace.zip
python workshop.py workspace open ../Private.workspace.zip ../Moved
python workshop.py studio ../Moved
```

Alternatively, open the same ZIP in the [browser edition](BROWSER.md). It contains the original model, one branch including its ancestors and the selected reports. Other branches, earlier exports, auxiliary scripts and unrelated files stay behind. Omit `--reports` to transfer a branch without test material. Keep the full workspace if you need every result. A partial export can omit contrary evidence. Never infer that an unrecorded test passed.

The packer verifies content, report integrity, runtime identity and checkpoint ownership. It does not execute the model. A receiver needs the matching runtime for graded replay. Keep the private ZIP protected. Use `--scratch` for a temporary copy outside the input folders. A disk sized for the original model, a scratch copy and the finished archive is a useful minimum.

For Python, `LiveChain.pack_workspace(project, revision, output, reports={"Native": (recording, settings)})` accepts one model branch. For a collection of branches, create a `Studio` in a fresh folder, use `workshop_core.workspace.add_project` under distinct project names and call `workspace.save` once. The [study transfer example](examples/browser_transfer.py) does this for actual ONNX experiments.

## Search several groups

Use **Campaigns** or `campaign MODEL HISTORY PLAN VALIDATION FOLDER --steps 8 --runner RUNTIME`. Supply `"split":"validation"`. The plan holds a `groups` list, each with `name` and `edits`. For example, two independent switches could edit different coordinates of one matrix. Specify optional goals, competing reference configurations and limits before starting.

1. Fit on training cases. Use `reserve TRAIN_PANEL RESERVED_FILE` to obtain `exclude` fingerprints or run it on a validation panel to obtain `validation`. Add these fields to the recipe or use `capture --reserve` for structural candidates. Include source families so variants of one sample stay together.
2. Search on validation. Run the same `campaign` command with the same inputs and folder to resume. Choose `--strategy credit` to prioritize informative combinations. A time cap is checked between trials. Preserve the folder to keep the measured choices and the remaining work.
3. Use `--effects` and `diagnose` to inspect a lost case. Partial combinations constrain how much credit an edit might deserve. Large intervals or unknown combinations call for another test. Check single connections in promising groups.
4. Use `--freeze` when a measured choice meets the development requirements. Then use `confirm MODEL HISTORY FOLDER TEST_PANEL --runner RUNTIME` on a different `"split":"test"` set. A failed result stays in the record. Retire any test set you use to guide another change. For a new experiment use a fresh folder and a fresh final test.

Reserved inputs are checked against recorded fingerprints on the branch. Workshop cannot know all external training data or recognize every paraphrase. Document source provenance, keep an untouched test set and avoid using test results to tune settings.

## Combine and test pathways

| Question | Start here | What to test |
|---|---|---|
| Can I absorb an adapter? | **Merge adapter** or `lora MODEL HISTORY ADAPTER_FOLDER --preview` | [Check the mapping](ADAPTERS.md), stage a static LoRA, rsLoRA, DoRA, IA³, LoHa or LoKr update on its matching parent, then compare the standalone export to the native adapter-enabled model. |
| Can I combine fine-tunes? | **Merge models** or `merge-models` | Verify axis identity and model-specific references. Compare protected responses and task gains. Shape agreement alone cannot establish feature alignment. |
| Which channels connect? | **Record layers**, `pair-signals` and **Find connections** | Capture matched events. Keep separate fit and verification examples. Compare to shuffled pairs. Test the proposed links on independent data. |
| Can I implant donor weights? | **Wire donor** or `graft` | Map incoming rows and outgoing columns together. Align gated blocks, dimensions and activations. Check both tasks and perturb each path. |
| Do I need new channels? | **Grow** or `grow` on a suitable structural model | Confirm the native architecture can load the new layout. Record the structural branch and re-run all previous capabilities. |
| Can several streams share actual matrices? | **Shared network** or `combine`, `crosslink`, `crossfit`, `influence` | First verify disconnected parity. Introduce the off-diagonal connections. Swap one stream at a time and compare with the disconnected parent. |
| Can I protect earlier answers? | `fit`, `preference`, `fit-head`, `repair-head` and `repair-votes` | Keep protection examples separate from final tests. A fitted correction that loses a protected case needs another design. |

For a small runnable graft with PyTorch use `python examples/connect.py`. For a reversible live history use `python examples/timeline.py ../Timeline`. The [combined-model study](STUDY-208.md) shows why new cross-stream influence and higher average accuracy alone are insufficient criteria for adoption.

For a local teacher use `review-answers` to collect attempts or `harvest` to collect stable examples across revisions. Use development data for these steps. Re-run the whole student without the teacher or adapter present when studying independent behavior. These tools depend on your execution runtime and answer criteria.

## Connect tools in one plan

The [tool library](TOOLBOX.html) links implementations to tested examples. Look up a module by current name or an earlier source filename. The command builder can show PowerShell, shell or argv JSON. Choose **Run this example** in Studio to run the linked test in an isolated copy of the supplied code. A passing example exercises a particular path and dependencies. It makes no claim about every public method in that module.

```text
python workshop.py tools "live surgery" --details --top 3
python workshop.py try-tool core.projection --show
python workshop.py review-plan examples/band.plan.json
python workshop.py run-plan ../FirstModel/example.wsp.json ../FirstModel/history base examples/band.plan.json ../BandRun --allow-tools --stage
```

Read [band.plan.json](examples/band.plan.json). It measures an initial signal path, selects a singular direction, follows it into a reader, checks alignment and constructs a low-rank edit. The plan refers to `$project`, `$parent`, `$weight` and named results with `$use`. Each step calls an indexed symbol. Review uses the tool inventory. Execution can run Python code with your permissions. Read the actual source and inputs before using `--allow-tools`. Omit `--stage` to save outputs without storing a checkpoint.

## Use Live Surgery from Python

Run this in the same source directory after the terminal `first-run`. The code works with NumPy and the example's own runtime. Change the file paths, runtime and panel to use a compatible model. Adapt the final byte comparison to your model's original files.

```python
from pathlib import Path
import json

from wsp_tools.wsp_live_surgery import LiveChain
from workshop_core.consensus import ReplaySuite
from workshop_core.runners import runner_from_config
from workshop_core.rescue import info

p = Path("../FirstModel")
model = p / "example.wsp.json"
j = LiveChain.project(model, p / "history", create=False)
book = json.loads((p / "summary.json").read_text())
rev = book["correction"]["revision"]
weights = LiveChain.workbench(j, rev)
print(weights.window("classifier", 0, 3))
print(j.read("classifier", rev).shape)

engine = runner_from_config(json.loads((p / "runtime.json").read_text()))
report = LiveChain.judge_revision(j, rev, p / "cases.json", engine)
trace = LiveChain.replay_branch(report, history=j.ledger, case="case-014")
print(trace["passed"], report["summary"]["gains"])
replay = ReplaySuite(j, rev, report, engine)
out = Path("../PythonBake")
LiveChain.finalize(j, rev, out, evidence=report, replay=replay, recovery=True)
pin = info(out)["sha256"]
print(pin)
LiveChain.restore_original(out, "../PythonRestore", sha256=pin)
assert (p / "weights.bin").read_bytes() == Path("../PythonRestore/weights.bin").read_bytes()
```

For current PyTorch modules, `WeightPatchTransaction.stage_applied` captures an applied transaction with its verified parent and tensor names. `WeightVersionTree` can export saved branches. See [bridge.py](workshop_core/bridge.py), [the surgery module](wsp_tools/wsp_surgery.py) and [the version tree](wsp_tools/wsp_weight_lab.py). Use `LiveChain.capture_edit(project, before, after)` with detached snapshots when comparing live state dictionaries. Use a parameter mapping for different names. If a change only lives in a hook, Python callback, cache or temporary activation, a weight bake cannot preserve it. Materialize the changed computation in the architecture or a native graph and verify it after reload.

## Finalize, reopen and measure

Keep your project as long as you like. No bake is required while trying ideas. When ready, choose the right branch in **Finalize**, examine the model identity and the matching test reports, then write a fresh output directory. For a graded terminal bake use the `answers.json` created above.

```text
python workshop.py bake ../FirstModel/example.wsp.json ../FirstModel/history REV ../Edition --evidence ../answers.json --runner ../FirstModel/runtime.json --with-recovery
python workshop.py verify-bake ../Edition
```

- **Studio** gathers additional recorded final reports for the same weights in that project. A recorded failure can veto a successful report, including a different branch that yields the same storage. Inspect and retain the whole set.
- **Terminal** uses the named evidence. Repeat `--guard FILE` for additional tests on the same runtime. Include all relevant reports, especially failed tests. For different runtimes use `ReplaySuite(..., additional=[(report, other_engine)])` in Python. Neither route can discover omitted reports on other computers.
- **Python** should provide a `ReplaySuite` for actual saved-model replay. Check `runtime_replay` and the `tests` list in the receipt. A low-level bake with evidence alone can check the evidence without running inference again.
- **Ungraded** exports require an explicit `--weights-only` or the corresponding option. They are useful for compatibility tests. Treat them as storage-only.

Load the `model` subfolder with the original runtime and all required configuration. For the binary example it contains `example.wsp.json` and `weights.bin`. Move the export to a clean machine and compare independent inputs. If a native writer is lossy or execution changes with hardware, inspect both the numeric differences and the actual task grades.

## Move or recover a project

Choose how much to share. All destinations must be new.

```text
python workshop.py branch ../FirstModel/history REV ../Branch
python workshop.py carry ../FirstModel/example.wsp.json ../FirstModel/history REV ../Travel
python workshop.py check-transfer ../Travel
python workshop.py resume ../Travel ../Reopened
```

- `branch` saves the selected edit chain. Supply the same base model separately.
- `carry` includes the needed model files and branch. Add `--baked ../Edition` if you also want a finished transfer based on the verified bake. Sibling experiments, grading reports and training sets outside the chosen model are separate. Keep them for your study.
- `resume` reconstructs the project. Use the model and history paths it prints. Copy your runtime settings and independent evaluation inputs separately. Re-evaluate, then bake whenever ready.
- Back up the full original workspace and inputs to keep **all** experiments. A private transfer or patch can include substantial information about the base model.

Save the recovery SHA-256 printed by `bake --with-recovery` independently. Replace `PIN` below with that value.

```text
python workshop.py verify-recovery ../Edition --sha256 PIN
python workshop.py restore-original ../Edition ../OriginalFiles --sha256 PIN
python workshop.py undo ../Edition ../FirstModel/history ../Original
```

The first two commands work with just the export including its private recovery data and your trusted pin. Restoration writes original files into a new location. With a history, `undo` can also restore a selected ancestor using `--to ID`. Container serialization can affect byte equality during ordinary undo. Inspect the result's `exact_files` flag. Choose private recovery when exact original bytes matter. Patches for compressed or extensively rewritten containers can exceed the original size.

To update another trusted machine that already has the source, create a pinned delivery. Use the **folder** containing the mapped files for this multi-file example. Use the delivery's own SHA-256 in place of `DELIVERY_PIN`.

```text
python workshop.py seal ../FirstModel/example.wsp.json ../FirstModel/history REV ../Edition ../Ship
python workshop.py delivery ../FirstModel ../Ship ../Restaged --sha256 DELIVERY_PIN
```

For a single arbitrary file, `make-delta` and `apply-delta` support a reversible `.nwd` update. Independent clients live in [clients](clients). Verify the source and destination hashes and keep patches confidential. Patches can reconstruct earlier content. If a recipient should have only the completed model, distribute just the native files under `model`.
