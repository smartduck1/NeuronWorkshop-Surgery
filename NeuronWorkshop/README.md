# Neuron Workshop 208 · Portable edition

Open a local checkpoint, try several edits, compare answers and bake a selected branch into a new model. Keep the source unchanged. You can reopen a project later, see exactly where a loss first appeared and reverse the export.

[Open the offline tour](START%20HERE.html) · [Find a tool](TOOLBOX.html) · [Offline browser](BROWSER.md) · [Pocket editor](Pocket%20Workshop.html) · [Installation](PORTABLE.md) · [Format guide](FORMATS.md) · [Research and limits](STUDY-208.md)

## Choose a way to start

| What you have | What to open |
|---|---|
| Windows x64 CPU bundle | Extract the entire ZIP to a short, writable path. Double-click `Open Workshop.cmd`. |
| Linux x64 or ARM64 CPU bundle | Extract with `tar -xzf`. From the extracted directory run `./open-workshop.sh`. |
| Source ZIP or Git checkout | Use Python 3.10+ and install NumPy. Run `python workshop.py studio` from the directory containing this file. |
| Python wheel | Install the wheel in a suitable environment. Run `neuron-workshop studio`. |
| Offline browser | Download `NeuronWorkshop-208-Browser.html` separately. Open the file directly and follow the [browser guide](BROWSER.md). The workspace lives in the tab until you save it. |
| Pocket editor | Open `Pocket Workshop.html` locally to edit supported single files. It includes a small runnable example. |

The CPU bundles include the Python runtime, local browser application, source, tests, examples and model libraries. The source ZIP and wheel use your environment. Each edition comes without private datasets, access tokens or pretrained models. Keep the entire extracted bundle together. Use the local HTML pages after extraction, since repository previews can disable scripts.

## Run the first experiment

1. Choose **Run example**. Workshop trains a two-class model on a small synthetic problem, builds a correction and creates a deliberately harmful branch.
2. Open **Evidence**. Inspect gains, losses and stable answers. Change the checkpoint in the top bar and examine the other branch. Open a case to trace what happened across repeats and batch sizes.
3. Open **Weights → Layer map**. Select a layer, tensor and changed row. See the values after storage rounding.
4. Choose **Finalize** and bake the correction using a passing report. Workshop reopens the saved model and replays the tests. Keep the history. Select **Include private recovery data** if you need exact source-file recovery after losing the history.
5. On desktop, choose **End session** to stop the local server. Your projects remain on disk. In the browser edition, choose **Save workspace** and keep the private ZIP before ending the session.

When a different answer might still be correct, try **Evidence → Review grading**. Inspect the effect of alternate wording across every checkpoint. A [worked text-model example](STUDY-208.md#when-a-wording-rule-hides-a-loss) shows how this exposed three losses missed by a stricter test.

On the included 96-case test the correction moved from 91 to 96 correct. Both branches fixed the same five examples. The harmful one also lost 91. A different 80-case test in the campaign tutorial found two gains and one loss for the correction. That result blocks graded release in the project where both tests have been recorded. These measurements only apply to the sample task.

## Bring your own model

In the browser edition use **Files & downloads → Add files** or **Add folder**. On desktop put a file or a complete model directory under the **Model and data inputs** path on the Projects page. Keep sharded weights, indexes, configuration and required tokenizer files together. Select **Refresh → New project → Tensor edits**. If the file format has no tensor reader, use [a binary map, native codec or structural project](FORMATS.md).

On **Overview**, select **Check compatibility**. Review the storage families, selected coordinates and estimated scratch space. The optional disposable check changes a temporary copy, reopens it, and restores the source files byte for byte. It can also run example inputs in a local runtime. Your edit history stays clean. Success covers those probes and inputs.

**Live Surgery** works with explicit tensors, models and runtimes. You can stage one recipe, compare independent trials, try strengths, merge task directions, absorb supported adapters, test donor connections or inspect a prediction. Work from the stored values and review collateral changes before interpreting the scores. The portable APIs accept ordinary arrays and paths. Dory and llama.cpp are optional.

**Tool library** has three views.

- **Modules** shows signatures, dependencies, linked implementations and example tests. Where offered, **Run this example** runs the supplied test in a temporary copy. It does not change the current model.
- **Commands** builds terminal arguments for a bundle, source checkout or wheel. Choose PowerShell, a POSIX shell or a JSON argument list. Review the generated text. The page never runs it.
- **Earlier tools** maps old filenames to supported interfaces, rewritten workflows and omitted host-specific pieces. The [migration index](PORTS.md) separates matching names from suggested replacements. A name match alone cannot establish identical behavior.

## Export and recover

The `model` subfolder contains native files. For a supported baked adapter, loading that model no longer requires the adapter, donor, Workshop or the history. Your architecture, tokenizer, preprocessing code, native engine and any dependencies the original model required still matter. A weight file alone cannot recreate missing model code.

Keep `receipt.json` beside the model for verification. Keep the source and project history for intermediate checkpoints. The optional private `recovery` folder restores the initial files, including deleted files. Save its printed SHA-256 separately. Give a recipient **only `model`** if they should have the finished weights alone. Never include private recovery material by accident.

## Try the terminal

These commands run from the source folder. Choose fresh output folders outside the installation.

```text
python workshop.py verify --strict
python workshop.py doctor --probe numpy
python workshop.py first-run ../FirstModel
python workshop.py check-model ../FirstModel/example.wsp.json --run
python workshop.py inspect ../FirstModel/example.wsp.json
python workshop.py history ../FirstModel/history --deep
python workshop.py verify-bake ../FirstModel/baked
python workshop.py tools "live surgery" --details --top 3
```

To run the same commands with the portable Windows launcher, use `.\workshop.cmd` from the bundle root in place of `python workshop.py`. On Linux use `./workshop.sh`. In a bundle the installed source lives in `NeuronWorkshop`. Input paths are relative to your working directory. `verify --strict` checks the distribution files recorded in the source manifest. Keep personal output outside that source folder.

## Read next

| Goal | Guide |
|---|---|
| Choose a runtime, move to another computer or build an offline kit | [Portable edition](PORTABLE.md) |
| Know what can be opened, edited and executed | [Model formats and adapters](FORMATS.md) |
| Fold LoRA, DoRA, IA³ or related trained adapters into native weights | [Adapter guide](ADAPTERS.md) |
| Run your own model loader from the dashboard | [Session engines](WORKBENCH.md#use-your-own-inference-program-in-studio) |
| Stage edits, run Live Surgery, prepare evaluations or connect a different runtime | [Workbench recipes](WORKBENCH.md) |
| Look up exact flags for every command | [Terminal reference](COMMANDS.md) |
| Interpret the benchmark, blocked releases and independent checks | [Study 208](STUDY-208.md) |
| Follow the historical tools, tests and example projects | [Earlier sources](PORTS.md) · [207 guide](LEGACY-207.md) · [Research archive](RESEARCH.md) |

The local application is for a trusted computer. Keep its session link private. Use trusted models and programs. External runners, codecs, Python plans and native libraries can execute with your permissions. The [portable guide](PORTABLE.md) explains the trust boundary and offline setup.
