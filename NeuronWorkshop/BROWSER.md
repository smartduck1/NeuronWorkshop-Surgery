# Offline browser Workshop

[Choose an edition](PORTABLE.md) · [Formats](FORMATS.md) · [Run the same test twice](WORKBENCH.md#compare-two-runs) · [Measurements](STUDY-208.md)

Open `NeuronWorkshop-208-Browser.html` directly in a recent desktop browser. Launch the downloaded file outside the repository preview. It includes the interpreter, numerical packages, source, examples, interface and test library. It starts a worker in the tab and needs no server, account or installed Python.

**Save before closing or reloading.** The working drive lives in memory. The application cannot check whether you actually kept a downloaded file. Preserve your originals on disk.

## First few minutes

1. Choose **Run example**. Inspect the test report, then open **Weights** and choose the corrected checkpoint. Use **Live Surgery** to inspect a proposal or stage another checkpoint.
2. Open **Evidence**. Use **Review grading** to check alternate wording and grouped results. Use **Repeat this test** to recover the original questions and grading rules. Check the runtime, give the repeat a new name and run it. Select a second report for that checkpoint and choose **Compare runs**.
3. Choose **Save workspace**. Download the private ZIP, check its size and keep its SHA-256 separately. Confirm the download in the page. Open a new tab with the original HTML and select **Open workspace**. Verify the ZIP with your saved hash. Check the project and its history before closing the first tab.
4. When ready, use **Finalize** with an eligible report. If the new test reveals a regression, review it first. Open **Files & downloads** and choose the relevant **Model ZIP** for just the baked model. A model can still contain private data and licensed material.
5. Download a fresh workspace after an edit or export. A prior ZIP stays unchanged. The version counter on the page belongs to this tab. Use SHA-256 to distinguish copies across sessions.

## Your own model

Select **Files & downloads → Add files** or **Add folder**. Keep shards, indexes and configuration files in the original layout. Review all selected files. Use **New project** to select the model inside Inputs. A second import cannot replace a file with the same name.

| Operation | Browser edition |
|---|---|
| Inspect and edit | Small models using compatible array readers, including NumPy, SafeTensors, supported GGUF layouts, ONNX initializers, TFLite constants, TensorFlow.js, Flax and explicit binary maps. Format and quantizer limits still apply. |
| Stage and compare | Tensor recipes, supported adapter folds, branches, storage previews and selected numerical studies use the same core logic as desktop Workshop. Check the stored result for rounding and shared quantization effects. |
| Execute | The `dense` runtime follows the exact ordered layers you specify. Use `onnx-web` for supported ONNX graphs. Reading, editing or recovering a TFLite or GGUF file does not run its native graph. |
| Finalize | A successful grade needs a replay on the selected runtime. When you choose the explicit ungraded export, the receipt records a weights-only result. Check the final model in its target application. |
| Learn | Under **Tool library → Modules**, filter the test evidence by **Example passed in browser**. Run a packaged example in a fresh worker. Desktop-only examples have an explanation. An example covers its own inputs and code path. |
| Use a native engine | Reopen the private workspace on a matching desktop. Python frameworks, compiled native code, executable codecs, GPU engines, process workers, server features and hardware-specific tools need a compatible host. |

**Limits.** Up to 8,192 files and 128 MiB per import. The drive checks imported bytes against a 384 MiB workspace budget. A private ZIP and its expanded contents must each fit within 384 MiB. Copies made by staging, grading, baking, archiving or restoring can use substantially more memory. A tab can run out of memory before a limit. Save early. Use a CPU bundle or source install for large weights, long histories and many outputs. A phone can have a much lower memory limit.

### Run an ONNX graph

Use a browser that supports WebAssembly, workers, SIMD and JavaScript Promise Integration for WebAssembly. The tested path used Microsoft Edge. There is no automatic engine download. Policies that restrict local files, JavaScript, workers or downloads can prevent operation.

Choose a named output for multi-output models. For example, the split-digit study uses

```json
{"type":"onnx-web","task":"class","output":"output.right"}
```

The graph determines the inputs. For multiple inputs each case supplies an object keyed by input name. A single batched classification output must contain a class vector per example. The `values` task returns the numerical result instead. To trace intermediate tensors, set `layers` to an array of output names that have tensor metadata in the graph. Use the native ONNX package for graph building, shape inference and unsupported operators. A graph must fit the memory budget including copies of any external weights.

**Keep runtime identities separate.** A native ONNX recording and an ONNX Web recording are distinct evidence. When repeating a test from the other edition, Workshop can carry over its output, task and layer names and switch to the available ONNX engine. Review the configuration before running. For a native deployment, repeat the test there and bake using the corresponding native report. A passing browser score cannot substitute for replay on another engine.

## Move to a desktop and back

Use a private workspace ZIP in a new, writable location. The commands below run from the source folder. Replace the example digest with the exact one from the sender.

```text
python workshop.py workspace check ../Saved.workspace.zip --sha256 YOUR_SHA256
python workshop.py workspace open ../Saved.workspace.zip ../Moved --sha256 YOUR_SHA256
python workshop.py studio ../Moved
```

After ending that session, save the whole workspace again. Keep this output outside the workspace.

```text
python workshop.py workspace save ../Moved ../Return.workspace.zip
```

Use the printed checksum when reopening the ZIP in a fresh browser tab. If you used an external model directory, it is outside the default workspace. Use [a branch package](WORKBENCH.md#bring-a-command-line-branch-into-studio) or include the required inputs explicitly. The archive has private model weights, prompts, answers, recovery files and project outputs. It has integrity checks and no encryption. Use a trusted origin and private storage.

## Check or rebuild this edition

Use **Files & downloads → About this edition** for the source ZIP and third-party notices. The standalone document embeds a copy of the verified source. Its own checksum belongs in the outer release manifest. Obtain that checksum separately.

From an unmodified source release on a connected build machine with Python 3.10 or later, run

```text
python clients/build_browser.py ../Browser.html --vendor ../BrowserAssets --download
```

On subsequent builds use the same asset folder and omit `--download`. Use a fresh output filename. The builder validates package hashes and reads the project manifest. Keep the asset cache outside the verified source folder.

The packaged runtime uses [Pyodide](https://pyodide.org/en/stable/) and [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html). The builder records the asset versions, distribution URLs and integrity checks. The compact ONNX reader uses a pinned Protobuf schema and reads data without loading custom model code. The offline application restricts network connections, and its default worker resolves package requests from embedded bytes. Use only trusted files. Browser isolation cannot protect you from a malicious browser extension or a compromised copy of the page.
