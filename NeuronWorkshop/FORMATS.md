# Connect your model

[Start](README.md) · [Installation](PORTABLE.md) · [Workbench recipes](WORKBENCH.md) · [Command reference](COMMANDS.md)

## Choose a route

1. **Recognized tensor file or directory.** Inspect the storage, then stage tensor edits. The native format is preserved. Open the directory when the model needs shards, configuration, vocabulary or related assets.
2. **Custom layout with known byte offsets.** Write a small [binary map](#a-binary-map-for-your-own-format). This works without importing a model framework.
3. **Readable only by your application.** Supply a trusted [codec](#use-a-codec-for-a-different-format). Your writer controls serialization. Workshop reopens the result to compare every mapped array.
4. **Arbitrary structure, encrypted container or an architecture change.** Use a [structural project](#whole-model-changes) with complete before and after files. You can record, compare, export and revert these snapshots. Actual neuron access still requires a decoder and tensor mapping.
5. **In-memory model.** Use [Live Surgery](WORKBENCH.md#use-live-surgery-from-python) or the tree adapter. Supply the correct native builder to restore the architecture.

Start with a clean, local copy. These commands use the source launcher. See the [CPU launcher equivalents](PORTABLE.md#check-and-launch-a-cpu-archive).

```text
python workshop.py inspect ./Network --out ../inspection.json
python workshop.py check-model ./Network
python workshop.py check-model ./Network --run --scratch ../Scratch
python workshop.py check-model ./Network --run --tensor classifier.weight --scratch ../Scratch
```

Create `Scratch` first, outside your model directory. The first compatibility check is a plan. The second performs a disposable write, bake, reopen, private recovery and byte comparison. It samples representative writable storage families, so repeat it on the tensors you intend to change. A successful storage check establishes that those changes can survive a round trip. To check native execution too, supply representative inputs and a compatible runtime. Run [held-out evaluations](WORKBENCH.md#grade-answers) to measure quality.

For supported PEFT and Workshop adapters, [review the mapping and merge](ADAPTERS.md) into a compatible base checkpoint. A folder containing only an adapter is insufficient to run a full model.

## Direct readers

Look at each slot's `storage`, `shape`, `editable` and `locked` fields. Named support applies to the listed layout. Some variants of a given extension cannot be opened or safely edited. An unsupported file should remain intact. Keep an independent backup.

| Input to open | Edits and important limits |
|---|---|
| `.safetensors` | Floating tensors in a single file. Metadata and unchanged storage are preserved. Single-file mode excludes sibling assets. |
| SafeTensors directory | Single or indexed weights plus recognized local data and tokenizer assets. Use a clean directory and one consistent shard index. Other assets or multiple checkpoints can make the layout ambiguous. |
| Quantized SafeTensors directory | Recognized GPTQ, AWQ GEMM, MLX affine, scaled FP8 and bitsandbytes NF4/FP4 layouts with matching config and auxiliary arrays. Scales, codebooks and zero points stay fixed. See [packed storage](#packed-storage). |
| Diffusers-style directory with `model_index.json` | Recognized model components in native subfolders. Parameter names include component names. Select the root directory for a single history across the pipeline. Use your own pipeline runtime for evaluation. |
| `.wspack.json` | A set of supported components with explicit names, paths and optional sidecars. Each component retains its native encoding. |
| `.pt`, `.pth`, `.bin`, PyTorch model directory | Explicit trust required. Plain tensor state dictionaries. Supported PyTorch ZIP layouts can use the built-in metadata reader and CRC-aware editor. Legacy non-ZIP loads need PyTorch. A PyTorch directory contains `pytorch_model.bin` or one matching `.bin.index.json` with its shards. No arbitrary pickled models. |
| `.gguf` | Little-endian GGUF v2/v3, including validated splits. Select the first shard. Metadata, undeclared edits and tokenizer tables stay untouched. See [GGUF](#packed-storage). No llama.cpp installation is required for these storage operations. |
| `.strata` or `.strata.json` | Supported 1.1 and 1.2 storage including SF4, Q8_ROW, S2/3/4/5/6/8_K and S2_E8P. A drafter missing its E8P table needs the matching source codebook. `link-strata DRAFTER BASE NEW_FOLDER` prepares a linked descriptor. Coordinates are in storage order. Check transformed values with the original inference implementation. |
| `.onnx` | Supported initializers in the graph and local external data files. Recognized constant quantization grids include eligible packed integer weights. Ambiguous usages, control parameters and graph overrides stay locked. For graph changes see [whole-model changes](#whole-model-changes). |
| OpenVINO `.xml` | Recognized IR v10/v11 with matching binary data. Open the XML alongside its `.bin`. Aliases and incompatible types are protected. Use the OpenVINO runtime to test. |
| `.tflite` | Supported inline dense constants and fixed affine scales. Includes per-channel layouts. Shared, variable, unsupported and metadata buffers stay locked. Saturating affine edits are refused. Use LiteRT to execute. |
| TensorFlow.js `model.json` | Supported Layers and GraphModel manifests with local shards in manifest order. Recognized quantized floating entries use their existing grid. Keep all shards. A JavaScript runtime example is in [tfjs_runtime.mjs](examples/tfjs_runtime.mjs). |
| `.h5`, `.hdf5`, `.keras` | Requires explicit trust and h5py. Supported datasets in HDF5 or a Keras archive. Native execution still needs the architecture and relevant backend. |
| `.flax`, `.msgpack` | Recognized Flax state dictionaries, including chunked little-endian arrays. Keep non-array metadata and other extensions intact. Use a compatible template for reconstruction. |
| `.npy`, `.npz` | Supported numeric NumPy arrays without object pickling. A single `.npy` exposes `array`. Direct byte windows require a suitable layout. Compressed members may require full decompression. |
| `.wsp.json` | Local little-endian binary map. Raw files and optional sidecars are included in the bake. |

For trusted PyTorch and HDF5 inputs, add `--trusted` to the relevant commands or start a dedicated `studio --trusted` session. Use a separate folder containing only trusted inputs. Trust applies across that session. General-purpose checkpoints with executable model code, arbitrary state objects or external dependencies need an explicit adapter or a structural project. Use the original framework to export a plain state dictionary when possible.

### Packed storage

- Editable floating types generally include FP16, BF16, FP32 and FP64. Generic integer metadata, arbitrary packed buffers, tied physical storage and auxiliary scales are outside ordinary float editing. Check the individual slot.
- With a recognized quantized directory, choose the logical tensor offered by `inspect`. GPTQ and AWQ `qweight` use input by output axes. MLX and FP8 retain their stored axes. A raw view of a packed integer array is a poor substitute for a decoded coefficient.
- Supported GGUF edits include Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K through Q6_K, Q8_K, IQ4_NL, IQ4_XS, Q1_0, Q2_0, TQ1_0, TQ2_0, MXFP4 and NVFP4 alongside supported floating types. Other recognized types can be inspection-only.
- A requested change can round away, reach the edge of the codebook or alter a neighbor in a shared block. Small edits often vanish. Where the encoder can refit scales, use a recipe with `"limits":{"collateral":0}` to protect other values. Check the number changed, erased, collateral, rounding error and the resulting stored value.
- `window` reads a bounded range where physical offsets are available. A short read checks the selected region. `inspect --hash` and a recorded project perform broader checks. Use these on stable files. An index or a partial read alone cannot establish the integrity of the entire checkpoint.

## A binary map for your own format

For a native file `weights.dat` containing a 64-byte header, a two-by-three FP32 matrix and a two-value FP32 bias, save `network.wsp.json` alongside the file. The matrix takes 24 bytes. The bias begins at byte 88. The header and any remaining bytes are preserved.

```json
{
  "format": "workshop.binary.v1",
  "tensors": {
    "classifier": {"file": "weights.dat", "offset": 64, "dtype": "F32", "shape": [2, 3]},
    "bias": {"file": "weights.dat", "offset": 88, "dtype": "F32", "shape": [2]}
  }
}
```

Use byte offsets from the beginning of each file and C-order axes. Use `"locked":true` for a field that must stay fixed. With `workshop.binary.v2` a tensor can replace `file` and `offset` with an ordered `parts` array such as `[{"file":"a.bin","offset":64,"size":16},{"file":"b.bin","offset":0,"size":8}]`. Parts must total exactly the declared size. Use relative local paths and disjoint ranges. Map only actual tensor bytes. A format with checksums, compressed values, encryption or variable-length records needs a writer that understands it.

### Keep several formats in one project

Save this as `network.wspack.json` next to an audio array, a model directory called `net` and the data file `settings.json`.

```json
{
  "format": "workshop.pack.v1",
  "components": {"audio": "signal.npy", "vision": "net"},
  "sidecars": ["settings.json"]
}
```

The first component exposes `audio::array`. Keep ownership of every file unambiguous. A shared history coordinates edits and rollback. It creates no neural connection between components by itself. See [direct wiring](WORKBENCH.md#combine-and-test-pathways) for experiments that actually change computation.

## Use a codec for a different format

For Python, run `python examples/native_roundtrip.py ../CodecDemo`. The [example](examples/native_roundtrip.py) implements both a custom JSON model writer and an independent runtime. `Codec.read` returns a numerical tree. `Codec.write` replaces arrays on a private copy and maintains the native structure. `NativeFlow` keeps separate tensor and native histories and verifies mapped leaves after serialization.

For another language, supply your program after `--codec`. This runnable example uses Node and [native_codec.mjs](examples/native_codec.mjs), with no npm modules. Run from the extracted source folder. Replace `TENSOR_ID` and `NATIVE_ID` with the complete printed IDs. Keep the same source and codec throughout.

```text
python workshop.py mirror examples/linear.model ../Trial --name linear-v1 --codec node examples/native_codec.mjs
python workshop.py stage ../Trial/arrays/state.safetensors ../Trial/history examples/linear-edit.json
python workshop.py mirror examples/linear.model ../Trial --name linear-v1 --revision TENSOR_ID --codec node examples/native_codec.mjs
python workshop.py evaluate examples/linear.model ../Trial/native NATIVE_ID examples/linear-test.json ../Trial/report.json --process node examples/native_codec.mjs
python workshop.py bake examples/linear.model ../Trial/native NATIVE_ID ../Trial/Final --evidence ../Trial/report.json --with-recovery --process node examples/native_codec.mjs
python workshop.py verify-bake ../Trial/Final
```

The demonstration changes one matrix coefficient. The independent native program goes from three to four correct on a tiny four-case panel with two repetitions and batch sizes one and four. Inspect `Final/model/linear.model`. The coefficient is in the native file. Keep the `recovery` material private.

### Program contract

Both process interfaces read one UTF-8 JSON object on standard input, write one UTF-8 JSON object on standard output, then exit. Use a nonzero status to reject a request. Place `--codec` or `--process` last so the remaining arguments belong to the executable. These programs run with your privileges. The application cannot check everything a program, library or its dependencies might do.

**Storage.** A `workshop.codec.v1` request contains `operation`, `codec`, `model`, `directory` and `request_id`. On `read` write `arrays.wsp.json` and its binary data into the provided empty directory. On `write` read those arrays and update only the private native model copy. Return `{"protocol":"workshop.codec.v1","request_id":"…","ok":true}` with the actual request ID. Use a new codec name when semantics change. The original native files remain separate.

To connect the program to the browser, see [session engines](WORKBENCH.md#use-your-own-inference-program-in-studio). For a minimal independent implementation use [standalone_worker.py](examples/standalone_worker.py).

**Inference.** The envelope contains `model`, `request_id` and `request`. The `workshop.inputs.v1` request has input items and run settings, with grading answers withheld. Load the given model path each time. Honor the requested batch size, input IDs, order and seed. Reset model context at the required boundaries. Return `{"protocol":"workshop.responses.v1","request":"…","rows":[{"id":"first","answer":0,"stop":"stop"}]}` with the actual request ID and one row per input. Add genuine traces or tokens only when your engine captures them. See [runtime.mjs](examples/runtime.mjs) and [runners.py](workshop_core/runners.py).

## Execution choices

The [single-file browser edition](BROWSER.md) can execute explicit dense layers and supported ONNX graphs. With Protobuf 5 or later, the compact reader handles supported ONNX initializer storage without importing the native ONNX package. Install the `onnx` profile for graph construction, new shape inference, native graph checking and other ONNX features. Compare recordings of the same checkpoint and test across engines with [parity](WORKBENCH.md#compare-two-runs).

`--runner` takes a local JSON configuration. For a simple dense model with output-by-input weights, try

```json
{"type":"dense","layers":[{"weight":"classifier","bias":"bias"}],"task":"class","trace":true}
```

The dense runner also handles `linear`, `relu`, `silu`, `tanh` and `gelu` activations, `transpose` and a `values` output task. Other runner types include `onnx`, `openvino`, `tflite`, `transformers` and `media`. Use `{"type":"onnx","task":"values"}` for a compatible numeric graph or `{"type":"transformers","max_tokens":64,"device":"cpu"}` for a supported complete local causal or encoder-decoder directory. The latter uses greedy generation, local tokenizer files and SafeTensors without remote model code. Give media settings the correct decoding, sample rate, layout and normalization. An engine running with the wrong preprocessing can still produce convincing wrong answers.

## Whole-model changes

For exported, pruned, trained or structurally changed files, keep the original intact. Record the full candidate through a separate structural history. Preserve the same file name or directory layout where required by the native engine.

```text
python workshop.py capture ./Original ../StructuralHistory ./Candidate --label "Pruned model"
python workshop.py history ../StructuralHistory --deep
python workshop.py evaluate ./Original ../StructuralHistory REV ../test.json ../grades.json --process my-runtime
python workshop.py bake ./Original ../StructuralHistory REV ../Final --evidence ../grades.json --with-recovery --process my-runtime
```

Supply the revision returned by `capture` and your actual local runner. Preserve training and validation exclusions with `--reserve` when appropriate. The structural ledger can track additions and deletions. A verified byte reversal is useful even for a file that Workshop cannot decode. Verifying its behavior still requires native runs. For tensor-level training and surgical changes use a separate tensor history.
