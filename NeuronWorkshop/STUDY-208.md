# Study 208 · Portable weight editing

[Workbench](WORKBENCH.md) · [Reader boundaries](FORMATS.md) · [Data records](evidence/208) · [Previous studies](RESEARCH.md)

## Findings

**Two independently trained digit networks gained useful information from each other after we changed internal weights.** Across six evaluations on the same 1,797 images, accuracy rose from 87.73% to 97.05%. Every proposed model still lost some previously correct answers. **All six evaluations blocked promotion.** These are experimental results on a small visual classification task. This release ships the editing and evaluation software. It contains no trained digit networks or personal model weights.

**A successful bake and a beneficial change are different claims.** Independent readers agreed with the tested edits in several runtimes. These checks cover the sampled formats, layouts and executions. They cannot certify arbitrary models or future deployments.

## A controlled test of shared internal weights

The data came from Alpaydin and Kaynak's [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), UCI Machine Learning Repository, 1998, [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49). The official split has 30 training writers and 13 different test writers. This study used its eight-by-eight images and separated the columns into two four-column inputs.

For each seed, we trained two independent networks, one on each half, on 3,100 images from the training file. Both networks use three linear transformations with two intervening ReLU activations. We assembled both into one native ONNX graph with an initial block-diagonal set of weights. Independent source checks found zero label disagreements on both sides. Slight numerical differences in logits were permitted and recorded.

We froze the original 8,840 coefficients and fitted only new connections between the two streams. The fit ran for 36 epochs. A separate 723-image development subset selected each checkpoint. Training and selection used the training file. We committed all three decisions to the [registration](evidence/208/digits-plan.json) before scoring the official test file. The canonical JSON digest of the registration is `721152ff353a0150d7b2cbba90813292a816bf925dfe9320544a7fe26457c55b`. The pretty-printed JSON file has a different raw file hash.

Each test used two repeats at batch sizes 1, 32 and 127. A question contributed one outcome per output and seed. Repeats and batch sizes did not multiply the question count.

| Seed | Output | Original correct | Edited correct | Fixed | Lost | Decision |
|---|---|---:|---:|---:|---:|---|
| 813 | Left | 1,548 | 1,737 | 198 | 9 | Blocked |
| 813 | Right | 1,596 | 1,746 | 164 | 14 | Blocked |
| 2,971 | Left | 1,554 | 1,740 | 190 | 4 | Blocked |
| 2,971 | Right | 1,599 | 1,751 | 161 | 9 | Blocked |
| 5,039 | Left | 1,552 | 1,739 | 195 | 8 | Blocked |
| 5,039 | Right | 1,610 | 1,751 | 154 | 13 | Blocked |
| **Total** | **10,782 decisions** | **9,459** | **10,464** | **1,062** | **57** | **No promotion** |

The [results](evidence/208/digits-results.json) include before/after influence measurements, sampled loss IDs, per-output evidence digests and source comparisons. Interventions changed one stream at a time. Both directions showed new dependence. The selected checkpoints contained 6,531, 6,677 and 6,893 nonzero cross-connections respectively. The source coefficients remained fixed. New inputs reached the other stream inside the computation.

The results establish useful cross-stream information on this task. They do not establish reasoning, imagination or new independent sensory abilities. The comparison gives each side additional visual evidence. It does not isolate the advantage of a specific fusion architecture over all full-image baselines. The 10,782 decisions reuse images across outputs and seeds. Treat the 1,797 images and shared writers as dependent observations. The test losses are evidence against a no-regression claim. Keep the score phase separate from tuning.

### Reproduce

Use [halves.py](examples/halves.py) with NumPy, PyTorch, ONNX and ONNX Runtime. Obtain the unmodified [official dataset ZIP](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip). Verify the two input hashes in the script. Use a new project and scoring directory.

```text
python examples/halves.py prepare ../digits.zip ../Digits
python examples/halves.py score ../digits.zip ../Digits --registration YOUR_PRINTED_DIGEST --output ../DigitsResults
```

Use the registration value printed by **your** prepare step. A different library version, floating-point implementation or generated artifact can change an identity. Keep those differences visible. The archive includes aggregate results, identifiers and the reproduction program. It excludes the raw dataset and full answer files.

### Replay on two engines

We copied the three registered branches and evaluated both outputs in a disconnected Microsoft Edge worker using ONNX Runtime Web 1.31.1. We compared each recording with its native CPU report under the original panel. The final run required the same hashed panel, input order and request bytes for every pass. Every repeated prediction, case grade and gain or loss ID matched. Graded bake was refused for all six reports.

The [cross-runtime record](evidence/208/browser-results.json) contains **129,384 observations**. This count includes two checkpoints per output, six output and seed combinations, three batch sizes, two repeats and 1,797 test inputs. The same images recur. In 122,196 of the 129,384 aligned top-two score pairs, at least one score differed. The largest absolute difference was about 0.000005722. The graph executions agreed on the decisions in this test. The numbers were not bit-identical.

An earlier transport test exposed a source of misleading comparisons. JavaScript converted some integer-valued floats to integers. The digit predictions matched, but the panel identities no longer did. We changed the interface to send the original JSON form text to the shared parser. The results above are from the later run after verifying both panel and request identities.

To reproduce from the original experiment folders, use the same registration ID from your prepare step.

```text
python examples/browser_transfer.py ../Digits ../DigitsResults ../Digits.workspace.zip --registration YOUR_PRINTED_DIGEST
```

Open the private ZIP in the [offline browser](BROWSER.md). Choose a project and **Evidence**. Select **Native left** or **Native right**, choose **Repeat this test**, check the selected `output`, then run and name the browser recording. Choose the native report and compare it with your new report. Repeat for the remaining outputs and seeds. Export a private workspace and open it on desktop to recheck the comparison. Keep each runtime's report separate. Neither runtime can substitute its own results for replay of the other's report.

## A native text model without its editor

We worked on a local copy of [FLAN-T5 base](https://huggingface.co/google/flan-t5-base/tree/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2), a 247,577,856-parameter encoder-decoder. The [record](evidence/208/flan.json) contains hashes and aggregate results. It contains no parameters from that checkpoint.

In the [first test](examples/verify_flan.py), we multiplied the query projection in the first encoder block by 16. We then scaled the key projection in the same block by the reciprocal. The dot product can remain unchanged under these two rescalings. They were chosen analytically. The first checkpoint tests whether the measurement can detect a difference before the paired change.

We reopened the history and evaluated 12 prompts at batch sizes 1 and 4, twice per layout. Changing only the query matrix affected all 48 recorded score sequences. Four observations of one prompt changed answer. A sequence ending in 2, 4, 6, 8 received 4 and then 6. Neither earned credit. After the second edit all 48 answers, token sequences, stopping conditions and recorded top scores matched the originals. Both endpoints scored 6/12. This equivalence exercise explicitly required zero gains.

The verified export changed all 589,824 entries in each targeted matrix, left the remaining 280 tensors untouched and recovered all six input files byte for byte. An [independent reader](examples/verify_generation.py) loaded separate copies of just the original and baked model folders. Native Transformers reported a possible tie between the input embedding and output head. We verified that both remained distinct and all 282 stored tensors matched the native state. We compared 12 additional prompts in two batch layouts with ordinary greedy generation. The output IDs and full generation score digests matched within and across the two tested CPU environments. The test does not establish output equality for arbitrary prompts or hardware.

## When a wording rule hides a loss

The [teaching experiment](examples/teach_tickets.py) uses the same base but a different edit. We supplied 36 hand-written support tickets from three teams and 20 unrelated prompts as anchors. The teacher updated 4,608 values in six output rows. It erased none. First-token training accuracy increased from 27/36 to 36/36. We checked actual free generation on 24 other tickets and 16 unrelated prompts. Every answer was generated twice at both batch sizes 1 and 8. The generator received the task and text, with no answer key or restricted output vocabulary.

Under the original short-answer key, the ticket score rose from 13/24 to 19/24. Five gains passed the strict repeated checks. One baseline response and one translation exceeded eight generated tokens and required review. The recorded test did not qualify the edit for a graded export.

Some earlier correct responses took the form “Reply A”. The strict key rejected them. Trying that wording in [Review grading](WORKBENCH.md#review-grading) showed **three losses** where “Reply A” became “B”. Under the additional wording, the ticket totals changed from 17/24 to 20/24. This diagnostic was designed after seeing the answers. It cannot approve the model. The 16 unrelated prompts stayed at 7 correct. A wrong temperature answer changed its wording.

We next used 12 different tickets under all six assignments of the three letters to the teams, twice at widths 4 and 12. When the correct letter moved, the score fell from 46/48 to 45/48. Across all six arrangements, 11/12 original and 10/12 edited tickets remained entirely correct. The 72 arrangements are related variants of 12 inputs. **We withheld the ticket edit.** The simple projected training update did not preserve all the earlier behavior.

The first diagnostic used descriptive IDs. The local Transformers runner passes only prompt text to the tokenizer. A custom worker could also inspect IDs, so the supplied ticket trial uses opaque IDs and a mixed order. These are synthetic tasks with known training and evaluation splits. They do not establish performance on real customer messages.

### Run the text checks

Use fresh output directories outside the installation. Start in the source folder. Use a local copy containing the six pinned input files in [verify_flan.py](examples/verify_flan.py). For the independent command, use another Python environment containing Transformers, PyTorch and SafeTensors. The other commands use Workshop. CPU bundles include a matching interpreter under `Runtime` in the parent folder.

```text
python examples/verify_flan.py MODEL TRIAL
python -I examples/verify_generation.py MODEL TRIAL/Bake/model independent.json
python examples/teach_tickets.py MODEL TICKETS
python workshop.py audit-grades TICKETS/observations.json --show-answers
python examples/teach_tickets.py MODEL TICKETS --counterbalance
python workshop.py audit-grades TICKETS/counterbalance/observations.json
```

## Native-format checks

The following were local, disposable trials. See [native checks](evidence/208/native.json) for the recorded counts and hashes. The external reference packages MLX, bitsandbytes and Diffusers are separate from the three CPU bundles. Install them in a compatible test environment if repeating the comparisons.

| Exercise | Result | What this checks |
|---|---|---|
| [PEFT](examples/verify_adapters.py) | [18 adapter configurations](evidence/208/adapters.json), 48 updated tensors, 3 batch widths, largest absolute difference 1.43 × 10⁻⁶, 18 exact file recoveries | NumPy-only editor with ordinary PyTorch inference after disconnecting the adapter. [Details and limitations](ADAPTERS.md) |
| [PyTorch ZIP](examples/verify_torch_zip.py) | 8 tensors in 3 shards, 3 edits, 0 mismatches on native reload, 5 files recovered exactly | A NumPy-only Python 3.10 editor between a PyTorch writer and reader |
| [Diffusers pipeline](examples/verify_pipeline.py) | 217 tensors, 6 files, 765 of 768 output values changed, 0 mismatches against equivalent native changes | Two component edits, a seeded forward pass and byte recovery on a tiny random network |
| [MLX](examples/verify_mlx.py) | 2, 3, 4, 5, 6 and 8-bit trials, 7 native changes each, exact recovery, maximum recorded output difference about 4.18 × 10⁻⁶ | CPU quantization, packing, native output comparison and final reload |
| [bitsandbytes](examples/verify_bnb.py) | 12 trials covering NF4 and FP4 with and without compressed statistics, 0 decoded mismatches and all recoveries exact | Independent CPU codebook behavior on generated layers |

```text
python examples/verify_pipeline.py
python examples/verify_torch_zip.py --editor PATH_TO_NUMPY_ONLY_PYTHON
python examples/verify_mlx.py ../MlxTrial
python examples/verify_bnb.py
```

### Larger files

The [disposable compatibility records](evidence/208/roundtrip.json) aggregate local Strata probes. One nonzero value per available storage family was changed, baked on a private copy and restored. Inkling 2 Mini SQ-10 covered 6,844 tensors in 10,471,526,400 bytes and eight stored changes. The Qwen 4 **MTP component** with its linked table covered 541 tensors, 375,230,729 bytes across two files and four stored changes. The recovery patch payloads were 391 and 313 bytes respectively. These figures exclude indexes, the baked files and working space.

Independent layer scans found exactly the expected eight and four sign changes. See [Inkling layer counts](evidence/208/atlas-inkling.json) and [MTP layer counts](evidence/208/atlas-mtp.json). The cached passes reused unmodified storage. These trials measured physical storage and reversal only. They contain no language-quality grades and cannot establish behavior on the full Qwen network.

## Efficiency and failure checks

**Dense direction screen.** [compare_sweeps.py](examples/compare_sweeps.py) compared shared propagation with ordinary independent CPU evaluations. The models were synthetic seven-layer paths. Each timing is based on five trials, using a single thread. The speed ratio is the median direct time divided by the median shared time. Neither timing includes loading a large production model or a complete quality campaign.

| Shape | Linear | ReLU | Tanh | Decision mismatches |
|---|---:|---:|---:|---:|
| [384 wide](evidence/208/path-384.json), 97 candidates, 12 cases | 15.94× | 1.47× | 1.51× | 0 |
| [1,024 wide](evidence/208/path-1024.json), 129 candidates, 8 cases | 20.84× | 2.94× | 2.50× | 0 |

The widest tanh test changed zero class decisions. It provides a weak test of classification boundaries, even though scores were compared numerically. Separate [stress tests](tests/test_portable_path_sweep.py) include near ties, deliberate prediction corruption, transposed tied weights and full replay. The [storage checks](tests/test_portable_projection.py) include a coupled codebook with no joint representation of two individually attainable values, an actual zero scale, malformed inputs, a forced prediction failure and independent whole-tensor encoding.

**Batch staging.** [Eight siblings on a 48 MiB weight](evidence/208/staging.json) took a median 2.947 seconds separately versus 0.852 seconds together on the measured host. The revision IDs matched. Disk, memory and change locality affect this comparison.

**Prefix prefill.** [42 timing pairs](evidence/208/prefix.json) used a newly initialized four-layer decoder. Every selected token matched across these trials. Logits were not bit-identical. The maximum measured difference was about 4.77 × 10⁻⁷. The remaining work after prefill was about 5.59 ms faster at the median, but including prefill cost about 2.19 ms **more** overall. This is useful only where earlier work overlaps time that was already available. It cannot support a blanket latency or exact arithmetic claim.

**Partial attribution.** [Exhaustive small checks](evidence/208/credit.json) compared 32,805 three-switch interval results against independent enumeration. A sparse run returned intervals for 4,096 switches given four observations. Returning an interval efficiently does not make it narrow. Unmeasured interactions can leave several explanations consistent with all observations.

```text
python examples/compare_sweeps.py --width 384 --count 97 --cases 12 --repetitions 5
python examples/compare_sweeps.py --width 1024 --count 129 --cases 8 --repetitions 5
python examples/compare_batches.py --mib 48 --changes 8 --repeats 3
python examples/measure_prefix.py ../PrefixTiming.json
python examples/partial_credit.py
python -m unittest discover -s tests -p test_portable_study.py
```

## Specifications and reference implementations

- For checkpoint layout and interpretation see the [SafeTensors reader](https://raw.githubusercontent.com/huggingface/safetensors/main/safetensors/src/tensor.rs), [PyTorch serialization notes](https://docs.pytorch.org/docs/stable/notes/serialization.html), [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [GGML quantizers](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-quants.c) and [Flax serialization](https://github.com/google/flax/blob/main/flax/serialization.py).
- Packed weight interpretation was checked against [AutoGPTQ](https://raw.githubusercontent.com/AutoGPTQ/AutoGPTQ/main/auto_gptq/nn_modules/qlinear/qlinear_cuda.py), [AutoAWQ](https://raw.githubusercontent.com/casper-hansen/AutoAWQ/main/awq/utils/packing_utils.py), [MLX quantization](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html), [fine-grained FP8](https://huggingface.co/docs/transformers/en/quantization/finegrained_fp8) and the [bitsandbytes reference](https://raw.githubusercontent.com/bitsandbytes-foundation/bitsandbytes/main/bitsandbytes/functional.py). A format family can contain several incompatible layouts.
- Native graph and inference references include the [TensorFlow Lite schema](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/mlir/lite/schema/schema.fbs), [TensorFlow.js model IO](https://github.com/tensorflow/tfjs/tree/master/tfjs-core/src/io), [ONNX DequantizeLinear](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html), [OpenVINO serialization](https://docs.openvino.ai/2024/api/ie_python_api/_autosummary/openvino.serialize.html) and [Diffusers pipeline loading](https://huggingface.co/docs/diffusers/en/using-diffusers/loading).

See the [reproduction checks](tests/test_portable_study.py) for the assertions connecting aggregate counts, registration and script identity. The [migration index](PORTS.md) documents which earlier assets were retained or replaced. Keep the release checksum and a new experiment's full records when drawing conclusions about another model.
