# Turn an adapter into ordinary weights

[Start](README.md) · [Model formats](FORMATS.md) · [Workflows](WORKBENCH.md) · [Example check](examples/verify_adapters.py)

Use this when a model already has an extra set of trained factors and you want a copy that runs without them. The input must be the **exact base used for training** or an intentionally chosen parent. Matching tensor names and shapes cannot establish that provenance. Use the native model and original adapter as a reference before you discard either one.

## From Live Surgery

1. Copy a compatible base checkpoint and a separate adapter folder to **Model and data inputs**. Keep the complete base directory together if you need its configuration or tokenizer. A PEFT folder should contain `adapter_config.json` and `adapter_model.safetensors`.
2. Open the base project. Select the desired parent in the top bar. Choose **Live Surgery → Merge adapter**. In the source field enter the adapter path relative to Inputs.
3. Choose **Review mapping**. Check every source, destination, operation, rank, scale and orientation. An identity row means that the importer recognized an exact no-op. Staging still has to test actual storage precision. A reviewed plan is bound to the base, parent, mapping, settings and input digests. Review again if you change them.
4. Choose **Stage checkpoint**. Check the storage report for erased and collateral changes. A tensor with no surviving intended change stops the commit. Preserve the history. You can disconnect the source adapter after a successful stage.
5. Run representative prompts, native test vectors and protected examples. Check for losses in individual cases. At **Finalize**, bake the selected branch into a fresh folder. Reopen its `model` directory with the stock model loader, with adapter loading off. Keep the revision and receipt. For additional protection you can include private byte recovery.

An ordinary bake materializes the edits in the destination tensors. It preserves their supported storage type. A graph requiring new parameters, different routing or a different architecture needs a [structural project](FORMATS.md#whole-model-changes) or a native conversion.

## From a terminal

Use `workshop.cmd` or `./workshop.sh` in the corresponding CPU bundle in place of `python workshop.py`. Begin with a new history, or reuse an existing history for that exact base. Preview can initialize a history but creates no checkpoint.

```text
python workshop.py lora ../Base ../History ../Adapter --preview
python workshop.py lora ../Base ../History ../Adapter --expect PLAN_SHA256
python workshop.py history ../History --deep
python workshop.py bake ../Base ../History REVISION ../Trial --weights-only --with-recovery
python workshop.py verify-bake ../Trial
```

Replace `PLAN_SHA256` with the printed `plan_sha256`. Replace `REVISION` with the new revision ID. Include the same `--map`, `--strength` and `--parent` options on both calls if used. The trial export is ungraded. For a release, [evaluate and replay](WORKBENCH.md#grade-answers) the model against your actual quality criteria. A precision report alone cannot establish equivalent behavior.

For a standalone file such as a pair of ordinary `fc.lora_A` and `fc.lora_B` matrices, pass `--scale` equal to the forward multiplier, unless Workshop scale metadata is present. For PEFT, supply the entire directory. The importer reads the configured rank, alpha and supported flags. `--strength 1` applies the full result. For example, `--strength 0.25` interpolates a quarter of the way from the selected parent to the full merged value, including any saved head and bias. Changing the strength creates a new experimental model.

## How weights are matched

The importer tests literal module names with or without the standard PEFT prefixes. It considers the logical weight, the packed weight and the bare name. Multiple matches fail. It never selects the first matrix with a convenient shape. If you supply `--map mapping.json`, map **every source module** with the name as stored in the adapter. For the browser put the same object under `targets` in Settings. Here is an illustrative mapping for a differently named encoder.

```json
{
  "base_model.model.encoder.q": {"target":"blocks.0.query.weight","bias":"blocks.0.query.bias","transpose":false},
  "base_model.model.encoder.v": "blocks.0.value.weight"
}
```

An explicit `transpose` refers to the final logical tensor exposed by Workshop. Omitting it permits the importer to account for supported packed input-first layouts. For nonstandard names with a companion bias, supply that name explicitly. Be especially careful with square projections, weight sharing and fused tensors. Supply one-to-one semantic matches. A folder of factors contains no proof of equivalence between architectures.

## Supported static operations

| Input | Weight computation at full strength |
|---|---|
| Linear LoRA, rsLoRA | Add the B times A product with alpha divided by rank or by its square root. Literal scale and rank suffixes are checked. |
| Embedding LoRA | Transpose the product into the vocabulary-by-feature layout. |
| Convolutional LoRA | Combine a spatial input factor and pointwise output factor. The resulting channel and kernel dimensions must match. |
| DoRA | Add the configured direction and normalize over the logical input dimensions. Apply one magnitude per output. A zero-length direction fails. |
| IA³ | Multiply the marked feedforward inputs or the remaining outputs by the learned gains. Output gains also apply to the companion bias when present. |
| LoHa | Reconstruct the two factors, take their elementwise product and add the scaled result. |
| LoKr | Form a Kronecker product of supported full or decomposed factors, reshape and add the scaled result. |
| Saved modules and bias | Replace declared simple weight and bias tensors. An additive LoRA B bias instead contributes a scaled shift to an existing bias. |

The lower-level `fold` recipe operation exposes these rules for numerical arrays from other runtimes. For example, this multiplies the two output rows of a two-output matrix by 1.10 and 0.90. Add an analogous operation on its bias if you intend to scale the entire output of an affine layer.

```json
{"edits":[{"op":"fold","rule":"gain_output","target":"classifier.weight","params":{"gain":[1.10,0.90]}}]}
```

The [kernel implementation](workshop_core/fold.py) lists the precise accepted dimensions and parameter keys. A source can be a finite array or a local file reference with an optional `sha256`. Stage only plans you understand. Supply adequate memory for the factors, entire replacement tensors and any whole-target operations. Eligible matrices stream in tiles. Transposed normalized products, convolution kernels and several non-contiguous layouts can require the full tensor.

### Limits

Inference uses the selected base and fixed parameters. This path assumes standard PEFT semantics with stochastic training features disabled. It covers specific factor layouts and settings. Dynamic invocation, routing changes, trainable token tables, unsupported grouped kernels, overlapping assignments, missing factors, conflicting bias updates, transformed-base initialization without conversion and unknown tensor suffixes need another path. A custom implementation can change the semantics of familiar parameter names. Compare against the native runtime. Inspect quantization separately because a packed export can differ from a floating-point adapter calculation.

For a different adapter, use its native implementation to obtain a before and after state, then use [Live Surgery](WORKBENCH.md#use-live-surgery-from-python) to check and record the changed values. If the graph changed, export a complete candidate and use a structural project.

## Reproduce an independent inference check

Run `python examples/verify_adapters.py --editor PATH_TO_NUMPY_ONLY_PYTHON` from the extracted source. Omit `--editor` to use the current interpreter in a fresh subprocess. The producer and reference reader use PyTorch, SafeTensors and PEFT. The editor uses only NumPy and Workshop. All networks and inputs are generated locally. The program checks that the adapter had a measurable effect, moves its files away, bakes each candidate, loads the result into a fresh network, compares output arrays for three batch widths and checks exact file recovery.

See the [measured results](evidence/208/adapters.json) and [failure checks](tests/test_portable_absorb.py). The reference used PEFT 0.22.0. The [checkpoint guide](https://huggingface.co/docs/peft/en/developer_guides/checkpoint), [LoRA and DoRA guide](https://huggingface.co/docs/peft/en/developer_guides/lora), [IA³](https://huggingface.co/docs/peft/en/package_reference/ia3), [LoHa](https://huggingface.co/docs/peft/en/package_reference/loha) and [LoKr](https://huggingface.co/docs/peft/en/package_reference/lokr) explain the source formats and implementation families. Check your installed version before relying on new variants.
