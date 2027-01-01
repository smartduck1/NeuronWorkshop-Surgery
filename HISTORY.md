# Neuron Workshop | Historical tools

**Published by Hohasha**

These 713 indexed Python files cover earlier versions of model editing, checkpoint comparisons, signal processing and evaluation. They include tests, shared modules and alternative revisions. Some revisions need their original external runtime, a compatible model or recorded results.

[Download source](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/main/Hohasha-Workshop-Research-and-History.zip?download=true) · [Offline search](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/main/Workshop-Explorer.html?download=true) · [Setup and testing](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/STUDIES.md) · [Core library](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md) · [Research](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/RESEARCH.md)

For a first comparison, see [merge effects](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_interactions.py) and [regressions between revisions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_rescue.py).

| Area | Files |
|---|---:|
| [Chain Trace](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#chain-trace) | 15 |
| [Checkpoint comparisons](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#checkpoint-comparisons) | 7 |
| [Checkpoints 187](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#checkpoints-187) | 11 |
| [Dory Flow 198](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-flow-198) | 39 |
| [Dory Flow 198 studies](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-flow-198-studies) | 41 |
| [Dory Mind 195](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-mind-195) | 31 |
| [Dory Prism 199](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-prism-199) | 34 |
| [Dory Prism 199 studies](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-prism-199-studies) | 35 |
| [Dory Sense 196](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-sense-196) | 28 |
| [Dory Studio 194](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-studio-194) | 22 |
| [Dory World 197](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-world-197) | 39 |
| [Dory World 197 studies](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-world-197-studies) | 40 |
| [Dory grafts 200](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-grafts-200) | 21 |
| [Dory paths 193](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#dory-paths-193) | 20 |
| [Factor algebra](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#factor-algebra) | 7 |
| [Joint voice 192](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#joint-voice-192) | 23 |
| [Live edits 190](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#live-edits-190) | 43 |
| [Model audits 188](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#model-audits-188) | 33 |
| [Model comparisons](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#model-comparisons) | 31 |
| [Model merging 191](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#model-merging-191) | 32 |
| [Native benchmarks](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#native-benchmarks) | 4 |
| [Native experiments](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#native-experiments) | 56 |
| [Plasticity and retention](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#plasticity-and-retention) | 14 |
| [Repair lab](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#repair-lab) | 31 |
| [Research revisions](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#research-revisions) | 14 |
| [Weight storage](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md#weight-storage) | 10 |

## Chain Trace

| Source | Purpose or symbols |
|---|---|
| [prepare_native.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/prepare_native.py) | Build a research-only Q4 probe in a fresh source copy |
| [test_chaintrace.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/test_chaintrace.py) | Regression checks for the dependency-free tools, including malformed comparisons |
| [test_review.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/test_review.py) | CaseTest |
| [wsp_archive_trace.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_archive_trace.py) | Verify archived prompt IDs, decodes and grades, then locate disagreements in each order |
| [wsp_causebook.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_causebook.py) | Summarize same-prefix intervention evidence |
| [wsp_chaintrace.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_chaintrace.py) | Compare matched token runs and follow capability losses along a checkpoint tree |
| [wsp_compensate.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_compensate.py) | Search outside a conflicting edit set with recombined weight groups |
| [wsp_follow.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_follow.py) | When a reserve exposes a loss, open a new branch |
| [wsp_intervene.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_intervene.py) | Reversible token, residual and weight interventions |
| [wsp_math_review.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_math_review.py) | Extra proofs for full checkable answers |
| [wsp_probe_case.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_probe_case.py) | Trace your own controlled Qwen prompts against any reversible coda recipe |
| [wsp_q4_trace.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_q4_trace.py) | Offline Qwen native experiment driver |
| [wsp_review_run.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_review_run.py) | Separate mathematical audit |
| [wsp_validate_weights.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_validate_weights.py) | Freeze a single direct weight recipe, rebuild bytes, then compare it with C7 in the same engine |
| [wsp_view.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Chain/wsp_view.py) | Build an offline checkpoint import for the viewer |

## Checkpoint comparisons

| Source | Purpose or symbols |
|---|---|
| [wsp_attribution.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Next/wsp_attribution.py) | Decompose paired changes across a complete checkpoint factorial, including hidden losses and repairs |
| [wsp_gain.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Next/wsp_gain.py) | Compute when fixed-feature weight edits improve, preserve or lose labeled answers |
| [wsp_gate.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Next/wsp_gate.py) | Freeze baseline evidence and test later checkpoints for missing measurements, concentration and regressions |
| [wsp_history.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Next/wsp_history.py) | Append-only, content-addressed checkpoint history and per-case regression tracing |
| [wsp_impact.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Next/wsp_impact.py) | Attribute wins and regressions by source recording and checkpoint across one or more branches |
| [wsp_rescue.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Next/wsp_rescue.py) | Compare alternate checkpoints |
| [wsp_store.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Next/wsp_store.py) | Clone an append-only vault into a fresh location, sharing identical ONNX tensor payloads |

## Checkpoints 187

| Source | Purpose or symbols |
|---|---|
| [challenge.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/challenge.py) | New examples for five effect types, with closed-form answers |
| [wsp_attribution.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_attribution.py) | Decompose paired changes across a complete checkpoint factorial, including hidden losses and repairs |
| [wsp_fingerprint.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_fingerprint.py) | Choose a minimum set of recordings distinguishing known model behaviors, allowing corrupted observations |
| [wsp_gain.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_gain.py) | Compute when fixed-feature weight edits improve, preserve or lose labeled answers |
| [wsp_gate.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_gate.py) | Freeze baseline evidence and test later checkpoints for missing measurements, concentration and regressions |
| [wsp_history.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_history.py) | Append-only, content-addressed checkpoint history and per-case regression tracing |
| [wsp_impact.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_impact.py) | Attribute wins and regressions by source recording and checkpoint across one or more branches |
| [wsp_interactions.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_interactions.py) | Separate merge gains from losses, using both parent replays on the same answers |
| [wsp_pool.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_pool.py) | Share model tensors, suites and predictions across independent histories while keeping original names |
| [wsp_rescue.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_rescue.py) | Compare alternate checkpoints |
| [wsp_store.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Checkpoints187/wsp_store.py) | Clone an append-only vault into a fresh location, sharing identical ONNX tensor payloads |

## Dory Flow 198

| Source | Purpose or symbols |
|---|---|
| [base198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/base198.py) | Shared setup and local experiment paths |
| [bind198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/bind198.py) | Fit a signed agreement check on question representations, then seal it before final probes |
| [compile198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/compile198.py) | Write the final revision with a new header and checked, equal-sized tensor substitution |
| [contrast198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/contrast198.py) | Trace the two most competitive tokens on the frozen and the edited path |
| [cross198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/cross198.py) | Local gradient repair of mixed-outcome questions with projection back into one physical weight |
| [demo198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/demo198.py) | Drive the real sample ingress in real time |
| [desk198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/desk198.py) | Local voice and text console |
| [dissect198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/dissect198.py) | Standin · assemble · collection · run |
| [donate198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/donate198.py) | donate |
| [evaluate198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/evaluate198.py) | Cold-check all old cases, then evaluate new cases |
| [filter198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/filter198.py) | Distill speech confidence from the donor's recurrent gates using disjoint speakers and environment folds |
| [finalcheck198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/finalcheck198.py) | Prove the packaged routes run on the final weights and exercise the live loop without opening local devices |
| [fit_clock198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/fit_clock198.py) | blind · unrelated · ridge · classify · fit |
| [gallery198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/gallery198.py) | Build a completely offline, inspectable answer trace from recorded paired trials |
| [guard198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/guard198.py) | All paired answers and final branch identities are mandatory |
| [hear198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/hear198.py) | source · filterbank · load_ear · hear · probe |
| [judge198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/judge198.py) | Minimum-norm confidence calibration |
| [load198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/load198.py) | load_flow |
| [map198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/map198.py) | Extract model states and counterfactual responses |
| [model198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/model198.py) | Dory with recurrent arithmetic, concurrent speech detection and time-aware interventions |
| [noise198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/noise198.py) | mono · battery |
| [numbers198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/numbers198.py) | Compiled arithmetic inside block 19 |
| [pack198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/pack198.py) | Append a verified new set of tensors to a fresh parent copy |
| [phrases198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/phrases198.py) | Training language and disjoint tests |
| [probenoise198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/probenoise198.py) | Compare onset policies on recorded speech, environmental sounds, null inputs and generated voices |
| [repair198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/repair198.py) | visual_cases · prior · decode · reverse · run |
| [resolve198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/resolve198.py) | Refit confidence, seal weights, replay all controls and then test on a new sample |
| [sensor198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/sensor198.py) | Check the actual transplanted detector on all folds in the confidence sweep, including the extra commands |
| [smoke198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/smoke198.py) | Exercise the real app and model over their local pipe |
| [stream198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/stream198.py) | A cancellable, bounded duplex session |
| [stress198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/stress198.py) | Different recordings and independent poses |
| [sweep198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/sweep198.py) | Select the strongest noise filter that keeps detector hits on the validation set |
| [test_numbers198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/test_numbers198.py) | battery |
| [tests198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/tests198.py) | Fast offline safety and routing tests |
| [time198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/time198.py) | pooled · Chronology · Routed · load_clock |
| [upgrade198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/upgrade198.py) | upgrade |
| [witness198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/witness198.py) | diagnosis |
| [worker198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/worker198.py) | Run the combined network behind the local desktop client using private parent-child pipes |
| [wsp_flow198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_flow198.py) | Dory Flow experiments |

## Dory Flow 198 studies

| Source | Purpose or symbols |
|---|---|
| [archive198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/archive198.py) | Local study and executable source snapshot |
| [base198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/base198.py) | Shared setup and local experiment paths |
| [bind198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/bind198.py) | Fit a signed agreement check on question representations, then seal it before final probes |
| [compile198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/compile198.py) | Write the final revision with a new header and checked, equal-sized tensor substitution |
| [contrast198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/contrast198.py) | Trace the two most competitive tokens on the frozen and the edited path |
| [cross198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/cross198.py) | Local gradient repair of mixed-outcome questions with projection back into one physical weight |
| [demo198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/demo198.py) | Drive the real sample ingress in real time |
| [desk198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/desk198.py) | Local voice and text console |
| [dissect198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/dissect198.py) | Standin · assemble · collection · run |
| [donate198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/donate198.py) | donate |
| [evaluate198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/evaluate198.py) | Cold-check all old cases, then evaluate new cases |
| [filter198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/filter198.py) | Distill speech confidence from the donor's recurrent gates using disjoint speakers and environment folds |
| [finalcheck198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/finalcheck198.py) | Prove the packaged routes run on the final weights and exercise the live loop without opening local devices |
| [fit_clock198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/fit_clock198.py) | blind · unrelated · ridge · classify · fit |
| [gallery198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/gallery198.py) | Build a completely offline, inspectable answer trace from recorded paired trials |
| [guard198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/guard198.py) | All paired answers and final branch identities are mandatory |
| [hear198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/hear198.py) | source · filterbank · load_ear · hear · probe |
| [judge198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/judge198.py) | Minimum-norm confidence calibration |
| [load198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/load198.py) | load_flow |
| [map198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/map198.py) | Extract model states and counterfactual responses |
| [model198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/model198.py) | Dory with recurrent arithmetic, concurrent speech detection and time-aware interventions |
| [noise198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/noise198.py) | mono · battery |
| [numbers198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/numbers198.py) | Compiled arithmetic inside block 19 |
| [pack198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/pack198.py) | Append a verified new set of tensors to a fresh parent copy |
| [phrases198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/phrases198.py) | Training language and disjoint tests |
| [polish198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/polish198.py) | Local gradient repair of mixed-outcome questions with projection back into one physical weight |
| [probenoise198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/probenoise198.py) | Compare onset policies on recorded speech, environmental sounds, null inputs and generated voices |
| [repair198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/repair198.py) | visual_cases · prior · decode · reverse · run |
| [resolve198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/resolve198.py) | Refit confidence, seal weights, replay all controls and then test on a new sample |
| [sensor198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/sensor198.py) | Check the actual transplanted detector on all folds in the confidence sweep, including the extra commands |
| [smoke198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/smoke198.py) | Exercise the real app and model over their local pipe |
| [stream198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/stream198.py) | A cancellable, bounded duplex session |
| [stress198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/stress198.py) | Different recordings and independent poses |
| [sweep198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/sweep198.py) | Select the strongest noise filter that keeps detector hits on the validation set |
| [test_numbers198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/test_numbers198.py) | battery |
| [tests198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/tests198.py) | Fast offline safety and routing tests |
| [time198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/time198.py) | pooled · Chronology · Routed · load_clock |
| [upgrade198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/upgrade198.py) | upgrade |
| [witness198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/witness198.py) | diagnosis |
| [worker198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/worker198.py) | Run the combined network behind the local desktop client using private parent-child pipes |
| [wsp_flow198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/wsp_flow198.py) | Dory Flow experiments |

## Dory Mind 195

| Source | Purpose or symbols |
|---|---|
| [audit195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/audit195.py) | Raw-photo replay |
| [augment195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/augment195.py) | Development-only language augmentation |
| [base195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/base195.py) | Shared setup and local experiment paths |
| [cases195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/cases195.py) | Only the brief and the object inventory are sent to the planner |
| [challenge195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/challenge195.py) | New paired interventions that keep the mean of object coordinates constant |
| [curriculum195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/curriculum195.py) | Offline teacher and sealed splits |
| [fit195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/fit195.py) | Offline supervision and independent validation for the internal pathway |
| [gallery195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/gallery195.py) | Build an offline evidence viewer |
| [inner195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/inner195.py) | A recurrent, differentiable placement path |
| [inspect195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/inspect195.py) | A separate image-space evaluator |
| [language195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/language195.py) | Capture actual native hidden states |
| [learn_thought195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/learn_thought195.py) | Learn from scattered arrangements independently of the held-out language and rendering tests |
| [loop195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/loop195.py) | Record a complete draft and revision from the native Dory LM |
| [measure195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/measure195.py) | Pixel-only checks, external to Dory |
| [mind195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/mind195.py) | DoryMind experiment |
| [pack195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/pack195.py) | Compile a new checkpoint |
| [propose195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/propose195.py) | The host writes coordinates |
| [repair195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/repair195.py) | Fit a compact constrained transport edit with a metric penalizing drift in the already working feature space |
| [reserve195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/reserve195.py) | reserve |
| [score_challenge195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/score_challenge195.py) | score |
| [sensitivity195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/sensitivity195.py) | Post-hoc sensitivity analysis across every scene |
| [sight195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/sight195.py) | Learn a pixel reader and shape checks from the training pairs of the parent generator |
| [test195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/test195.py) | Holdout checks with the actual physical checkpoint |
| [tests195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/tests195.py) | Offline regression checks for recurrent placement, intervention controls, artifact isolation and evidence |
| [text195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/text195.py) | Capture actual native hidden states |
| [thought195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/thought195.py) | Write the internal visual state into a language residual |
| [trace195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/trace195.py) | Trace exact competition between image-answer tokens before common normalization |
| [train195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/train195.py) | Offline supervision and independent validation for the internal pathway |
| [try195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/try195.py) | Use the local, integrated checkpoint on a single self-contained brief |
| [verify195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab195_mind/verify195.py) | End-to-end cold-load verification of the compiled file |
| [wsp_mind195.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_mind195.py) | DoryMind recurrent imagery, photo surgery, causal checks and diagnostics |

## Dory Prism 199

| Source | Purpose or symbols |
|---|---|
| [art199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/art199.py) | compose · run |
| [audit199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/audit199.py) | Enforce per-answer retention and verify each frozen comparison, without loading the network |
| [base199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/base199.py) | Shared setup and local experiment paths |
| [bridge199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/bridge199.py) | Closed-form transfer from actual Dory hidden states |
| [capture199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/capture199.py) | obtain · run |
| [colors199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/colors199.py) | Spatial question checks |
| [confirm199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/confirm199.py) | Shared setup and local experiment paths |
| [conflicts199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/conflicts199.py) | Post-hoc test of color to color interventions on the real cached scene states |
| [conversation199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/conversation199.py) | Exercise real concurrent model inference with recorded synthetic input and a silent playback clock |
| [desk199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/desk199.py) | Local voice and text console |
| [dream199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/dream199.py) | Render one image from a user's brief or an original prompt sampled by Dory |
| [field199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/field199.py) | A learned coordinate decoder for an entire frame |
| [fit199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/fit199.py) | draw · assets · fit |
| [gallery199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/gallery199.py) | A static, offline gallery of the actual checkpoint outputs including the misses |
| [holdout199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/holdout199.py) | Fresh wording, paired counterfactuals and on-checkpoint replication of all promoted patches |
| [lab199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/lab199.py) | Run ablations separately or in one session on the identical loaded network |
| [lex199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/lex199.py) | Token-level evidence from Dory's embedding matrix on a small training vocabulary |
| [load199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/load199.py) | load_prism |
| [memo199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/memo199.py) | run |
| [model199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/model199.py) | All learned parameters are registered inside one Dory checkpoint |
| [optic199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/optic199.py) | Latent-space spatial binding |
| [pack199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/pack199.py) | Append a verified new set of tensors to a fresh parent copy |
| [prompts199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/prompts199.py) | Training language and independent queries |
| [refine199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/refine199.py) | refine_time · run |
| [release199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/release199.py) | Load the verified immutable parent and apply the selected reversible intervention in memory |
| [replay199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/replay199.py) | Compare every earlier answer on matched internal states |
| [smoke199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/smoke199.py) | Exercise the real app and model over their local pipe |
| [stream199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/stream199.py) | Concurrent voice rendering, prefix recognition and text generation with stale-turn cancellation |
| [tests199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/tests199.py) | Offline tests for release evidence, spatial controls, token changes and audio scheduling |
| [trainfield199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/trainfield199.py) | Synthetic supervision only |
| [tune199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/tune199.py) | Small, named, reversible interventions on the image and language branches |
| [worker199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/worker199.py) | Run the combined network behind the local desktop client using private parent-child pipes |
| [zoom199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab199_prism/zoom199.py) | Causal intervention on the learned spatial attention weights |
| [wsp_prism199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_prism199.py) | Dory Prism experiments |

## Dory Prism 199 studies

| Source | Purpose or symbols |
|---|---|
| [art199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/art199.py) | compose · run |
| [audit199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/audit199.py) | Enforce per-answer retention and verify each frozen comparison, without loading the network |
| [base199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/base199.py) | Shared setup and local experiment paths |
| [bridge199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/bridge199.py) | Closed-form transfer from actual Dory hidden states |
| [capture199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/capture199.py) | obtain · run |
| [colors199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/colors199.py) | Spatial question checks |
| [confirm199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/confirm199.py) | Shared setup and local experiment paths |
| [conflicts199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/conflicts199.py) | Post-hoc test of color to color interventions on the real cached scene states |
| [conversation199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/conversation199.py) | Exercise real concurrent model inference with recorded synthetic input and a silent playback clock |
| [desk199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/desk199.py) | Local voice and text console |
| [dream199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/dream199.py) | Render one image from a user's brief or an original prompt sampled by Dory |
| [field199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/field199.py) | A learned coordinate decoder for an entire frame |
| [fit199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/fit199.py) | draw · assets · fit |
| [gallery199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/gallery199.py) | A static, offline gallery of the actual checkpoint outputs including the misses |
| [holdout199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/holdout199.py) | Fresh wording, paired counterfactuals and on-checkpoint replication of all promoted patches |
| [lab199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/lab199.py) | Run ablations separately or in one session on the identical loaded network |
| [lex199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/lex199.py) | Token-level evidence from Dory's embedding matrix on a small training vocabulary |
| [load199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/load199.py) | load_prism |
| [memo199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/memo199.py) | run |
| [model199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/model199.py) | All learned parameters are registered inside one Dory checkpoint |
| [optic199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/optic199.py) | Latent-space spatial binding |
| [pack199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/pack199.py) | Append a verified new set of tensors to a fresh parent copy |
| [prompts199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/prompts199.py) | Training language and independent queries |
| [refine199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/refine199.py) | refine_time · run |
| [release199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/release199.py) | Load the verified immutable parent and apply the selected reversible intervention in memory |
| [replay199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/replay199.py) | Compare every earlier answer on matched internal states |
| [smoke199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/smoke199.py) | Exercise the real app and model over their local pipe |
| [snapshot199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/snapshot199.py) | Make a verified archive of the experiment and its separate executable and overlay |
| [stream199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/stream199.py) | Concurrent voice rendering, prefix recognition and text generation with stale-turn cancellation |
| [tests199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/tests199.py) | Offline tests for release evidence, spatial controls, token changes and audio scheduling |
| [trainfield199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/trainfield199.py) | Synthetic supervision only |
| [tune199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/tune199.py) | Small, named, reversible interventions on the image and language branches |
| [worker199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/worker199.py) | Run the combined network behind the local desktop client using private parent-child pipes |
| [wsp_prism199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/wsp_prism199.py) | Dory Prism experiments |
| [zoom199.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab199_prism/zoom199.py) | Causal intervention on the learned spatial attention weights |

## Dory Sense 196

| Source | Purpose or symbols |
|---|---|
| [base196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/base196.py) | whisper_source |
| [bench196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/bench196.py) | Frozen held-out data, intervention checks and pose metrics |
| [branch196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/branch196.py) | Compare an isolated language-weight change with the untouched model |
| [capture196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/capture196.py) | Feature capture from real human speech, sound recordings and music |
| [cortex196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/cortex196.py) | Exchange visible and anticipated orientation and acoustic features with Dory's language stream |
| [ears196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/ears196.py) | A continuous early acoustic route |
| [fit_ears196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/fit_ears196.py) | inputs · target · report · fit |
| [fit_exchange196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/fit_exchange196.py) | leading · fit |
| [fit_eye196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/fit_eye196.py) | random_pose · ready · fit |
| [fit_sound196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/fit_sound196.py) | impulse · fit |
| [fit_surface196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/fit_surface196.py) | Three continuous material teachers |
| [fit_turn196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/fit_turn196.py) | Supervised dynamics using analytical rotations only as the training teacher and evaluation reference |
| [grade196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/grade196.py) | One-speaker benchmark using a user-supplied speech recognizer for scoring |
| [inspect196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/inspect196.py) | Verify the audio/video bitstream, tie outputs to model traces, and test acoustic readback |
| [intervene196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/intervene196.py) | Minimal-change response editing with protected directions and reversible installation |
| [links196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/links196.py) | Shared computations |
| [load196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/load196.py) | load_sense |
| [loop196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/loop196.py) | Recurrent view consistency and internal sound synthesis |
| [pack196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/pack196.py) | Append a verified new set of tensors to a fresh parent copy |
| [prompts196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/prompts196.py) | Calibration language is distinct from every evaluation question |
| [repair196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/repair196.py) | Second candidate protects original and previously measured hearing questions, with new unseen context probes |
| [stage196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/stage196.py) | Shared audio, phrase and motion examples on the reloaded checkpoint |
| [surface196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/surface196.py) | The cube is a geometric scaffold |
| [tests196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/tests196.py) | Focused checks for the registration, causal pathways, guards and non-destructive edits |
| [theatre196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/theatre196.py) | Decode the predicted 3D trajectory |
| [use196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/use196.py) | Runtime for DorySense |
| [verify196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab196_sense/verify196.py) | Cold-load the single checkpoint and validate the exact paths and interventions from that instance |
| [wsp_sense196.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_sense196.py) | DorySense recurrent imagery, photo surgery, causal checks and diagnostics |

## Dory Studio 194

| Source | Purpose or symbols |
|---|---|
| [base194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/base194.py) | Shared setup and local experiment paths |
| [check194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/check194.py) | Measure unrestricted vocabulary, half precision ties and retention for each old gain |
| [collect194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/collect194.py) | extract · prepare |
| [external194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/external194.py) | Cross-check generated tracks with the existing local MusiCNN tagger |
| [glyph194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/glyph194.py) | Training only |
| [hear194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/hear194.py) | Same delayed-code generator used for audio likelihood classification |
| [live194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/live194.py) | Embed the chosen repair in the existing readout and verify from raw pixels |
| [motion194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/motion194.py) | Count closed ring interiors on paired, decoded films at several brightness thresholds |
| [music194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/music194.py) | Dory text-state conditioning for a donated music decoder, sampled synthesis and inverse likelihood scoring |
| [pack194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/pack194.py) | Single-file compilation for research use |
| [pair194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/pair194.py) | Evaluate complementary pairs from saved class-score deltas |
| [play194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/play194.py) | Render a structured scene, inspect an image, synthesize a style or listen to a local WAV |
| [qa194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/qa194.py) | Independent video decode and Windows OCR checks using the saved visual frames |
| [release194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/release194.py) | Build a local results viewer and archive |
| [repair194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/repair194.py) | Keep complementary wins by fitting a constrained correction to the existing final transport matrix |
| [reserve194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/reserve194.py) | reserve |
| [scalar194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/scalar194.py) | Forecast the RMS change of ten photo logits |
| [scene194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/scene194.py) | Structured scene inference |
| [studio194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/studio194.py) | DoryStudio · load_studio |
| [tests194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/tests194.py) | Fast graph invariants and evidence checks |
| [visual194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab194_studio/visual194.py) | Use only training colors and outlines to inspect the spatial layout of new icon combinations |
| [wsp_studio194.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_studio194.py) | Local launcher for DoryStudio, editable links, replay and forecasting |

## Dory World 197

| Source | Purpose or symbols |
|---|---|
| [base197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/base197.py) | Shared setup and local experiment paths |
| [base197_live.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/base197_live.py) | Bounded fetcher for an official public traffic video stream |
| [capture197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/capture197.py) | Decode the same side-view camera for all drops |
| [check_games197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/check_games197.py) | models |
| [deeper197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/deeper197.py) | Try a second, larger beam on every miss |
| [echo197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/echo197.py) | A second, temporal-only pathway |
| [fall197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/fall197.py) | Visual-only prediction of future movement and impact spectra using the shared language weights |
| [fit_echo197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/fit_echo197.py) | model_at · learn |
| [fit_fall197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/fit_fall197.py) | Object-family holdout with a sealed camera prefix |
| [fit_future197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/fit_future197.py) | batch_context · train |
| [fit_revision197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/fit_revision197.py) | proposals · planes_at · infer · fit |
| [fit_transfer197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/fit_transfer197.py) | batch_context · train |
| [future197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/future197.py) | Direct RGB predictions from visual history, a predicted acoustic state and a shared Dory layer |
| [games197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/games197.py) | Reversible puzzle mechanics |
| [gate197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/gate197.py) | Mandatory combined check for the 197 repair |
| [least197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/least197.py) | Minimum-norm rewrite |
| [live197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/live197.py) | Predict future visual activity and place a label before seeing the future |
| [load197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/load197.py) | load_world |
| [online197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/online197.py) | Run prospective public-stream checks after model freeze |
| [pack197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/pack197.py) | Append a verified new set of tensors to a fresh parent copy |
| [plan197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/plan197.py) | Learn a cost-to-go from near-goal states |
| [report197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/report197.py) | Build a self-contained viewer out of recorded evidence |
| [rescue197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/rescue197.py) | Repair 196 by satisfying whole-direction constraints, without a question switch at inference |
| [revise197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/revise197.py) | Learn a local update from prior observations and two imagined futures |
| [select197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/select197.py) | Preserve good edits while minimizing changes to unrelated questions on new wordings |
| [shield197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/shield197.py) | Preserve good edits while minimizing changes to unrelated questions on new wordings |
| [short197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/short197.py) | Generalization check on duration-excluded clips |
| [start197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/start197.py) | Shared setup and local experiment paths |
| [test_echo197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/test_echo197.py) | Second study on the same families plus duration-excluded clips as an independent sample |
| [test_fall197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/test_fall197.py) | Evaluate and retain the complete test distribution |
| [test_future197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/test_future197.py) | Save forecasts before evaluating |
| [test_revision197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/test_revision197.py) | Save forecasts before evaluating |
| [test_transfer197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/test_transfer197.py) | Save forecasts before evaluating |
| [tests197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/tests197.py) | Offline, CPU-only instrument checks, including invalid input and agreement with independent puzzle mechanics |
| [trace197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/trace197.py) | Locate changes along a weight edit and test dependence on predicted pose without changing the observed pose |
| [transfer197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/transfer197.py) | Learn which patches can transport appearance to a future site |
| [use197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/use197.py) | Run one user-selected recording or puzzle against the complete revised local checkpoint |
| [verify197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/verify197.py) | Cold reload, equality with all saved predictions and branch-level retention checks |
| [world197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab197_world/world197.py) | Routes from the integrated checkpoint |

## Dory World 197 studies

| Source | Purpose or symbols |
|---|---|
| [base197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/base197.py) | Shared setup and local experiment paths |
| [base197_live.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/base197_live.py) | Bounded fetcher for an official public traffic video stream |
| [capture197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/capture197.py) | Decode the same side-view camera for all drops |
| [check_games197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/check_games197.py) | models |
| [deeper197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/deeper197.py) | Try a second, larger beam on every miss |
| [echo197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/echo197.py) | A second, temporal-only pathway |
| [fall197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/fall197.py) | Visual-only prediction of future movement and impact spectra using the shared language weights |
| [fit_echo197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/fit_echo197.py) | model_at · learn |
| [fit_fall197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/fit_fall197.py) | Object-family holdout with a sealed camera prefix |
| [fit_future197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/fit_future197.py) | batch_context · train |
| [fit_revision197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/fit_revision197.py) | proposals · planes_at · infer · fit |
| [fit_transfer197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/fit_transfer197.py) | batch_context · train |
| [future197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/future197.py) | Direct RGB predictions from visual history, a predicted acoustic state and a shared Dory layer |
| [games197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/games197.py) | Reversible puzzle mechanics |
| [gate197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/gate197.py) | Mandatory combined check for the 197 repair |
| [least197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/least197.py) | Minimum-norm rewrite |
| [live197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/live197.py) | Predict future visual activity and place a label before seeing the future |
| [load197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/load197.py) | load_world |
| [online197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/online197.py) | Run prospective public-stream checks after model freeze |
| [pack197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/pack197.py) | Append a verified new set of tensors to a fresh parent copy |
| [plan197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/plan197.py) | Learn a cost-to-go from near-goal states |
| [report197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/report197.py) | Build a self-contained viewer out of recorded evidence |
| [rescue197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/rescue197.py) | Repair 196 by satisfying whole-direction constraints, without a question switch at inference |
| [revise197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/revise197.py) | Learn a local update from prior observations and two imagined futures |
| [select197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/select197.py) | Preserve good edits while minimizing changes to unrelated questions on new wordings |
| [shield197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/shield197.py) | Preserve good edits while minimizing changes to unrelated questions on new wordings |
| [short197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/short197.py) | Generalization check on duration-excluded clips |
| [start197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/start197.py) | Shared setup and local experiment paths |
| [test_echo197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/test_echo197.py) | Second study on the same families plus duration-excluded clips as an independent sample |
| [test_fall197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/test_fall197.py) | Evaluate and retain the complete test distribution |
| [test_future197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/test_future197.py) | Save forecasts before evaluating |
| [test_revision197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/test_revision197.py) | Save forecasts before evaluating |
| [test_transfer197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/test_transfer197.py) | Save forecasts before evaluating |
| [tests197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/tests197.py) | Offline, CPU-only instrument checks, including invalid input and agreement with independent puzzle mechanics |
| [trace197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/trace197.py) | Locate changes along a weight edit and test dependence on predicted pose without changing the observed pose |
| [transfer197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/transfer197.py) | Learn which patches can transport appearance to a future site |
| [use197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/use197.py) | Run one user-selected recording or puzzle against the complete revised local checkpoint |
| [verify197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/verify197.py) | Cold reload, equality with all saved predictions and branch-level retention checks |
| [world197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/world197.py) | Routes from the integrated checkpoint |
| [wsp_world197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/World197/wsp_world197.py) | DoryWorld experiments |

## Dory grafts 200

| Source | Purpose or symbols |
|---|---|
| [audit200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/audit200.py) | Independent CPU verification |
| [bake200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/bake200.py) | Materialize a standalone sensory Dory |
| [base200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/base200.py) | The archived Dory Prism branch is read-only |
| [capture200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/capture200.py) | prompts · text_batches · dataset · capture · run |
| [chain200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/chain200.py) | Replay one failing code prefix under a factorial intervention on three sets of weights |
| [check200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/check200.py) | Retention tests on text, teacher-forced arithmetic and complete generated code |
| [compare200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/compare200.py) | Paired arms with a single frozen host and exact rollback between fits |
| [fit200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/fit200.py) | Calibrate on the training split |
| [gallery200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/gallery200.py) | Self-contained viewer of all paired questions |
| [host200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/host200.py) | load_host |
| [literal200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/literal200.py) | Full rectangular submatrices copied from paired donor neurons |
| [panel200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/panel200.py) | Two disjoint CIFAR photos and an actual Speech Commands recording per decision |
| [probe200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/probe200.py) | Measure modality survival, layer separation and loss of left-right binding without test data |
| [rescue200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/rescue200.py) | Contrast ablation with retaining a second copy of selected native responses |
| [series200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/series200.py) | variant · dev |
| [splice200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/splice200.py) | Direct editing of five existing Dory tensors per site |
| [steady200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/steady200.py) | Refit only the ordinary SiLU gates that open on unrelated language |
| [stimulus200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/stimulus200.py) | Raw pixels and sampled sound to a single state |
| [trial200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/trial200.py) | Freeze evaluation arms first |
| [try200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab200_graft/try200.py) | Pass raw photo files and a WAV to the baked model |
| [wsp_graft200.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_graft200.py) | Local Dory graft experiments |

## Dory paths 193

| Source | Purpose or symbols |
|---|---|
| [base193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/base193.py) | tick · log |
| [capture193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/capture193.py) | Record Dory layer visits and CLIP image, class and full-text features |
| [confirm193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/confirm193.py) | Reopen one physical file and recompute the second panel from pixels, reserve grid from text, and a spoken label |
| [data193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/data193.py) | Stratified non-overlapping CIFAR-10 benchmark |
| [experiment193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/experiment193.py) | Search on validation inputs |
| [explore193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/explore193.py) | Try paths on a photo or labeled validation panel |
| [fresh193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/fresh193.py) | Second photo replication, with new test rows excluded from the discovery, controls and original test |
| [impact193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/impact193.py) | Estimate which physical edits need inspection |
| [model193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/model193.py) | Independent DorySight loader |
| [pack193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/pack193.py) | Stream the parent and new parameters into one independent checkpoint |
| [paint193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/paint193.py) | Dory state pairs to TAESD latents |
| [paths193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/paths193.py) | Causal connections, exact prefix reuse and a batched first-order forecast for the two-pass Dory photo graph |
| [prospective193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/prospective193.py) | Check a saved child against two earlier stages and the vision control on a prospectively reserved third panel |
| [report193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/report193.py) | Package the recorded runs and local viewer |
| [search193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/search193.py) | Two-step search |
| [teach193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/teach193.py) | Synthetic icon teacher for training only |
| [tests193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/tests193.py) | Regression suite for graph constraints, cached branches, rollback and inference |
| [verify193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/verify193.py) | Cross-loop, changed-connection and real parameter tests |
| [vision193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab193_paths/vision193.py) | Frozen CLIP ViT-L/14 vision weights, with intermediate residuals addressable by layer |
| [wsp_paths193.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_paths193.py) | Local launcher for DorySight, editable links, replay and forecasting |

## Factor algebra

| Source | Purpose or symbols |
|---|---|
| [wsp_factors.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Lab/wsp_factors.py) | Shared factor algebra |
| [wsp_fwsp.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Lab/wsp_fwsp.py) | Forward WSP |
| [wsp_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Lab/wsp_lab.py) | Local experiments for the Antigravity WSP toolkit |
| [wsp_precision.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Lab/wsp_precision.py) | Stored-precision port correction and rank-space Qwen4 compilation |
| [wsp_signal_tracer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Lab/wsp_signal_tracer.py) | WSP Connection &amp; Signal Tracing Tool (wsp_signal_tracer.py) |
| [wsp_surgery_doctor.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Lab/wsp_surgery_doctor.py) | Read-only structural, drift and stored-precision checks for local WSP adapters |
| [wsp_surgery_toolkit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Lab/wsp_surgery_toolkit.py) | Adapter interference, joint port recalibration and before/after verification |

## Joint voice 192

| Source | Purpose or symbols |
|---|---|
| [align192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/align192.py) | Fit the residual after the early projection with a joint solve across the two recurrent visits, first layer and final state |
| [common192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/common192.py) | clone · snapshot |
| [compare192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/compare192.py) | Pair reference and second-listener transcripts |
| [compile192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/compile192.py) | Extract and check a local Supertonic donor once |
| [continuous192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/continuous192.py) | Route a digit image or a short spoken digit to waveform samples through a continuous mixture of Dory token embeddings |
| [control192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/control192.py) | Equal-noise donor control |
| [fresh192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/fresh192.py) | Independent paired follow-up |
| [joint192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/joint192.py) | Dory with a speech forward path sharing the existing feed-forward weights |
| [learn192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/learn192.py) | Learn continuous speech conditioning and factor the 100 pointwise channel maps through the host FFN tensors |
| [listen192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/listen192.py) | Independent scored readback |
| [machine192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/machine192.py) | Torch tensor plan for the fused model |
| [pack192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/pack192.py) | Produce an immutable single tensor store carrying both compute paths and the compiled topology |
| [parity192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/parity192.py) | Audit the lowered speech operations against the untouched donor on the same inputs at every stage |
| [render192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/render192.py) | Render live Dory text states to speech through actual tied host weights, using only the compiled checkpoint |
| [repair192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/repair192.py) | Locate and repair drift in tied linear operators after a host edit |
| [report192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/report192.py) | Build the local listening room with paired audio, unfiltered readbacks, pressure tests and repair evidence |
| [scan192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/scan192.py) | Trace tied pathways, separate weight changes from hidden-state drift, and challenge a repair on untouched phrases |
| [second192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/second192.py) | Blind readback of paired WAVs with a second speech recognizer |
| [sense192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/sense192.py) | Speak one digit from an image or WAV |
| [states192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/states192.py) | Trace character identity through early, recurrent and final Dory states without using any speech input |
| [testbed192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/testbed192.py) | Predefined held-out sentence panel, text retention, generated answers and an intervention scan on the combined model |
| [tests192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab192_joint/tests192.py) | CPU regressions for plan execution, cross-layer compensation, grading and safety |
| [wsp_joint192.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_joint192.py) | Local launcher for joint Dory voice and weight-surgery experiments |

## Live edits 190

| Source | Purpose or symbols |
|---|---|
| [test_chaintrace.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab189_chain/test_chaintrace.py) | Regression checks for the dependency-free tools, including malformed comparisons |
| [wsp_causebook.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab189_chain/wsp_causebook.py) | Summarize same-prefix intervention evidence |
| [wsp_chaintrace.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab189_chain/wsp_chaintrace.py) | Compare matched token runs and follow capability losses along a checkpoint tree |
| [code_checks.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/code_checks.py) | A bounded interpreter for short, pure Python functions |
| [code_witness.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/code_witness.py) | Reproduce a failure on smaller valid inputs without editing or re-scoring the original panel |
| [collect.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/collect.py) | Extract only final and matched parent runs, re-tokenize, re-grade and sign the portable receipt |
| [demo.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/demo.py) | Small deterministic example, independent of both native model installations |
| [functional.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/functional.py) | Paired function synthesis benchmark |
| [ink_compare.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/ink_compare.py) | Freeze enrollment by distinct input, then measure both actual checkpoint endpoints before repair |
| [ink_native.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/ink_native.py) | Private, single-writer Strata Inkling adapter session |
| [ink_repair.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/ink_repair.py) | Direct, bounded controller edits fitted only to first-choice margins on development data |
| [ink_selective.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/ink_selective.py) | Fit a matrix in the 32-dimensional controller space, with protection and edit pressures learned from trajectories |
| [length_probe.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/length_probe.py) | Revisit only budget cutoffs, using exact stored profiles and checking the original token prefix |
| [live_results.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/live_results.py) | Offline result verification |
| [live_rubric.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/live_rubric.py) | Frozen whole-answer rules from lab187_repair and lab189_chain, isolated for offline replay |
| [loader_audit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/loader_audit.py) | Load each Inkling file directly in an independent engine |
| [native_q4_base.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/native_q4_base.py) | Offline Qwen native experiment driver |
| [pinpoint.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/pinpoint.py) | Isolate a reproducible Qwen regression with intervention and factorial edit probes |
| [prepare_gates.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/prepare_gates.py) | Extra diagnostic for the learned Inkling controller inputs |
| [prepare_ink.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/prepare_ink.py) | Prepare a private Inkling diagnostics build |
| [prepare_q.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/prepare_q.py) | Extra instrumentation for a private Chain Trace source tree |
| [prepare_reference.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/prepare_reference.py) | Independent Inkling loader |
| [q_native.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/q_native.py) | Byte-checked BF16 Qwen coda updates with fresh per-question state, logging and input probes |
| [q_refine.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/q_refine.py) | Create a separate reserve with no prompt overlap |
| [q_repair.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/q_repair.py) | Fit only the Qwen coda LoRA input factors to teacher actions on the gained prompts |
| [repair.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/repair.py) | Functional regression diagnosis |
| [restore_sources.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/restore_sources.py) | Preview or restore only the pre-existing integrated source files |
| [run_live.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/run_live.py) | Command line shared by Antigravity's native labs and --chain launch paths |
| [test_code.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/test_code.py) | Unit tests for the function runner and hidden inputs, including near misses and unsupported code |
| [test_interactions.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/test_interactions.py) | Real add/undo operations on CPU tensors |
| [test_live.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/test_live.py) | End-to-end live guard regression tests |
| [test_native.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/test_native.py) | Negative controls for score equivalence, rounded preservation, and evidence identity |
| [test_search.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/test_search.py) | Degenerate fit, classification, and portable dispatch tests |
| [test_tx.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/test_tx.py) | Rollback, guard, branch, crash and checkpoint regression tests |
| [visual_report.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/lab190_live/visual_report.py) | Render one self-contained report |
| [local_strata_surgery_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/local_strata_surgery_lab.py) | Live Local Weight Surgery Lab (WeightVersionTree + MultiDirectionArena) running directly |
| [wsp_attention_surgeon.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/wsp_attention_surgeon.py) | Attention Head Spectral Audit, Specialized Training &amp; Surgical Implant Engine (wsp_attention_surgeon.py) |
| [wsp_factors.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/wsp_factors.py) | Shared factor algebra |
| [wsp_live_interactions.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/wsp_live_interactions.py) | Probe co-occurring live edits and undo every trial |
| [wsp_live_surgery.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/wsp_live_surgery.py) | Answer-aware transactions for PyTorch surgery and native Strata profiles |
| [wsp_surgery.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/wsp_surgery.py) | Measure and apply low-rank edits with recoverable anchor checks |
| [wsp_surgery_toolkit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/wsp_surgery_toolkit.py) | Adapter interference, joint port recalibration and before/after verification |
| [wsp_weight_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Live/wsp_tools/wsp_weight_lab.py) | Replayable low-rank edits, paired guards and reversible candidate trials |

## Model audits 188

| Source | Purpose or symbols |
|---|---|
| [handwriting_example.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/handwriting_example.py) | Reproduce a direct model edit with scikit-learn's bundled handwritten digits |
| [test_binary.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/test_binary.py) | Fixtures for read-only packed scans |
| [test_changeatlas.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/test_changeatlas.py) | Synthetic fault tests for the offline Change Atlas |
| [test_channelpath.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/test_channelpath.py) | No files or downloads |
| [test_counteraudit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/test_counteraudit.py) | Differences |
| [test_evidence.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/test_evidence.py) | pack · item · Evidence |
| [test_fieldmap.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/test_fieldmap.py) | box · FieldMap |
| [test_guardedit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/test_guardedit.py) | Negative controls, numeric invariants and full replay tests for direct edits |
| [test_interactions.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/test_interactions.py) | These tests run without any model, corpus or training dependency |
| [wsp_binary.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_binary.py) | Bounds-checked, read-only streaming census of GGUF and local Strata weight files |
| [wsp_changeatlas.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_changeatlas.py) | Build a self-contained, read-only HTML report of multiple layer sweeps and checkpoint histories |
| [wsp_channel.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_channel.py) | Paired channel interventions for an ONNX classifier with a linear head |
| [wsp_channelpath.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_channelpath.py) | Optimise bounded channel fractions between two weight checkpoints |
| [wsp_counteraudit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_counteraudit.py) | Audit additions and losses at the same location, with one-to-one assignment |
| [wsp_density.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_density.py) | Measure stored weight density and energy concentration, including Constant and packed tensors |
| [wsp_edittrace.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_edittrace.py) | Find the first checkpoint, persistent onset and recovery for each case |
| [wsp_evidence.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_evidence.py) | Compare evidence from two checkpoints without equating output drift with damage |
| [wsp_fieldmap.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_fieldmap.py) | Score recognized words against locations, with one-to-one matching |
| [wsp_gapcodec.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_gapcodec.py) | A Korean gap tagger's complete vocabulary |
| [wsp_gapfit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_gapfit.py) | Train a tiny insertion-only tagger with independently replayable epochs |
| [wsp_gapfront.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_gapfront.py) | Non-destructive, domain-constrained search between two spacing checkpoints |
| [wsp_gaptest.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_gaptest.py) | Score frozen gap models on both untouched sources, never using the answers in inference |
| [wsp_guardedit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_guardedit.py) | Fit and audit a bounded, directly edited FP32 ONNX classifier |
| [wsp_history.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_history.py) | Append-only, content-addressed checkpoint history and per-case regression tracing |
| [wsp_interactions.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_interactions.py) | Exact effects of simultaneous edits on the same examples |
| [wsp_marginmap.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_marginmap.py) | Explain a frozen direct classifier edit without training or saving any model |
| [wsp_margintrail.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_margintrail.py) | Track continuous regressions across immutable model checkpoints |
| [wsp_paperfit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_paperfit.py) | Mobile text, contour and substrate estimator with immutable epoch witnesses |
| [wsp_recompose.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_recompose.py) | Exhaust the live layer-group switches in a parent/child checkpoint |
| [wsp_reconcile.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_reconcile.py) | Retain the original recognized lines and use a second view to recover uncovered text only |
| [wsp_scorefold.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_scorefold.py) | Calibrate FP32 classifier probabilities by folding a positive scale into the head |
| [wsp_store.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_store.py) | Clone an append-only vault into a fresh location, sharing identical ONNX tensor payloads |
| [wsp_tillgrade.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/wsp_tillgrade.py) | Separate reading order, recognition, protected fields and visible translations |

## Model comparisons

| Source | Purpose or symbols |
|---|---|
| [test_wsp_evidence.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/test_wsp_evidence.py) | Deterministic offline contract tests for grading, the experiment lock, controls and edit planning |
| [wsp_bounds.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_bounds.py) | Make rigorous partial progress when some component combinations have not completed |
| [wsp_calibrate.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_calibrate.py) | Challenge the decision rule with sham edits, known positives, reversals and clustered duplicates |
| [wsp_capacity.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_capacity.py) | Check available Windows host RAM and NVIDIA VRAM before loading an isolated model |
| [wsp_carryover.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_carryover.py) | Contrast shared session state, WhiteMatter-only resets, all-state resets and a virtual 50 ms step |
| [wsp_check_models.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_check_models.py) | Independently parse every reconstructed adapter and verify selected tensor bytes against both parents |
| [wsp_clock.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_clock.py) | Sweep virtual step times in an isolated, no-reuse Inkling build |
| [wsp_crossrun.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_crossrun.py) | Run a factorial comparison of native Inkling and Qwen checkpoints, over private stdio |
| [wsp_cube.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_cube.py) | Run and decompose a complete 2x2x2 native experiment |
| [wsp_deck.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_deck.py) | Build a preregistered, counterbalanced short-answer experiment with paired perturbations |
| [wsp_equivalence.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_equivalence.py) | A second, constrained semantic grader |
| [wsp_geometry.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_geometry.py) | Measure effective LoRA changes without expanding a dense layer |
| [wsp_health.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_health.py) | Flag unusually slow prompt processing on matched requests, independently of answer correctness |
| [wsp_history.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_history.py) | Append-only, content-addressed checkpoint history and per-case regression tracing |
| [wsp_identify.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_identify.py) | Diagnose known checkpoint behavior from graded answers using a minimum-depth decision tree |
| [wsp_isolate.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_isolate.py) | Prepare an isolated copy of the Inkling CUDA engine for a single-slot carryover experiment |
| [wsp_lineage.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_lineage.py) | Link each measured configuration to every one-step predecessor, including recoveries after a regression |
| [wsp_native.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_native.py) | Run a factorial comparison of native Inkling and Qwen checkpoints, over private stdio |
| [wsp_portability.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_portability.py) | Check which predictions and edit effects survive a change of native build and hardware |
| [wsp_repair.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_repair.py) | Find minimal rollbacks and shortest guard-preserving paths inside a measured checkpoint cube |
| [wsp_replica.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_replica.py) | Run the pinned native evidence on Linux from a staged workspace |
| [wsp_report.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_report.py) | Recompute the evidence package from raw receipts and build the offline dashboard |
| [wsp_review.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_review.py) | Audit uncredited, checkable explanations without editing the frozen test or replacing its scores |
| [wsp_samepanel.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_samepanel.py) | Repeat the isolation panel using the untouched deployed Inkling executable, including normal prompt reuse |
| [wsp_sentinels.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_sentinels.py) | Minimize an early-warning panel while preserving every observed direction along every edit edge |
| [wsp_series.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_series.py) | Execute the locked deck, each arm in its own native process with separate cache |
| [wsp_snapshot.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_snapshot.py) | Create a usable offline review even when only part of the ablation matrix has completed |
| [wsp_splice.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_splice.py) | Rebuild a reversible counterfactual from two parent checkpoints and a small manifest |
| [wsp_transfer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_transfer.py) | Prospective test of the gate-only transplant against both endpoints under fixed V2 routing |
| [wsp_triplets.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_triplets.py) | Probe a model with a question, an equivalent rewrite and a minimal change that requires a new answer |
| [wsp_verdict.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Evidence/wsp_verdict.py) | Replay order-locked native trials |

## Model merging 191

| Source | Purpose or symbols |
|---|---|
| [abstain.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/abstain.py) | Optional conservative classification by independent full-vocabulary agreement and a validation-set margin |
| [bot.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/bot.py) | Operate the teacher for a bounded number of local trials and verify recorded segments on restart |
| [build.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/build.py) | Materialize an isolated BF16 Dory file |
| [directions.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/directions.py) | Verify a search journal and make an offline map of real weight changes, score movements and the first loss for every example |
| [early.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/early.py) | capture |
| [end_to_end.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/end_to_end.py) | Check full-vocabulary predictions and free numeric completions |
| [exchange.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/exchange.py) | Cross-modal loop with the unchanged language head as the only path back to a digit prompt |
| [functional.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/functional.py) | Generate complete functions twice per challenge |
| [media.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/media.py) | Render or read single digits using one checkpoint |
| [melded.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/melded.py) | Open an isolated Dory checkpoint containing the four banks |
| [native.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/native.py) | Official DoryForCausalLM on local files only |
| [negatives.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/negatives.py) | collect |
| [pilot.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/pilot.py) | Local-only, restartable teacher-guided search over Dory's actual weight directions |
| [probe_depth.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/probe_depth.py) | encoded |
| [prove.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/prove.py) | Re-open the selected combined file |
| [read_depth.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/read_depth.py) | profile |
| [record.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/record.py) | Freeze the host up to the editable MLP |
| [relay.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/relay.py) | Test a 10-row vocabulary edit after both loops |
| [relay_data.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/relay_data.py) | Capture post-recurrence states for a second, independent experiment routing media into ordinary vocabulary |
| [stress.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/stress.py) | Blind recognition under stronger perturbations |
| [surgery.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/surgery.py) | Model Frankenstining |
| [teacher.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/teacher.py) | Image and audio feature extractors for synthetic digit tasks |
| [test_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/test_lab.py) | Synthetic operator, numerical, closure, provenance, tamper and atomic rollback tests |
| [through.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/through.py) | Teach the existing final FFN to express image and audio answers through the unchanged language head |
| [transfer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/transfer.py) | Fit an arbitrary dense donor operator into a second safetensors model |
| [trial.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/trial.py) | run |
| [validate.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/validate.py) | Sealed split, blinded forward passes, controls and in-memory exact undo |
| [weave.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/weave.py) | Make a fresh combined file after the final language gate passes simulation |
| [wide.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/wide.py) | Native-width extension of the existing Dory FFN |
| [wsp_frankenstining.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_frankenstining.py) | Local commands for Model Frankenstining |
| [wsp_spectral.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_spectral.py) | Spectral capacity estimates and low-rank export |
| [wsp_vision_transplant.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_vision_transplant.py) | Transfer low-rank vision OV circuits to an existing language layer |

## Native benchmarks

| Source | Purpose or symbols |
|---|---|
| [launch_bench.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/NativeFollowup/launch_bench.py) | Shared setup and local experiment paths |
| [launchq.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/NativeFollowup/launchq.py) | Local lab runner |
| [native_q4_base.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/NativeFollowup/native_q4_base.py) | Offline Qwen native experiment driver |
| [run_native.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/NativeFollowup/run_native.py) | Local optional Qwen4 C7 matrix run |

## Native experiments

| Source | Purpose or symbols |
|---|---|
| [audit_qwen4_layers_and_health.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/audit_qwen4_layers_and_health.py) | Full Qwen4-35B-A3B Diagnostic Audit (audit_qwen4_layers_and_health.py) |
| [inkling_loop_graft.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/inkling_loop_graft.py) | Inkling 2 Loop-Layer Grafting &amp; Per-Layer Sensitivity Harness (inkling_loop_graft.py) |
| [paired.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab187_sweep/paired.py) | Paired correctness and exact sign tests by source clip |
| [wsp_history.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab187_sweep/wsp_history.py) | Append-only, content-addressed checkpoint history and per-case regression tracing |
| [wsp_store.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab187_sweep/wsp_store.py) | Clone an append-only vault into a fresh location, sharing identical ONNX tensor payloads |
| [local_strata_surgery_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/local_strata_surgery_lab.py) | Live Local Weight Surgery Lab (WeightVersionTree + MultiDirectionArena) running directly |
| [local_strata_surgery_round2.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/local_strata_surgery_round2.py) | Round 2 Targeted Surgery Lab based on Round 1 empirical Arena discovery |
| [pack_strata_implants.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/pack_strata_implants.py) | Pack all 5 real cloud-trained Inkling-2-Mini WSP surgical implants (26 source module implants |
| [sweep_v3_layer_graft.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/sweep_v3_layer_graft.py) | Read-only surgical layer-selective graft sweep for Blackwell v3 LoRA on RTX 5000 |
| [wsp_attention_surgeon.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_attention_surgeon.py) | Attention Head Spectral Audit, Specialized Training &amp; Surgical Implant Engine (wsp_attention_surgeon.py) |
| [wsp_automata.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_automata.py) | Looped Weight-Space Co-Processors Bundle (wsp_automata.py) |
| [wsp_backward_goal.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_backward_goal.py) | Backward Clock, Goal-Conditioned Backward Planning &amp; Internal Goal Scratchpad (wsp_backward_goal.py) |
| [wsp_bayes.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_bayes.py) | Bayesian Belief &amp; Causal Intervention Engine in Weight Space (wsp_bayes.py) |
| [wsp_bench.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_bench.py) | 50-Problem Autonomous End-to-End Benchmark Harness (wsp_bench.py) |
| [wsp_bench_hard.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_bench_hard.py) | 40-Problem Hard Math, 3D Spatial, Logic/SAT, Bayesian, Backward-Planning &amp; Computer-Use Benchmark (wsp_bench_hard.py) |
| [wsp_calc.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_calc.py) | Looped Weight-Space Calculator Micromachine (wsp_calc.py) |
| [wsp_circuit_tracer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_circuit_tracer.py) | Causal Circuit Tracer, Logit Lens &amp; Culprit-Column Blame Finder (wsp_circuit_tracer.py) |
| [wsp_cloud_watchdogs.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_cloud_watchdogs.py) | Modular 5-Watchdog Guard Suite (wsp_cloud_watchdogs.py) |
| [wsp_code_drag.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_code_drag.py) | Zero-VRAM Code-Connection Lookup Table + Domain Graph + 5W Grounding + Live I/O DRAG (wsp_code_drag.py) |
| [wsp_coding.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_coding.py) | Coding Weight-Space Co-Processors (wsp_coding.py) |
| [wsp_compiler.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_compiler.py) | High-Level Python-to-Weights Neural Compiler DSL (wsp_compiler.py) |
| [wsp_computer_use_loop.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_computer_use_loop.py) | Adaptive Loop-Until-Done, Live Mid-Loop Token I/O &amp; Dual-Safe Computer-Use Engine (wsp_computer_use_loop.py) |
| [wsp_continuous_runtime.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_continuous_runtime.py) | Continuous Full-Duplex Inner-Loop Cognitive Runtime (wsp_continuous_runtime.py) |
| [wsp_dual_brain_bridge.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_dual_brain_bridge.py) | Zero-Tokenizer Direct Latent Brain-to-Brain Bridge (wsp_dual_brain_bridge.py) |
| [wsp_factors.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_factors.py) | Shared factor algebra |
| [wsp_fastweights.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_fastweights.py) | Active Self-Updating Fast-Weight Plastic Neurons (wsp_fastweights.py) |
| [wsp_fwsp.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_fwsp.py) | Forward WSP |
| [wsp_inkling2_runtime.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_inkling2_runtime.py) | Portable Unified Inkling-2-Mini Cognitive Runtime Loader (wsp_inkling2_runtime.py) |
| [wsp_joint_v3_train.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_joint_v3_train.py) | Joint LoRA trainer |
| [wsp_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_lab.py) | Local experiments for the Antigravity WSP toolkit |
| [wsp_linalg.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_linalg.py) | Looped Weight-Space Linear Algebra, Equation Solver &amp; Statistics ALU (wsp_linalg.py) |
| [wsp_live_interactions.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_live_interactions.py) | Probe co-occurring live edits and undo every trial |
| [wsp_live_surgery.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_live_surgery.py) | Answer-aware transactions for PyTorch surgery and native Strata profiles |
| [wsp_logic.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_logic.py) | Exact Symbolic Logic, Boolean SAT &amp; Constraint Propagation Co-Processor (wsp_logic.py) |
| [wsp_math_engine.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_math_engine.py) | Looped Weight-Space Scientific Math &amp; Graphing Engine (wsp_math_engine.py) |
| [wsp_metacog.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_metacog.py) | Pass-Agreement Metacognition &amp; Dynamic 3x Loop Controller (wsp_metacog.py) |
| [wsp_micro_sim.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_micro_sim.py) | Inner Active Physics Micro-Simulator in Weight Space (wsp_micro_sim.py) |
| [wsp_motherboard.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_motherboard.py) | True IN-LOOP Neural Motherboard (wsp_motherboard.py) for Looped Transformers (Inkling 2) |
| [wsp_numtheory.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_numtheory.py) | Looped Weight-Space Number Theory, Exact Fractions &amp; Symbolic Polynomial ALU (wsp_numtheory.py) |
| [wsp_precision.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_precision.py) | Stored-precision port correction and rank-space Qwen4 compilation |
| [wsp_qwen4_lora_train.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_qwen4_lora_train.py) | Qwen LoRA trainer |
| [wsp_rolling_scratchpad.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_rolling_scratchpad.py) | Adjustable Rolling Thought-Note Scratchpad Weights (wsp_rolling_scratchpad.py) |
| [wsp_router.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_router.py) | Autonomous Neural Motherboard Router &amp; Zero-Activation LLM Bridge (wsp_router.py) |
| [wsp_signal_tracer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_signal_tracer.py) | WSP Connection &amp; Signal Tracing Tool (wsp_signal_tracer.py) |
| [wsp_spatial3d.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_spatial3d.py) | 3D Spatial Awareness, Hippocampal Cognitive Map &amp; 4D Physics Engine (wsp_spatial3d.py) |
| [wsp_surgery.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_surgery.py) | Measure and apply low-rank edits with recoverable anchor checks |
| [wsp_surgery_doctor.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_surgery_doctor.py) | Read-only structural, drift and stored-precision checks for local WSP adapters |
| [wsp_surgery_toolkit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_surgery_toolkit.py) | Adapter interference, joint port recalibration and before/after verification |
| [wsp_time_sense.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_time_sense.py) | Dual-Clock Inner-Loop Sense of Time for Inkling-2-Mini (wsp_time_sense.py) |
| [wsp_tool_lora_train.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_tool_lora_train.py) | Spectral tool-use LoRA trainer |
| [wsp_watchdog.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_watchdog.py) | WSP Reasoning-Loop Watchdog &amp; Closed-Form Anti-Spiral Steering (wsp_watchdog.py) |
| [wsp_weight_classifier.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_weight_classifier.py) | WSP Weight Type Identification &amp; Sorting Tool (wsp_weight_classifier.py) |
| [wsp_weight_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_weight_lab.py) | Replayable low-rank edits, paired guards and reversible candidate trials |
| [wsp_whitematter_train.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_whitematter_train.py) | WhiteMatter Cross-Layer KV-Source Mixing &amp; Top-Down Feedback Adapter (wsp_whitematter_train.py) |
| [wsp_wire_tracer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_wire_tracer.py) | Connected-Wire Circuit Tracer &amp; Anchor-Protected Neuron Targeting (wsp_wire_tracer.py) |
| [wsp_world197.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_world197.py) | DoryWorld experiments |

## Plasticity and retention

| Source | Purpose or symbols |
|---|---|
| [audit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/audit.py) | Check the trial records and print all test-set means |
| [bench.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/bench.py) | Reproducible CPU bench |
| [branchflow.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/branchflow.py) | Causal row streaming for a single batch-one, bias-free FP32 projection |
| [combined.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/combined.py) | Factor the effect of binary feedback out of old-label replay and teacher retention |
| [confirm.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/confirm.py) | Independent text pair and seeds |
| [feedback.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/feedback.py) | Synthetic reactions to a fixed proposal stream |
| [growth.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/growth.py) | Compare widening with disruption, preservation, old-sample replay and local repair |
| [precision.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/precision.py) | Mixed-bit payload, exact unpack verification, and a frozen full-precision teacher |
| [retention.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/retention.py) | Exploratory follow-up |
| [routes.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/routes.py) | Repack every revision separately |
| [test_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/test_lab.py) | CPU sanity checks, independent of the text archive |
| [transfer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/transfer.py) | Repeat the local-feedback test with an independent corpus pair and matched vote controls |
| [votes.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/votes.py) | Treat a rejection as a probability constraint |
| [zone.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/BranchFlow/zone.py) | An isolated feedback experiment for a floating-point output head |

## Repair lab

| Source | Purpose or symbols |
|---|---|
| [test_repair.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/test_repair.py) | CPU regression and fault-injection suite |
| [wsp_bridge.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_bridge.py) | Stress the weakest retained answer before measuring the full development panel |
| [wsp_casebook.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_casebook.py) | Compare stock runs, flag lost wins on exact prompt pairs, and trace per-question changes |
| [wsp_coda.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_coda.py) | Layer- and sublayer-level reversible repairs for the two registered Qwen4 loop parents |
| [wsp_counterexample.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_counterexample.py) | Generate a follow-up from specific failures |
| [wsp_deck.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_deck.py) | Build a preregistered, counterbalanced short-answer experiment with paired perturbations |
| [wsp_dose.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_dose.py) | Interpolate selected BF16 coda tensors in float64 and round once to nearest even |
| [wsp_driver.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_driver.py) | Run a factorial comparison of native Inkling and Qwen checkpoints, over private stdio |
| [wsp_equivalence.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_equivalence.py) | A second, constrained semantic grader |
| [wsp_eval.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_eval.py) | Read-only, CPU-only paired replay |
| [wsp_experiment.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_experiment.py) | Execute isolated model comparisons from locked input suites on an already provisioned machine |
| [wsp_fence.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_fence.py) | Add a model-state boundary per mask to an isolated copy of the experimental Qwen engine |
| [wsp_frontier.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_frontier.py) | Map one-bit sensitivity and reduce edit size |
| [wsp_history.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_history.py) | Append-only, content-addressed checkpoint history and per-case regression tracing |
| [wsp_lineage.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_lineage.py) | Track failures across separate branches of a checkpoint tree without claiming causality |
| [wsp_probes.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_probes.py) | New challenge deck |
| [wsp_proof.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_proof.py) | A separate post-hoc audit for missed mathematical equivalence |
| [wsp_recheck.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_recheck.py) | Prepare or run independent Windows replications without editing launchers or existing weights |
| [wsp_report.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_report.py) | Rebuild the portable interactive report directly from the recorded native trials |
| [wsp_rescue.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_rescue.py) | Map one- and two-group changes around the rare joint pass from the second screen |
| [wsp_response.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_response.py) | Find every observed grade transition, including later reversals, across tested blend strengths |
| [wsp_review.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_review.py) | Audit uncredited, checkable explanations without editing the frozen test or replacing its scores |
| [wsp_scan.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_scan.py) | Design and validate early-exit experiments on coda masks |
| [wsp_scout.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_scout.py) | Qwen-only search driver |
| [wsp_search.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_search.py) | Plan additional counterfactual coda tests |
| [wsp_second.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_second.py) | Shared setup and local experiment paths |
| [wsp_splice.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_splice.py) | Rebuild a reversible counterfactual from two parent checkpoints and a small manifest |
| [wsp_switch.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_switch.py) | Build a search-only Qwen CUDA variant with a controlled, reversible coda switch at position zero |
| [wsp_timefix.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_timefix.py) | Decouple model time from genuine host telemetry |
| [wsp_verdict.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_verdict.py) | Replay order-locked native trials |
| [wsp_witness.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Repair/wsp_witness.py) | Independent verification of tokenizer inputs, decoded outputs, masks and checkpoint bytes |

## Research revisions

| Source | Purpose or symbols |
|---|---|
| [Neuron-Research-Foresight/research.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Foresight/research.py) | One local entry point for Workshop, streaming, plasticity, growth and repair |
| [Neuron-Research-Interactions/bake_retention.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Interactions/bake_retention.py) | Write a separate experimental T5 checkpoint |
| [pair_transfer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Interactions/pair_transfer.py) | Independent publisher test |
| [Neuron-Research-Interactions/research.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Interactions/research.py) | One local entry point for Workshop, streaming, plasticity, growth and repair |
| [Neuron-Research-Recovery/research.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Recovery/research.py) | One local entry point for Workshop, streaming, plasticity, growth and repair |
| [Neuron-Research-Recovery/study.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Recovery/study.py) | Shared experiment inputs, checkpoint ledger and reproducibility contract |
| [Neuron-Research-Retention/bake_retention.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Retention/bake_retention.py) | Write a separate experimental T5 checkpoint |
| [challenge_alarm.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Retention/challenge_alarm.py) | Independent title evidence for cases where the internal teacher agrees with a bad edit |
| [joint_capture.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Retention/joint_capture.py) | Cache the inputs immediately before the final feed-forward gate for coupled matrix repair |
| [joint_fit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Retention/joint_fit.py) | Fit two existing FFN matrices, then solve remaining multiclass inequalities in the new feature space |
| [Neuron-Research-Retention/research.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Retention/research.py) | One local entry point for Workshop, streaming, plasticity, growth and repair |
| [Neuron-Research-System/research.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-System/research.py) | One local entry point for Workshop, streaming, plasticity, growth and repair |
| [Neuron-Research-System/study.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-System/study.py) | Shared experiment inputs, checkpoint ledger and reproducibility contract |
| [Neuron-Research-Transformer/research.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Earlier/Neuron-Research-Transformer/research.py) | One local entry point for Workshop, streaming, plasticity, growth and repair |

## Weight storage

| Source | Purpose or symbols |
|---|---|
| [wsp_delta.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Frontier/wsp_delta.py) | Reversible, hash-bound XOR patches for safetensors with identical payload layouts |
| [wsp_factors.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Frontier/wsp_factors.py) | Shared factor algebra |
| [wsp_fwsp.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Frontier/wsp_fwsp.py) | Forward WSP |
| [wsp_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Frontier/wsp_lab.py) | Local experiments for the Antigravity WSP toolkit |
| [wsp_pack.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Frontier/wsp_pack.py) | Compile the phase edit into a four-bit or eight-bit storage artifact |
| [wsp_precision.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Frontier/wsp_precision.py) | Stored-precision port correction and rank-space Qwen4 compilation |
| [wsp_scale.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Frontier/wsp_scale.py) | Standalone public-data scaling trial |
| [wsp_signal_tracer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Frontier/wsp_signal_tracer.py) | WSP Connection &amp; Signal Tracing Tool (wsp_signal_tracer.py) |
| [wsp_surgery_doctor.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Frontier/wsp_surgery_doctor.py) | Read-only structural, drift and stored-precision checks for local WSP adapters |
| [wsp_surgery_toolkit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Frontier/wsp_surgery_toolkit.py) | Adapter interference, joint port recalibration and before/after verification |

## Restored research tools

Read the [setup and execution guide](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/ADVANCED.md) first. These scripts include optional runtimes and earlier launchers.

| File | Purpose |
| --- | --- |
| [vision_inputs.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Audit188/vision_inputs.py) | Read local OCR vocabularies and normalize text |
| [voicegate198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/Studies/lab198_flow/voicegate198.py) | Speech activity, segmentation and voice filtering |
| [eval_goal_pools_and_mtp.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_goal_pools_and_mtp.py) | Evaluate goal pools and mtp |
| [eval_inkling_v4_and_wm.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_inkling_v4_and_wm.py) | Evaluate inkling v4 and wm |
| [eval_q4_c5_beat_c3_screen.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_q4_c5_beat_c3_screen.py) | Evaluate q4 c5 beat c3 screen |
| [eval_q4_c5_full_28probe.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_q4_c5_full_28probe.py) | Evaluate q4 c5 full 28probe |
| [eval_q4_c6_wm_dbg_ab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_q4_c6_wm_dbg_ab.py) | Evaluate q4 c6 wm dbg ab |
| [eval_q4_c7_rec_dpo_ab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_q4_c7_rec_dpo_ab.py) | Evaluate q4 c7 rec dpo ab |
| [eval_q4_debug_bench.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_q4_debug_bench.py) | Evaluate q4 debug bench |
| [eval_q4_drag_large_repo.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_q4_drag_large_repo.py) | Evaluate q4 drag large repo |
| [eval_q4_h200_surgery.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_q4_h200_surgery.py) | Evaluate q4 h200 surgery |
| [eval_q4_hard_stitch_and_tools.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_q4_hard_stitch_and_tools.py) | Evaluate q4 hard stitch and tools |
| [eval_q4_stitch_project.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_q4_stitch_project.py) | Evaluate q4 stitch project |
| [eval_whitematter_and_loop_surgery.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/eval_whitematter_and_loop_surgery.py) | Evaluate whitematter and loop surgery |
| [harvest_q4_dpo_and_teacher.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/harvest_q4_dpo_and_teacher.py) | Harvest q4 dpo and teacher |
| [freeze.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab191_franken/freeze.py) | Automatically collect local checkpoints and verify a snapshot |
| [voicegate198.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/lab198_flow/voicegate198.py) | Speech activity, segmentation and voice filtering |
| [wsp_anchor.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_anchor.py) | Launch anchor |
| [wsp_connections.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_connections.py) | Launch connect |
| [wsp_count_plan_bench.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_count_plan_bench.py) | Count plan bench |
| [wsp_dpo_bestofn_distill.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_dpo_bestofn_distill.py) | Dpo bestofn distill |
| [wsp_feedback.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_feedback.py) | Launch feedback |
| [wsp_frontier.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_frontier.py) | Launch relay |
| [wsp_frontier_eval.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_frontier_eval.py) | Frontier eval |
| [wsp_gate_repair.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_gate_repair.py) | Launch repair |
| [wsp_imagination.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_imagination.py) | Launch imagine |
| [wsp_live_port.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_live_port.py) | Live port |
| [wsp_qwen4_surgery_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_qwen4_surgery_lab.py) | Qwen4 surgery lab |
| [wsp_recursive_thought_rewriter.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_recursive_thought_rewriter.py) | Recursive thought rewriter |
| [wsp_stability.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_stability.py) | Launch stability |
| [wsp_stress_bench_v2.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_stress_bench_v2.py) | Stress bench v2 |
| [wsp_thinking_lessons.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/History/wsp_tools/wsp_thinking_lessons.py) | Thinking lessons |
