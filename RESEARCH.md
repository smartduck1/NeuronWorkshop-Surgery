# Neuron Workshop | Research scripts

**Published by Hohasha**

These 110 additional scripts share 28 dependencies with Neuron Workshop 210.2. The collection covers model repair, transfer, prediction, plasticity and streaming. Use the source bundle below to get the dependencies and matching Chain Trace module together.

[Download source](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/main/Hohasha-Workshop-Research-and-History.zip?download=true) · [Offline search](https://huggingface.co/datacrunch/NeuronWorkshop-Surgery/resolve/main/Workshop-Explorer.html?download=true) · [Setup and testing](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/STUDIES.md) · [Core library](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/TOOLS.md) · [History](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/HISTORY.md)

From the extracted folder, run `python Research/research.py --help` to list workflows. Try `python Research/research.py test` for offline checks.

| Area | Files |
|---|---:|
| [Plasticity studies](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/RESEARCH.md#plasticity-studies) | 7 |
| [Research scripts](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/RESEARCH.md#research-scripts) | 97 |
| [Streaming studies](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/RESEARCH.md#streaming-studies) | 6 |

## Plasticity studies

| Source | Purpose or symbols |
|---|---|
| [audit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/lab/audit.py) | Check the trial records and print all test-set means |
| [combined.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/lab/combined.py) | Factor the effect of binary feedback out of old-label replay and teacher retention |
| [feedback.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/lab/feedback.py) | Synthetic reactions to a fixed proposal stream |
| [routes.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/lab/routes.py) | Repack every revision separately |
| [test_lab.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/lab/test_lab.py) | CPU sanity checks, independent of the text archive |
| [transfer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/lab/transfer.py) | Repeat the local-feedback test with an independent corpus pair and matched vote controls |
| [votes.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/lab/votes.py) | Treat a rejection as a probability constraint |

## Research scripts

| Source | Purpose or symbols |
|---|---|
| [bake_retention.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/bake_retention.py) | Write a separate experimental T5 checkpoint |
| [bench_preview.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/bench_preview.py) | Measure nonlinear edit forecasts against actual joint changes to a trained hidden and output layer |
| [blind.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/blind.py) | Freeze the candidate list first |
| [bridge_replay.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/bridge_replay.py) | Load the packed matrices over the cautious parent and run stock T5 without uncompressed repair deltas |
| [challenge.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/challenge.py) | Harder faults and an independent linear algebra control with the same memory budget |
| [challenge_alarm.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/challenge_alarm.py) | Independent title evidence for cases where the internal teacher agrees with a bad edit |
| [check_search.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/check_search.py) | Independently execute every precommitted intervention on a disposable model, then grade all outcomes |
| [classify.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/classify.py) | Offline four-way topic inference from an independently baked T5 directory |
| [closed_loop.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/closed_loop.py) | End-to-end replay of the selective, thresholded changes across every familiar panel |
| [coherence.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/coherence.py) | Disambiguate coherent faults by checking short sets of encoder columns against the residual |
| [conserved.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/conserved.py) | Learn one answer distribution, then read gain and loss probabilities for every proposed edit |
| [continuation_inputs.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/continuation_inputs.py) | New character-level challenge for the five previous reader checkpoints |
| [cross_audit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cross_audit.py) | Compare real generated outputs, stable wins, failures and forecasts on independent repeated runs |
| [cross_conflicts.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cross_conflicts.py) | Find the smallest incompatible set of success requirements among measured checkpoints |
| [cross_control.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cross_control.py) | Compare all 24 numeric questions after giving answer-first instructions and a larger budget |
| [cross_gguf.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cross_gguf.py) | CPU lab for direct GGUF scale edits |
| [cross_interaction.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cross_interaction.py) | Retrospective token interaction bounds for four greedy runs, including censored top-two probabilities |
| [cross_predict.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cross_predict.py) | Forecast first token changes using only the baseline and two isolated weight edits |
| [cross_receipt.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cross_receipt.py) | Record local evidence ordering and hashes |
| [cross_suite.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cross_suite.py) | Fresh short-answer problems |
| [cross_value.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cross_value.py) | Before observing the combined edit, compare isolated answers by behavior, agreement and token margin |
| [cycle_audit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cycle_audit.py) | Independently rebuild the union of protected successes and score two previously sealed panels |
| [cycle_fit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cycle_fit.py) | Repair one shared pair of matrices with trace-specific rival margins and a hard union of protected outputs |
| [cycle_hotspots.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cycle_hotspots.py) | Reinstate original row-column pairs in memory and test the same perturbation on every cached panel |
| [cycle_inputs.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cycle_inputs.py) | Further titles from disjoint reserves |
| [cycle_replay.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cycle_replay.py) | Lock scores before revealing either test key, then replay the actual three-step correction through full T5 |
| [cycle_witness.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cycle_witness.py) | Link historical losses and retained gains to isolated matrix interventions and counterfactual channel reversals |
| [cycles.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/cycles.py) | Five successive width changes |
| [deep_bench.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/deep_bench.py) | Precommit multiblock previews and compare against ordinary full passes through a second copy |
| [deep_data.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/deep_data.py) | Pinned models and deterministic headline splits |
| [deep_fit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/deep_fit.py) | Train deltas through cached decoder suffixes |
| [deep_grade.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/deep_grade.py) | Reveal topic labels only after verifying a common forecast manifest for both unseen splits |
| [deep_predict.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/deep_predict.py) | Score proposed transformer weight changes from a frozen capture, then record actual end-to-end logits |
| [depth_probes.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/depth_probes.py) | Read the frozen transformer's internal states for independent topic evidence, with no held-out labels |
| [dory_modes.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/dory_modes.py) | Compare answer modes on the same GPU with a fixed two-loop Dory checkpoint |
| [dory_trials.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/dory_trials.py) | Isolated CPU trial for the local Dory llama.cpp runtime with controlled loop counts |
| [expand_guards.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/expand_guards.py) | Protect the union of previously correct decisions with an active set of score inequalities |
| [expanded_replay.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/expanded_replay.py) | Validate the full 5,933 decisions on a fresh copy of the T5 parent |
| [fetch.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/fetch.py) | Retrieve only the public research corpus and check its pinned digest |
| [foresight.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/foresight.py) | Offline preflight ledger, model reconstruction and end-to-end reproduction commands |
| [fresh_decisions.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/fresh_decisions.py) | Lock predicted choices and risk distributions on titles excluded from every fitted component of this trial |
| [inhibit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/inhibit.py) | Only inhibit overcorrection |
| [joint_capture.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/joint_capture.py) | Cache the inputs immediately before the final feed-forward gate for coupled matrix repair |
| [joint_causes.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/joint_causes.py) | Post-test attribution for a coupled edit |
| [joint_fit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/joint_fit.py) | Fit two existing FFN matrices, then solve remaining multiclass inequalities in the new feature space |
| [joint_replay.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/joint_replay.py) | Freeze the coupled update and compare to stock execution |
| [last_grade.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/last_grade.py) | Grade sealed forecasts |
| [lexical_check.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/lexical_check.py) | Train an independent headline reference, using only the disjoint remainder of the training split |
| [margin_repair.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/margin_repair.py) | Solve multiclass margin constraints inside the existing final FFN output projection |
| [pair_audit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/pair_audit.py) | Check every attribution, guard, forecast lock and fresh score using standard Python |
| [pair_baselines.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/pair_baselines.py) | Replay both historical checkpoints on the new headlines, without collecting labels |
| [pair_fit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/pair_fit.py) | Repair one shared pair of matrices with trace-specific rival margins and a hard union of protected outputs |
| [pair_inputs.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/pair_inputs.py) | Take non-overlapping T5 development, calibration and evaluation slices, without their labels |
| [pair_rollback.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/pair_rollback.py) | Turn local counterfactuals into shared weight edits and measure the other answers each would break |
| [pair_scan.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/pair_scan.py) | Predict joint decisions and failure probabilities for unseen input rows without changing the model |
| [pair_stock.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/pair_stock.py) | Replay the one fixed patch through stock T5, in another batch size |
| [pair_trace.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/pair_trace.py) | Four interventions, per-channel contributions and replayable reversals at the last ReLU layer |
| [pair_transfer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/pair_transfer.py) | Independent publisher test |
| [pair_verify.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/pair_verify.py) | Test forecasts via direct dense suffix interventions |
| [precision_bridge.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/precision_bridge.py) | Pack both final matrices at four bits and bake a fitted low-rank correction when loading them |
| [precision_guard.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/precision_guard.py) | Measure round-off damage and rescue selected incoming rows and outgoing columns as a pair |
| [prefix_risk.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/prefix_risk.py) | Forecast new next-character wins and regressions using held-apart continuation counts |
| [preview_cli.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/preview_cli.py) | Forecast weight changes to two ordinary PyTorch linear layers from a SafeTensors capture |
| [prospective.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/prospective.py) | Precommit a search over decoder interventions |
| [qwen_trials.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/qwen_trials.py) | Replay the Q4 lab comparison in an existing trusted local Strata Live Surgery installation |
| [reason_grade.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/reason_grade.py) | Grade observed answers without running model-supplied Python |
| [reason_import.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/reason_import.py) | Convert native clean-state trials to a small replayable JSON ledger |
| [reason_suite.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/reason_suite.py) | A fresh set of independent, checkable problems |
| [recovery.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/recovery.py) | Cross-check fitting results, causal probes, unseen panels, repair attempts and scoped expert records |
| [relay.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/relay.py) | A bounded, one-expert-at-a-time shared draft experiment with explicit requests and scoped writes |
| [repair_capture.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/repair_capture.py) | Cache exact last-block features for margin repair, keeping answer labels out of the forward pass |
| [repair_path.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/repair_path.py) | Trace first score crossings on a line between FFN weights |
| [repair_verify.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/repair_verify.py) | Precompute all repaired choices before verifying the weight update on full passes in different batches |
| [replay.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/replay.py) | Recover all intermediate weights from the prior single-growth confirmation study |
| [replicate.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/replicate.py) | Freeze the chosen settings on every remaining untouched headline |
| [research.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/research.py) | One local entry point for Workshop, streaming, plasticity, growth and repair |
| [resolution.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/resolution.py) | Replay the stored parent of every cycle at one-update resolution with paired timings |
| [retention_audit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/retention_audit.py) | Inspect and verify protection, answer-level alarms and the separate Dory and Qwen experiments offline |
| [stress.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/stress.py) | Evaluate internal recovery without giving the model the original values or locations |
| [sweep_validate.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/sweep_validate.py) | Verify every additional headline proposal through the stock decoder |
| [switch_forecast.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/switch_forecast.py) | Grade-free inference for an old/new score pair |
| [test_adaptation.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/test_adaptation.py) | Regression and failure-mode tests for self-repair, causal traces, model handoffs and evidence |
| [test_forecast.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/test_forecast.py) | Exercise forecast purity, nonlinear crossings, interventions, eligibility controls and audit logic |
| [test_pair.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/test_pair.py) | Independent checks for interaction arithmetic, local attribution and honest risk scoring |
| [test_precision_guard.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/test_precision_guard.py) | Rounding and rollback arithmetic in small controlled residual layers |
| [test_research.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/test_research.py) | Tests for growth, interventions, collision handling and deployed forward passes |
| [test_retention.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/test_retention.py) | Small offline checks of goal coverage, margin repair, tracing and executable grading |
| [test_transfer.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/test_transfer.py) | Check grading, incompatibility witnesses, and mixed forecasts without loading a foundation model |
| [test_transform.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/test_transform.py) | Offline tests of the cache, prediction algebra, controls and prefix counts |
| [third_trial.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/third_trial.py) | Freeze all topic forecasts on a third set of documents before grading any of them |
| [trace_review.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/trace_review.py) | Learn a review order from past edit outcomes, then compare at equal review budgets without changing any answers |
| [transfer_probe.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/transfer_probe.py) | Distill latent class evidence into small readouts of frozen T5 activations |
| [transform_audit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/transform_audit.py) | Replay the transformer experiments or check the packaged numerical evidence entirely offline |
| [transformer_cascade.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/transformer_cascade.py) | Functional T5 previews from the first affected block, with encoder dependencies and cache invalidation |
| [transformer_cli.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/transformer_cli.py) | Preview a local T5 edit on fixed prefixes |
| [verify_joint.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/verify_joint.py) | Run all joint interventions through the full exported network |
| [witness.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/witness.py) | Independent recurrent evidence for screening risky interventions on unfamiliar prefixes |

## Streaming studies

| Source | Purpose or symbols |
|---|---|
| [audit.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/stream/audit.py) | Audit matching T5 experiment and fresh-process reports |
| [branchflow.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/stream/branchflow.py) | Causal row streaming for a single batch-one, bias-free FP32 projection |
| [cold.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/stream/cold.py) | Split export and fresh-process inference without the original six matrices |
| [experiment.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/stream/experiment.py) | Run T5-small greedy decoding with physical FP32 page reads in six projections |
| [fetch_example.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/stream/fetch_example.py) | Download only the pinned public T5-small example to a new or verified folder |
| [test_branchflow.py](https://github.com/smartduck1/NeuronWorkshop-Surgery/blob/main/Research/stream/test_branchflow.py) | No network or trained model required |
