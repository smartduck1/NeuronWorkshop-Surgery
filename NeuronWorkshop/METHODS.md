# What the measurements mean

This page documents the original connection finder. See [the staged wiring guide](WIRING.md) and [the 202 study](RESEARCH.md) for gate refitting, grouped edits and independent checks.

## The Python failure

The full-size research host has two late groups of ten edited feed-forward neurons. Each writes toward one of ten class words in an existing vocabulary. The original edit shared a gate across the ten cells in each group. The failing prompt asked for a stable deduplication function in Python. Both late groups opened and the first emitted word was “truck.” This is a control failure across a group of outputs. The test supplies no evidence for a fixed anatomical “truck quadrant.”

We compared all eight combinations of old and repaired gates at blocks 7, 33 and 34. Repairing either late block restored the first token “def.” Repairing block 7 alone retained “truck.” The first token by itself cannot certify a complete program. The full DorySteady repair reproduced all 16 parent code completions in the prior run.

A second experiment zeroed one outgoing column at a time in block 33, block 34 or both. All 30 results are in the viewer. Silencing the truck column in either block or both produced “frog” on the same prompt. The model still selected a visual class. Correcting the conditions under which the neurons fire was more effective.

## Finding a connection

The ranker measures one-versus-rest activity correlation on a task panel. The protected ratio is the RMS activity on guard examples divided by RMS on the target class. The default ranking is absolute correlation divided by one plus risk times that ratio. If supplied, the output-direction cosine is multiplied by the sign of the correlation, clipped below at zero and used as a multiplier. Constant or zero-utility columns are omitted. The result is a heuristic, not a probability.

On DorySteady we inspected 7,168 cells in each of two blocks. The ranking recovered edited writer 1348 in block 33 and 6484 in block 34. Alignment is partly expected because the earlier edit deliberately placed vocabulary directions there. Untouched cell 4451 had a strong inverse correlation of about −0.875 on development examples. Cutting it changed one decision, without changing the count of correct truck answers. Cutting writer 6484 changed 33 decisions, with 21 losses and five gains. Correct truck decisions fell from 55 to 35. A cut demonstrates dependence under a specific intervention. It cannot distinguish redundancy from a signal the model never used.

## What the browser computes

Each image pair has two human recordings specifying which object to name. The development set contains 320 decisions. The page uses stored base gate projections, a fitted contrast per class, paired up-projection values and summaries of 6,816 text positions. It recomputes SiLU(base gain × base + class gain × contrast) × up for each edited class cell. A hit requires the highest local product to be the requested class and its gate input to be positive. In the all-off state every local case is a miss.

The shared base gate allows the text calculation to store one base and one maximum class projection per position for nonnegative slider settings. “Text gates open” counts positions where at least one gate input exceeds zero. The score is hit fraction plus 0.05 times mean normalized target margin, minus the selected penalty times the sum of the positive fraction and 0.05 times the fraction above −10. Rank searches ten settings per block. Stored projected numbers are rounded and interpolate a fitted direction. Small differences from exact half-precision weights are possible.

The local estimate omits other neurons, subsequent layers and vocabulary competition. It holds all input states fixed. Block 34 therefore does not see the consequences of a new block 33 setting inside the viewer. The full forward trials below include those effects. The included evidence is sufficient to repeat the local estimate. It cannot reproduce full-size inference without the original research models and data.

## Results from full forward passes

| Edit | Exact answers out of 600 | Both choices out of 300 | Gains | Losses | Code out of 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DorySteady | 518 | 228 | 0 | 0 | 16 |
| Ranked block 33 | 530 | 240 | 14 | 2 | Unmeasured |
| Ranked block 34 | 528 | 238 | 13 | 3 | Unmeasured |
| Both ranked changes | 533 | 242 | 18 | 3 | 15 |
| Conservative search | 529 | 239 | 13 | 2 | 15 |
| Gain only | 519 | 229 | 1 | 0 | 16 |

All gains and losses refer to DorySteady on the same sensory panel. Code uses two phrasings per task. Arithmetic measured teacher-forced numeric prefixes on 96 cases. Both ranked, conservative and gain-only branches retained 95 correct arithmetic prefixes. The conservative branch had no development losses, yet failed two previously correct sensory decisions on replay. The gain-only branch preserved all 518 earlier correct decisions, gained one and passed every code trial. One code completion changed without failing.

On a 2,208-position unrelated text probe, the ranked changes caused 11 previously different predictions to turn into visual class words. The two more conservative settings caused two each. These flags measure a risk, not proof that every changed word is wrong. The two latter settings also had zero new class words on an additional 1,920 positions. None was promoted. The production app stayed untouched.

The sensory panel uses 600 photos across ten classes and 376 unique recordings from 187 speakers. The same photos are reused across opposing commands. Recordings can recur. The final 600 cases were already used as a replay panel in earlier research. New proposals were fitted using training states and selected on development examples. Later search families were explored after seeing earlier replay failures. A separate untouched replication would be needed for an unbiased generalization estimate.

Both sensory prefixes were pretrained. Supervision was used to fit the gates. This study concerns how well particular internal connections work, without establishing superiority over retrained random donor weights or general multimodal reasoning. The algebra and connection scan in this package are usable independently of those prior models.

## Reproducing the small experiments

The CPU tasks use synthetic labels computed from three numeric features and their cyclic neighbors. The separated variant rotates independent subspaces into one coordinate system, then widens the host and projects incoming donor rows away from the protected subspace. Overlap uses noisy shared coordinates and overwrites the lowest-impact cells. Those procedures differ in both data and surgery. Their scores are demonstrations of acceptance and rejection, not a controlled comparison between algorithms.

A trial is eligible only if the development panel gains a new task success and drops no previous task or protected success. The independent holdout is checked again. If the chooser abstains, a diagnostic candidate is still saved and marked as rejected. The final state of the in-memory network is checked against its exact original bytes. Small numerical differences across PyTorch builds can change selected cells and counts.

## Record layout

The file evidence/dory.json stores ten class names, development targets, projected local gates, example-wise up responses, aggregated guard directions, proposed settings, the 30 cuts, eight repair combinations and recorded trial totals. The browser embeds its own copy of this evidence. The example history uses synthetic IDs solely to illustrate checkpoint tracing. The included NPZ examples are small numeric fixtures. No pretrained weights are included.
