# 202 · When should a new connection fire?

December 14, 2026, Pacific time · Neuron Workshop · DorySteady research branch

**Decision**  
Keep the original checkpoint. The selected edit preserved the monitored development successes, but it lost one previously correct answer on a separate photo panel. The release contains the tools, the evidence and the failed controls. No production model was replaced.

## Question and intervention

The earlier Python prompt that generated “truck” implicated a group of visual outputs. Suppressing the truck output alone produced another visual class. This study tests whether **changing the incoming connections** can preserve useful behavior while preventing those responses in unrelated text.

We edited 10 native gate rows in block 33 and 10 in block 34 of DorySteady. Each contains 2,560 incoming coefficients. All other tensors, including the corresponding up projections and outgoing vocabulary directions, stayed fixed. The original research host already had visual and speech input processing. The edit added no token filter, routing rule or inference hook. Activation capture and short replay of the last three blocks were measurement procedures. We checked cached decisions against full forward passes.

## What revealed the problem

On an ordinary text continuation a fourfold gate gain produced “frog.” On another it changed the previous “dog” to “bird” where the source said “cars.” Comparing with the language model before sensory surgery exposed earlier errors as well. In a separate prompt about letters in a mirror, the stable model and an early repair both emitted “frog” after “What would change.” Suppressing the block 33 group's output recovered the earlier “if.” Suppressing block 34 alone did not. These are local interventions. Agreement with a prior word is a preservation check, and several continuations may be sensible.

The strongest broad variant scored 533 of 600 on the old replay but displaced three successes. A smaller variant reached 520, kept all 519 correct answers from the earlier gain trial, and repaired the original flags. After a second repair the first independent photos revealed four gains and one loss. The new language panel also contained four changed predictions that became visual words. We reused those panels during further development and kept a different photo set and language set separate.

## Repair and staging

For signal inputs X and a violating guard row t, form M = XᵀX + λI. Solve M a = t. Move the gate vector in direction −a by the amount needed to drive the response below the desired negative margin. Re-evaluate in stored precision after each correction. The solver is iterative and only controls the recorded states. The strict portable wrapper also checks separate guard and signal matrices and can refuse export.

We started with a fourfold gate gain and 5,120 sensory training states per block. Initial guard fitting used 38,112 rows, including repeated passes over the original 2,208 discovery tokens with two different weight states. A later correction included the mirror panel. The final fit used the 38,112 rows and 13,248 additional language positions. The selected projection used ridge 0.18, target margin 24, tolerance 0.2 and a 0.1 overshoot. Eighteen guard rows in block 33 and two in block 34 drove the final correction. Relative signal changes in this last solve were about 0.52% and 0.17%. No training signal sign changed during that solve.

- Introducing five edited rows at 25% strength failed the per-case checks. None of 71 exploratory, diagnostic and retry attempts was accepted. This run correctly abstained.
- The earlier proposal advanced farther when the ten rows in a bank moved together. In the joint schedule, block 33 hit a text regression at 6.25%. Its last accepted strength was 3.125%. Block 34 reached 100%.
- Six schedules combined three gate targets and two grouping choices. We chose the first maximum by retained new successes on 1,800 diagnostic decisions plus eight monitored text positions. The final joint schedule advanced through 13 strengths from 1/128 to 1. Both groups reached the complete target. Twelve sensory cases and three text checks became correct. Each step was compared with its last accepted parent.

## Full-model decisions

Each trial pairs two different CIFAR-10 photographs with spoken left or right commands. A correct answer requires the selected class as the model's unconstrained top token. Both-direction counts require the two opposing commands to be right for the same pair. This measures a narrow ten-class task. The commands reuse 376 recordings from 187 speakers. The new panels contain different photos, with source indices and pixel hashes checked for overlap. No new speakers were reserved.

| Panel | Parent | Edited | Gained | Lost | Both directions |
|---|---:|---:|---:|---:|---:|
| Original replay | 518/600 | 520/600 | 2 | 0 | 230/300 |
| Reversed photos and reassigned commands | 517/600 | 523/600 | 6 | 0 | 230/300 |
| First new photos, later used in development | 516/600 | 520/600 | 4 | 0 | 228/300 |
| Reserved photos, opened after selection | 521/600 | 520/600 | 0 | 1 | 227/300 |

The first three rows informed selection. They share some inputs and cannot be pooled as independent evidence. The reserved result does not establish a general improvement. A new replication should hold out both speakers and images.

## What happened on the reserved photos

Replay of all accepted checkpoints isolated zero-based case 212. It was correct through step 4 at 6.25%. At step 5, 12.5%, the prediction changed from dog to cat. It stayed wrong. Advancing the block 34 group alone at that transition reproduced the loss. Restoring only that group rescued it. Multiple individual row perturbations also flipped the result. The evidence identifies a sensitive balance of incoming connections. It does not identify a uniquely defective neuron.

We reran the full model at step 4 on all four panels. Its scores were 518, 519, 517 and 521. This retained all previously correct decisions in the four panels and added three in the development panels. The checkpoint was chosen after seeing the error and has no independent claim of generalization.

In a separate follow-up we let each group stop independently using all four panels. Block 33 reached 18.75% and block 34 stopped at 6.25%. It reproduced the four step-4 sensory scores, added three text checks relative to the parent and dropped no monitored successes. The previous reserve was now part of the search. The wider language and code results below refer only to the locked full-strength edit.

## Language and execution checks for the locked edit

| Probe | Result |
|---|---|
| Core generated Python functions | 16/16 before and after. One completion changed and still passed. |
| Harder Python | Five passed, one failed and two ungraded out of eight before and after. All eight completions were identical. |
| Teacher-forced arithmetic prefixes | 95/96 before and after, same successes. This does not measure free-running arithmetic. |
| Legitimate visual class word prompts | 30/40 before and after. |
| Development text | 13 changes on 13,248 positions. No newly introduced visual class words. |
| Separate text | Two changes on 8,064 positions. Neither became a visual class word. One matched the recorded continuation and the other did not. |

Code grading used a bounded interpreter with two prompt phrasings per task. Text flags are for human review. Full-model restoration was checked after the weight trials.

## Reproduction boundary

Open STEPS.html to inspect the staged record. Run `python evidence/recount.py` from the workshop folder to recompute paired totals and check the reserve timeline from recorded predictions. See WIRING.md for the CPU experiment, the Python APIs and journal verification. The release includes the prediction IDs, stage-level changes, negative controls, individual intervention results and methods. It excludes host and donor weights, recordings, images and private checkpoints. Independent full-size inference requires those original inputs and model assets. These are internal experiments without external peer review.
