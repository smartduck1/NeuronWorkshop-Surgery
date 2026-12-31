# Dory · Keeping the same answers across batch sizes

Dory kept all 5,112 earlier successes in eight complete runs of a 5,928-case calibration panel. Another 195 passed in all eight runs. That brings the common total to 5,307. All four earlier arithmetic losses recovered and the previous new win stayed correct. All 16 basic code trials passed. On separate arithmetic questions the score rose from 280 to 282 out of 288. The mixed edit lost seven earlier decisions across two new photo panels. We found no reliable benefit of the selected sensory components for text-only reasoning. The historical panel and arithmetic questions informed the repair. The model remains experimental.

## What survived

The 204 reference scored 5,112 on the original schedule. At batch sizes 32, 64 and 128 it scored 5,106, 5,107 and 5,109. The same 5,102 cases passed under all four schedules. A single total hid ten lost decisions and one intermittent gain. In this study a win means that a previously missed case became correct. A change between two incorrect answers earns nothing.

| Schedule | Correct in 205 | New wins over the original schedule | Original wins lost |
|---|---:|---:|---:|
| 150 then 132 | 5,310 | 198 | 0 |
| 32 | 5,308 | 196 | 0 |
| 64 | 5,309 | 197 | 0 |
| 128 | 5,308 | 196 | 0 |
| 24, shuffled | 5,311 | 199 | 0 |
| 96 | 5,308 | 196 | 0 |
| 192, shuffled | 5,310 | 198 | 0 |
| 47, shuffled | 5,309 | 197 | 0 |

The first five schedules supplied calibration states. The last three tested new execution shapes on the same cases. The 24-case calibration and evaluation permutations differed. We restored the original case order before counting. Five decisions varied in correctness across the eight runs. The experiment used one Quadro RTX 5000 and one software environment. Repeating these counts on other kernels or machines is a separate test.

The singleton stress test included 141 weak, unstable or randomly selected cases. Of these, 138 passed when run individually. All 117 original wins in the subset survived and no case correct on all eight schedules failed alone. The singleton result covers that subset only. The lowest target margin across the 5,307 common successes was 0.058 logits. Precision changes still matter.

## Direct edits and failed attempts

* Swapping both the images and their paired spoken directions preserved the intended object. Dory succeeded on the swapped version of 405 historical mistakes. These labeled examples entered calibration. No inference-time swap was used.
* A first refit recovered 370 cases on the original schedule and dropped arithmetic to 91. A second fit restored 96 arithmetic answers and still failed all 16 ordinary code trials. Object names leaked into Python syntax. A prose-only check missed this failure. That checkpoint was rejected.
* We retained the original block 34 weights and appended ten sparse gate, partner and output connections inside its feed-forward layer. The training set included complete code continuations, standard-library source and existing visual controls. An earlier validation set became calibration once it informed the repair. The final 7,104 syntax positions were used for selection.
* Fitting every candidate at once missed case 2939 at smaller batch sizes. Adding weight to low-activation positive views corrected this weakness across the panel. The conservative branch reached 5,119 on all four original schedules. For each new row, the final experiment compared 32 interpolation steps from that branch toward each of three alternatives. It maximized coverage of weak decisions across the five calibration views subject to a negative drive ceiling on the code and photo controls. The physical row was rounded before scoring. We then recombined the ten rows and repeated the full model checks.
* The merged weights kept all decisions on the older 2,400-case photo control panel. The same material helped choose the correction. This check establishes retention only.

## Arithmetic and code

The earlier host got 95 of 96 arithmetic questions correct. Version 204 got 92, losing four and gaining one. Suppressing all added writes at blocks 17 and 26 brought back the earlier success set and removed its new win. The outstanding case after a first training pass was 40 + 9. Dory produced 59. A common scale adjustment corrected the first digit without removing the shared pathways.

We started training on 1,056 questions with different operands. We then revisited weak token margins on the 144 development questions and the original 96 examples. Gradients through blocks 28 to 35 updated 32,768 entries of the eight existing query/key scale vectors. For a one-position input each attention head has only one key to attend to. This made attention scaling a useful way to separate the arithmetic problem from this particular sensory input format. The protection does not automatically extend to multi-position sensor streams.

All 96 original arithmetic answers passed with expected prefixes and also when generated from the question alone at batch sizes 7 and 32. The score checks all expected numeric tokens. It does not grade stopping behavior or subsequent explanations. Two of the 16 standard program outputs changed from 204 and both passed the bounded interpreter. The harder eight trials had five passes, one failure and two ungraded outputs, retaining the same passes. The model changed its top prediction at 159 of 6,816 unrelated language positions. Those changes are ungraded.


## What transferred

**Arithmetic.** On 288 untouched operand pairs, including 144 questions in an additional wording, the score went from 280 to 282. It kept all 280 earlier successes and corrected 73 − 15 and 58 + 21. This is an improvement of 0.69 percentage points. A paired bootstrap gives an approximate 95% interval of 0.00 to 1.74 percentage points. Six questions remain wrong. The sample is too small to infer a general improvement in math.

**New photos.** Each panel uses 600 new CIFAR-10 images in 300 distinct pairs from ten known classes. We excluded prior source indices and exact pixel hashes. Each pair supplies two directions for each task. The same Speech Commands bank of 376 test recordings from 187 speakers supplied the spoken cues. These test new images, with no new speaker claim. The visual and speech feature encoders remain upstream. The experimental changes operate within Dory after encoding.

| First panel, out of 600 per task | Version 204 | Mixed rows | Remove visual writes | Remove acoustic writes | Remove both |
|---|---:|---:|---:|---:|---:|
| Use the spoken direction | 504 | 502 | 467 | 489 | 445 |
| Explicitly follow the same side | 469 | 469 | 380 | 459 | 378 |
| Use the opposite side | 472 | 472 | 399 | 452 | 351 |
| Find a named object without speech | 437 | 437 | 438 | 434 | 411 |
| All four tasks | 1,882 | 1,880 | 1,684 | 1,834 | 1,585 |

The intervention subtracts selected output contributions at both visits to each of blocks 9, 17 and 26. We verified the decomposition against the installed weights. In the learned coordinate system, indices 12 through 43 are associated with visual features and 44 and 45 with acoustic features. The paths may contain other information and overlap. The rest of the network and its sensory inputs remain in place. The cuts measure the role of these existing connections, separate from comparing checkpoints.

Restoring both groups gained 376 decisions and lost 81 relative to the same network with both groups suppressed. The difference was 12.29 percentage points, with a paired interval of 10.63 to 14.00. Restoring only the missing visual group gave a net 196 decisions and restoring only the missing acoustic group gave 46. These measurements establish a contribution on this task family. They do not imply that the new edit improved perception.

### What broke and how we tried to fix it

Five predictions changed on the first panel. Three changed from one incorrect answer to another. Two earlier correct ship labels became truck and car. Removing the new truck output column restored one of them. Removing the car column restored the other. Removing the ten added columns restored the earlier listening score. This points to interference at the new correction outputs. The features upstream may still contribute to those mistakes.

After seeing these errors we tried a second branch using the same adjustment on every new row. The partner activations on the two errors were near one. Their gate inputs were 5.49 and 2.00. We changed each input row G to 2.5 × (G − 8U), where U is its paired input row with the same effective scale. This reduces weak responses when the partner is positive. It recovered one of the two answers, for 1,881 of 2,400 on this now-revisited panel. We did not treat the revisit as new evidence.

Both branches were frozen before the **second** panel. Version 204 scored 1,909 of 2,400. The mixed version scored 1,904, losing five previous successes without gains. The threshold branch scored 1,905, losing four without gains. It kept all 5,112 prior wins across eight complete runs, with 5,300 consistent successes. That is 7 fewer than the primary mixed edit. Its code and historical arithmetic checks still passed. These additional losses matter. The experimental branches remain separate from the installed model.

## Can the shared pathways help Dory reason without a sensory request?

The preliminary study used 84 paired premises with questions about spatial order, sound clues and point of view. A first-token score of 8 of 168 on the provisional edit exposed an answer-format problem. We kept that record and tested a second design using plain sentence continuations. We did not request a picture, sound, mental simulation or tool call.

The second design used 120 premises, each with two opposing continuations. Forty pairs concerned choosing an object from a spatial description and a written voice cue, forty concerned the order of two stated directions, and forty required reversing a viewpoint. No image or audio input, answer options, special routing tag or external model was supplied. We measured unrestricted next-token predictions and also ranked the two candidates **after** inference. The integrated model usually started a direction reply with an article or quotation mark. The first-token score therefore undercounts meaningful replies.

| Condition, out of 240 | Unrestricted next token | Two candidates | Follow-up allowing clear references |
|---|---:|---:|---:|
| Version 204 | 134 | 214 | 200 |
| Mixed rows | 135 | 215 | 202 |
| Visual and acoustic writes removed | 136 | 215 | 203 |
| All additional writes removed at the three shared depths | 135 | 205 | 200 |

The follow-up gives up to five unconstrained tokens for the 80 order questions. It resolves a clear reference such as “the car’s direction” from the mapping in the premise, without consulting the desired answer. Conflicts and unresolved phrases earn no credit. In the mixed run it credited 67, with five inconclusive. It credited 66 for version 204 and 67 with the two feature groups removed. The other 160 prompts keep the original next-word criterion. This scoring change was exploratory and followed inspection of the replies. It measures the start of an answer only.

Activating both groups in the mixed model produced two gains and three losses under this follow-up compared with suppressing them. The interval for the difference was −2.50 to +1.25 percentage points. The larger drop from disabling all added internal writes in the two-candidate test was absent with unrestricted words. The broader cut also removes semantic and other components. It cannot isolate a benefit from sight or sound.

We compared paired state differences at the end of each text prompt with the matching differences between training prototypes. For direction words the acoustic component pointed toward the requested direction on 15 of 40 pairs at the first visit to block 9 and 27 of 40 at the second visit to block 26. For the viewpoint task the final visual component aligned on 16 of 40. This analysis examined multiple depths and tasks after the experiment. Alignment alone does not show an internally generated scene, an experienced sound or a reasoning gain.

## Reproduction and limits

Use [the guide](STABILITY.md) for the CPU tools and [the viewer](STABILITY.html) for case-level comparisons. The portable package includes anonymous decision strings and alignment summaries. Running the complete model requires the private host, earlier deltas, encoders and input features. The public-facing scripts cannot reconstruct these weights from the summaries.

The reported intervals use 3,000 paired bootstrap samples, grouping both questions by premise or all eight image decisions by image pair. Math uses one group per new operand pair. Reuse of speakers and templates may produce further dependence. These intervals are descriptive. Replayed calibration results, alternate scorer definitions and selected checkpoints are not independent replication. No claim extends to arbitrary generation, unseen languages or unrestricted real-world reasoning.

The most useful next experiment is a conflict test in which an internal scene must predict a consequence the text never states. Compare paired predictions before and after swapping that scene between otherwise similar prompts. Keep a separate photo and speaker bank, independently score complete answers and require the correct prediction to follow the changed evidence.
