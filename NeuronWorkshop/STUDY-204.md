# Shared sensory activity inside Dory · Study 204

14 December 2026 · Private experimental branch · No deployment

## What the intervention established

The same added cells run at blocks 9, 17 and 26 on both passes through Dory's 20-block recurrent section. Exchanging the visual or acoustic components between examples changed the model's answers. Interrupting the late write on the first pass changed the early computation on the second. This is evidence for a causal feedback path on these tasks. The two visits use the existing loop. There is no third iteration, continuous live session or separate stream of imagined content in this experiment. The experiment does not establish spontaneous imagery, conscious experience, a general reasoning gain, continuous real-time hearing or speech production.

## How to reproduce the counts

From the extracted toolkit run `python evidence/feedback.py`. Each line reports correct predictions, gains and losses. The evidence file stores one bit per decision, grouped into four contiguous tasks. The intervention comparisons use the unmodified experimental checkpoint within a panel as reference. The bootstrap resamples 300 whole photo pairs, keeping the two directions and the three new tasks together. Repeated voices and classes create additional dependence. Do not interpret these intervals as speaker-level uncertainty. Full-size inference requires the private weights, environment and assets. The portable [feedback exercise](FEEDBACK.md) uses a different small network.

## Architecture and learning

* The parent is the local DorySteady build with the retrospective 203 patch applied. It already contains paired visual and acoustic donor weights. CLIP through block 21 and Whisper through block 2 still encode the raw sensors separately. Feedback reaches shared states inside Dory. It does not go back into those sensor encoders.
* The ordinary input contains the two normalized image states, an acoustic state, and the earlier constant channel. It has no question, task tag or transcript. The three added tasks place a fixed slice of Dory's existing word embedding in 127 previously empty coordinates. “Same” requests the photograph on the spoken side. “Opposite” asks for the other object. “Find” supplies an object name with the acoustic input removed and asks for its location. These are deliberately structured inputs. No reference answer, per-example controller or inference lookup table enters the model.
* Each edited internal block adds 574 physical gated cells to the native feed-forward matrices. Both visits share them. A training-time factorization represents 12 semantic coordinates, 32 visual coordinates, two acoustic coordinates and four task coordinates. The visual target is the selected photograph projected onto directions fitted on training images. The two acoustic targets are similarities to training-set voice prototypes of “left” and “right”. These are supervised sensory estimates. An acoustic estimate cannot reconstruct a person's voice.
* The local fit uses real activations from both visits, ordinary training prose and short statements about the same ten object classes and two directions. The products of a learned gate and its partner carry evidence across channels. No instruction is required to enable the added rows. A later fit sends training gradients through both passes to three shared output matrices and 12 word directions in block 34. It adjusts 414,720 coefficients in 240 batches of 64. Compiled half-precision matrices run directly in the native forward pass. Recording and intervention hooks are removed for scoring. The output-only comparison trains the same final factors for 240 steps with 30,720 adjustable coefficients. Its smaller capacity is a limitation of that comparison.
* Training uses 5,120 paired decisions per task, 1,600 distinct training images and 778 training speakers. Development uses 320 decisions per task. Each subsequent photo panel excludes earlier source indices and pixel hashes. The holdouts use 300 new pairs of CIFAR-10 pictures each. Each pair is evaluated with both spoken directions from the Speech Commands test bank. The 376 test recordings from 187 speakers excluded from training were reused across these experiments. The inverse task has no speech. All object and direction labels are known classes. No image encoder or speech encoder was retrained here.
* Answers are the top token across the full vocabulary. Both directions of a pair must be correct to count a pair as solved. “Find” reconstructs two possible direction classes. Scoring a sound representation in this task is a proxy for association. It does not demonstrate playback, audio synthesis or unprompted knowledge of a unique missing waveform.

## First locked comparison

| First photo panel | Ordinary listening | Same | Opposite | Locate without audio |
|---|---:|---:|---:|---:|
| Starting version | 514 | 175 | 17 | 0 |
| Final projection trained alone | 519 | 290 | 66 | 323 |
| Jointly trained internal writes | 511 | 478 | 490 | 474 |

All cells use 600 trials. On the new tasks the gain from 192 to 1,442 of 1,800 is 69.4 percentage points. A descriptive 95% paired bootstrap gives 67.1 to 71.9 points. Plain listening gained 25 answers and lost 28. On the second panel the same frozen joint edit gained 24 and lost 21 in plain listening. This gives no net improvement on ordinary listening across those two panels.

## Is the shared state doing work?

In the first panel, at all six visits the new representation was active for 600 of 600 ordinary listening examples. At block 9 on the first pass the estimated visual state was closer to the selected picture than to the other member of the pair in 584 cases. It beat a different picture of the same class in 582 cases. The latter check mostly measures persistence of observed image detail, since both images were visible. In the sound-free location task the direction estimate agreed with the hidden side 450 times at that visit.

| Intervention in the joint model | Ordinary | Same | Opposite | Locate |
|---|---:|---:|---:|---:|
| Observation only | 511 | 478 | 490 | 474 |
| Cut block 26 on pass one | 513 | 461 | 449 | 469 |
| Cut block 9 on pass two | 504 | 420 | 371 | 434 |
| Cut all three first-pass writes | 513 | 459 | 426 | 469 |
| Cut all three second-pass writes | 388 | 117 | 26 | 146 |
| Exchange visual coordinates across paired inputs | 396 | 306 | 283 | 434 |
| Exchange acoustic coordinates | 503 | 417 | 383 | 401 |
| Exchange task coordinates | 517 | 476 | 481 | 465 |
| Exchange semantic coordinates | 224 | 232 | 215 | 306 |

Each component exchange is repeated at all six visits. Adjacent inputs have the same images and opposite commands, or different queried names for the inverse task. The intervention changes the contribution to the native projection after normalization, with the other columns in place. Component intervals refer to the learned factorization. They need not be orthogonal after training. No-op observation reproduced the full forward results. The late first-pass cut changed the block 9 second-pass code by 45.6% of typical magnitude on the opposite task. Its net cost there was 41 correct answers. The cut helped ordinary listening by two. Feedback can also interfere. A full paired exchange of just that late first-pass write changed 32 wrong answers into correct ones and 35 correct answers into wrong ones across all four tasks.

## Unprompted language

Statements contained a familiar noun followed by “and”. At block 9 on the second visit, a comparison to the ten training visual prototypes recovered the object class for 71 of 100 new phrasings at the noun, and 33 of 100 on the following token. At block 26 those counts were 67 and 39. The words had been paired with sensory targets in training. Acoustic association in ten direction statements was weak. Word recognition and persistence cannot prove a general benefit to language.

A separate 100-example continuation test used text only. The starting model predicted the repeated object 56 times across the vocabulary. The joint model did so 57 times. Their scores restricted to the ten nouns were 98 and 97. The task is a small diagnostic of copying, with no reliable evidence of broader reasoning improvement.

## Why count losses individually?

The first joint edit added 241 answers and lost 230 on a previous 5,928-case panel. It also changed 982 of 6,816 unrelated next-token decisions and traded two arithmetic successes for one. A learned reduction of interference changed 244 text decisions and lost one arithmetic success, but it also weakened the sensory tasks. Fitting 12 incoming projection rows could not repair all old failures. On 108 of 378 disputed cases the gate was already below −15. Increasing the incoming signal had little effect. An alternative update produced nonfinite scores and a rescaled version created too many competing constraints. Neither was retained.

A new fit used one class-specific residual per object category in block 34. A one-sided margin separates weak responses from other replay cases, training examples and language controls. We fitted the ten output directions through the actual final layer. This recovered 5,103 successes, including 4,824 starting successes and 279 additional ones. Every previous correct answer on that panel survived a second full reload. This is a supervised, retrospective repair. The labels of those cases helped train it, so these numbers are not a generalization estimate.

On the next 600 pictures, the starting version scored 525, 199, 9 and 0. The full joint edit scored 528, 482, 485 and 483. The first retrospective repair scored 521, 460, 467 and 370. Arithmetic fell from 95 to 29 of 96. None of the 16 generated functions earned a pass. Fifteen outputs could not be graded by the bounded evaluator and one was graded incorrect. This checkpoint was rejected.

## Repeat with a boundary on the final word projection

The second repair reduces interference earlier by a smaller amount and places a stronger negative constraint on the final class gates. It uses separate examples of source code, math, chat and ordinary descriptive language. The shared internal rows remain active before a question is asked. The historical score reached 5,111 of 5,928. It preserved every earlier success on this calibration set, with 287 gains over the parent.

The third photo set was held back until after saving the revised weights. Each individual task below counts correct responses out of 600. The last column sums the three added tasks. The speech recordings are reused. Pairing with new photographs tests transfer to new visual examples.

| Third photo panel | Ordinary | Same | Opposite | Locate | New tasks / 1,800 |
|---|---:|---:|---:|---:|---:|
| Starting model | 517 | 167 | 13 | 0 | 180 |
| Output only | 525 | 264 | 68 | 318 | 650 |
| Joint training | 524 | 470 | 479 | 479 | 1,428 |
| First repair | 512 | 445 | 450 | 350 | 1,245 |
| Revised connections | 519 | 462 | 473 | 442 | 1,377 |

The revision gained 24 ordinary listening answers and lost 22. Its 224 fully solved listening pairs match the starting count. Ordinary listening is still unresolved. On the new tasks the difference from the starting model was 66.5 percentage points. The descriptive paired interval was 64.2 to 68.8 points. The simpler terminal edit outscored the deep edit on ordinary listening here. Joint training did best on the added tasks.

Swapping visual estimates on the revised checkpoint reduced ordinary listening from 519 to 420. Swapping the two sound coordinates reduced it to 499. Exchanging those sound coordinates in the silent location task reduced 442 correct to 361. Cutting the first-pass write at block 26 reduced opposite judgments from 473 to 430. The internal block 9 estimate recovered the selected photo on 579 of 600 listening trials. This supports a bidirectional association between supervised sensory codes over several depths. The training design imposes their semantics. Independent discovery of shared concepts has not been established.

### Language remains the limiting factor

The revised model changed 440 of 6,816 unrelated next-token decisions. A change by itself is not an error. On 96 teacher-forced arithmetic answers it gained one and lost four for 92 correct. Of 16 generated code trials, 11 passed versus 16 for the starting version. Four failed functional checks and one could not be graded. Object words appeared inside generated code. A separate set of eight harder code trials fell from five passes to four, with two ungraded on each model. On the ordinary narrative continuation task it achieved 55 unrestricted matches and 97 restricted matches out of 100. Exchanging visual codes there raised the unrestricted count to 57. Sound exchange left it at 55. These tests give no evidence of improved reasoning in general language.

The original model remains in place. All three measured experimental branches were unmounted after validation. Use the [interactive comparison](FEEDBACK.html) to inspect each of the 156 panel, task and intervention combinations. The viewer uses only anonymized outcome bits and aggregate activation measures.

### Isolating output leakage

I set the ten added corrective output columns to zero temporarily, leaving the shared recurrent states in place. The number of changed next-token predictions fell from 440 to 307. In 152 of those cases the new token was one of the 12 task words. Setting all 22 added output columns to zero reduced differences to 124 with one new task word. Both interventions left the same four lost arithmetic cases and one gain. This isolates a terminal source of word interference. It also shows that removing the terminal contribution alone cannot repair arithmetic. A next-token change that happens to be a class name may be valid in context.

A separate boundary fit using unrelated Python source and prose produced 226 text changes and 92 correct arithmetic results. It lost 2 of the revised checkpoint’s successes in a cached historical check. This exploratory fit was excluded from the three locked comparisons. It passed 16 of 16 generated code trials.

### Last historical repair

Two historical successes were lost during language calibration. A further gate-row fit protected nearby margins, tested several strengths and replayed the saved half-precision patch in the full model. It scored 5,112 of 5,928. Relative to the starting model it gained 288 and lost 0. It lost 0 of the 5,111 previously recovered cases. These decisions have been used for fitting. The weakest observed cached margin was only 0.022 logits, below the desired 0.18 buffer. The original run evaluated the first 5,400 examples in batches of 150 and the last 528 in batches of 132.

On an exploratory replay of the third panel, the four task scores were 520, 462, 474 and 436 of 600. This panel had already been examined. It cannot serve as a fresh confirmation for this checkpoint. The interactive viewer preserves the earlier locked comparisons.

The final experimental branch passed 16 of 16 generated code trials, with 13 identical solutions and 0 ungraded. It passed 5 on the eight harder trials, with 2 ungraded. Arithmetic scored 92 of 96, with 1 gained and 4 lost. There were 222 changed text predictions across 6,816 positions. The active model was restored. See [the final replay evidence](evidence/final_trial.json).

A fresh model reload gave the following results. The final column counts previously correct decisions lost against the 5,112-case replay.

| Batch size | Correct | Changed tokens | Lost |
|---|---:|---:|---:|
| 128 | 5109 | 14 | 4 |
| 32 | 5106 | 20 | 7 |

Single-example logit margins on the weakest rechecked cases were 14.1192, 13.5558. Both fragile cases were correct alone after failing in the larger batches. Each alternate batch size missed three of the original 4,824 successes. The comparison uses the saved reference predictions from the original batch shapes. Neither the source of the sensitivity nor its prevalence on other hardware has been established. This checkpoint did not pass the stability check.

## Next falsification tests

* Split by new speakers and new object categories at the same time. Test mixed directions beyond the two trained speech classes.
* Compare with an equal-parameter, single-pass network and with matched-norm random subspace interventions. Train independent seeds. Current comparisons do not isolate the effects of capacity and recurrence completely.
* Require earlier sensory estimates to improve prediction of future data that is genuinely absent from the input. Compare with a persistence predictor and independent feature extractors.
* Recheck natural code completion, arithmetic and free-form explanations after each new sensor edit. Score previously correct outputs separately and inspect every ungraded result.
