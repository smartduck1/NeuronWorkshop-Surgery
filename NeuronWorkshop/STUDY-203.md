# 203 · Can an incoming connection recover an old answer without displacing a new one?

December 14, 2026, Pacific time · Private DorySteady study

**Decision**  
Keep DorySteady as the active parent. On the final retrospective replay, five incoming row changes relative to the full-strength 202 candidate retained every answer either version had previously gotten right. New speakers continued to expose fresh losses before repair. We have no independent estimate of the five-row checkpoint's generalization.

## What was tested first

Two different CIFAR-10 images were presented together. A human recording said left or right. Success required the model's unconstrained first token to match the requested object's class. There were ten possible image classes. Neither a transcript nor a class label entered the forward pass. The experiment uses the existing visual and speech prefixes and the previously transplanted neural weights.

We removed all 1,750 speaker IDs in the earlier speech archive and checked the hash of each preprocessed waveform. From Google Speech Commands v0.02, 467 new speaker IDs had recordings of both commands. We selected one utterance of each command per speaker. The three paired cohorts have no shared speakers. For each photo pair, the same person said both commands. Another 132 new speaker IDs had only one direction available. Each recording was reused for four different photo pairs. New image indices and pixel hashes were checked against earlier panels. This exclusion concerns the local experiments. Pretraining data overlap is unknown.

| Stage when first opened | Speakers | Trials | DorySteady | Edit | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|
| Calibration, used for selection | 93 | 600 | 462 | 466 | 4 | 0 |
| Paired replication A | 187 | 1,200 | 962 | 964 | 3 | 1 |
| Paired replication B, after repairing A | 187 | 1,200 | 931 | 935 | 6 | 2 |
| Single command, first pair per speaker | 132 | 132 | 93 | 94 | 1 | 0 |
| Same single-command group, all four pairs | 132 | 528 | 369 | 371 | 3 | 1 |

The 132 primary trials are included in the 528. Repeated recordings and the two commands on the same photos are related observations. The successive evaluations concern different checkpoints. On the independent panels, the repairs had the same correctness outcomes as the earlier full-strength candidate. The evidence supports targeted recovery on the known failures. It does not show that a future loss can always be prevented.

## Swapping one input at a time

| DorySteady | Original voices | New calibration voices |
|---|---:|---:|
| Original 600 photos | 518 | 473 |
| New 600 photos | 514 | 462 |

Each cell contains 600 decisions. Replacing the recordings on fixed photos caused a larger accuracy drop than replacing the pictures. Speaker, recording conditions and the pairing procedure vary together. This comparison cannot isolate accent, loudness or microphone quality. The next study should measure how audio features shift the command choice before the visual labels compete.

## Why the first correction failed

A 16-coefficient correction along one input direction recovered the dog-to-cat loss from 202. Five feature budgets reproduced all 2,084 known wins on 2,400 decisions. We selected the lower-disturbance direction after a tie on calibration. Then a plane-to-truck regression required a second incoming correction. A small step looked successful at batch size 150 but the repaired plane lost at batch sizes 1, 8, 32 and 64. The parent itself also sometimes flipped. The intervention needed a margin test.

## What changed in the joint repair

We restarted from the unrepaired, full-strength 202 proposal. The objective was the union of all previously correct cases. For each failing hidden state we searched for an incoming direction with unit response on that state, zero response on the other failures and approximately zero response on fragile correct states. The signal covariance penalized movement on 17,332 other rows per site. The first joint solve pinned 116 fragile inputs. The last solve pinned 190, including earlier repairs. The ridge factor was 0.08. Fractions move the edited gate response toward the old row's response on the captured input. The first four changes had to exceed a 0.50 target logit margin at the search step. The fifth had to exceed 0.55. These values are empirical choices.

| Block 33 cell | Fraction | Case index in combined replay |
|---|---:|---:|
| 5991 | 9.375% | 2012 |
| 1348 | 3.125% | 4065 |
| 6521 | 6.25% | 5165 |
| 137 | 87.5% | 5283 |
| 4428 | 18.75% | 5657 |

Cumulative changes were evaluated against all previous successes. The final patch changed 12,067 stored coefficients in five incoming gate rows relative to 202. No outgoing weights, token filters, inference-time selectors or external calls were introduced. The optimization used failure examples and expected classes. These corrections can be specific to the observed states.

## Replay after all five repairs

| Earlier panel | Decisions | DorySteady | Full 202 proposal | Final repair |
|---|---:|---:|---:|---:|
| 202 replay and swaps | 2,400 | 2,072 | 2,083 | 2,084 |
| 203 calibration | 600 | 462 | 466 | 466 |
| Replication A | 1,200 | 962 | 964 | 965 |
| Replication B | 1,200 | 931 | 935 | 937 |
| Single command | 528 | 369 | 371 | 372 |
| **Combined retrospective replay** | **5,928** | **4,796** | **4,819** | **4,824** |

All 28 gains over DorySteady were preserved. Five cases lost by the earlier proposal were recovered. The five disputed cases were each checked at batch sizes 1, 8, 32, 64 and 150. All 25 margins were above 0.20. The minimum observed lead was 0.343 logits. The batch check covered these five cases only. The model has many remaining errors. The mixed-input controls were scored separately and are excluded from the 5,928.

## Language and execution controls

The five-row candidate preserved all 16 core function passes. One completion changed while still passing. In the harder set, five passed, one failed and two were ungraded, with identical completions. Teacher-forced arithmetic remained at 95/96. Valid class-word completions remained at 30/40. Of 7,056 text positions, one prediction changed from occurrence to occurrences, matching the recorded next word. No new visual class word appeared. These checks cover a finite set of tasks.

## Audit and limits

Run `python evidence/retention.py` to recompute paired counts and the measured margin floor from evidence/retention.json. See ANCHORS.md for the individual editor, multi-input solver and numerical checks. Earlier results remain under RESEARCH.md and METHODS.md. The portable release includes no Dory or donor weights, private checkpoints, recordings, speaker identifiers or photos. A new untouched speaker cohort is needed to evaluate the final repair.

Data sources are the CIFAR-10 test split from uoft-cs/cifar10 and Pete Warden's Speech Commands v0.02, distributed under CC BY 4.0 for speech. Audio was decoded to mono 16 kHz, windowed and encoded with the host's speech prefix. These are internal experiments without external review.
