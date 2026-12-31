# When an edit wins and still breaks an answer

**Neuron Workshop 207 · 16 December 2026**  
[Start here](START%20HERE.html) · [Field guide](FIELDGUIDE.md) · [Find a tool](TOOLBOX.html) · [Inspect the conflicting cases](CONFLICT.html)

The main edit retained all 5,112 protected decisions and solved the other 816 familiar cases in five replay layouts. On 8,000 separate sensory decisions it gained 1,733 and lost 224. A later repair recovered 467 of 477 reading losses while retaining the first edit’s sensory choices. It still missed 16 previously correct reading positions. **The toolkit is ready for experiments. The model stays in research.**

## What changed inside Dory

These runs used a local Dory research host with recurrent decoder blocks. The combined experiment widened attention and feedforward projections, changed existing weight coordinates and introduced learned and engineered paths. New signals can affect the shared residual stream before the final readout. The harness still installs connections, prepares inputs, carries state and reads measurements. The arithmetic circuit implements a bounded algorithm with neural operations. The spatial memories and motion path also have explicit designs. These tests do not establish an autonomous, generally multimodal model.

The photo and sound tasks start from saved sensory states computed from pixels and recordings using a vision prefix and three Whisper encoder blocks. Instructions distinguish four tasks. One asks for a direction, two ask for the object on the indicated side or opposite side, and one provides an object identity and asks where to find it without speech. They are restricted choices. This does not test conversation, original image generation or listening while speaking.

### Did the new neurons have zero weights?

An early width-preserving prototype temporarily replaced 32 extra channels with 12 sensory channels and 20 empty positions. That run cannot establish coexistence. It did not overwrite the source checkpoint. The corrected path at block 34 stacks 7,168 host channels, 32 inherited channels and 12 additional sensory channels before the shared down projection. The 32 inherited channels retained their stored values. The separate arithmetic addition also had 12 connected channels.

* The storage check found input and output connections on all 264,212 channels in 36 selected host sites and on all 1,754 channels in four inherited additions. Every checked entry of the two new 12-channel banks was nonzero.
* Connectivity, firing on a particular panel and influence on an answer are different tests. Ten of the 12 sensory channels fired in the measured activity check. A zero activation can arise from a closed gate or rounding. Some attention query and key weights were deliberately zero for uniform attention. The count above concerns the checked feedforward paths.
* A separate rounding test found differences even when a synthetic extension contributed nothing. The distribution computes the inherited activation at its original width. The original 400-case diagnostic found 43 mismatches. The corrected implementation passed 1,400 checks. This is a library fix after the model study. The frozen results were not regenerated under that fix.

## A conflict that strength alone could not fix

Two requirements from a 5,928-case panel had disjoint sets of acceptable strengths on the sampled grid. The [conflict viewer](CONFLICT.html) lets you test each of the 12 strengths. A search over coupled choices still missed one protection threshold. The weakest competing margin was 0.899928 of the earlier value against a required 0.90. It was a failed guard even though every answer was correct.

The next experiment changed the direction of the connection. It added 2,509 changed values to an earlier 5,105 and kept 10 scale changes. All three full checks met the threshold. A later combined run used widths 121 and 83 in order and 56, 113 and 72 shuffled. It passed 5,928 of 5,928 in each. These cases informed the repair. Five runs on them still represent only 5,928 distinct decisions.

## Transfer to other photos and recordings

The comparison below uses the physical 206 reference and the locked combined edit. Each board contributes eight decisions. The primary panel uses two photographs per board from CIFAR-10.1 and new recordings from 1,456 previously encountered speakers. It keeps all 1,000 boards, including two flagged by a near-neighbor screen. The other panels use the same task design. A2 and B2 reuse the photos from A and B with different audio. Do not sum those populations as independent cases.

| Panel | Decisions | Earlier | Edited | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| A | 1,600 | 1,257 | 1,504 | 275 | 28 |
| B | 1,600 | 1,222 | 1,487 | 310 | 45 |
| A2 | 1,600 | 1,134 | 1,394 | 353 | 93 |
| B2 | 1,600 | 1,119 | 1,419 | 371 | 71 |
| Paired voices | 400 | 263 | 359 | 111 | 15 |
| External | 8,000 | 5,662 | 7,171 | 1,733 | 224 |
| External after screening | 7,984 | 5,650 | 7,155 | 1,729 | 224 |

The primary gain was 18.86 percentage points. Resampling whole boards gave a 95% interval of 17.71 to 20.03 points, conditional on this sample. The two layouts were width 113 and shuffled width 72. Of the gains, 1,730 appeared in both. Of the losses, 223 appeared in both. Whole boards with eight correct answers rose from 128 to 625 in the first layout and from 128 to 624 when both layouts had to succeed.

A stronger check crosses both spoken directions with both instructions. The answer should switch on either intervention and return to its original value when both change. Stable switches increased from 365 to 750 boards. Only 678 of those 750 also named the right objects. A stable internal rule can confidently give the wrong answer.

### Which connection mattered?

For 2,000 same-side decisions, the early readout was correct 1,843 times and the final answer 1,745 times. In 132 cases the early choice was right and the answer ended wrong. In 34 the later path rescued a mistake. Those counts point to different repairs.

Swapping a 50-value signal between categories changed 1,644 final decisions. A within-category substitution changed 241. Copying a value to itself reproduced the original result. Passing the substitution through the ordinary path alone gave the same choices as changing both paths. Changing only the extra readers shifted scores and changed zero top choices. Swapping the spoken direction within a board changed 1,596 choices. These are local intervention results. They do not establish that the extra readers are necessary.

## Grade the answer, then trace it

The integer task uses unsigned operands with one to three digits. It supports addition, subtraction, multiplication and a parenthesized sum or difference times another number. The full host decoded greedily. The evaluator checks the completion and the value separately. Earlier values below include correct alternatives. Of the earlier 1,110 correct values, 1,095 also had the exact requested form.

| Generated questions | Earlier value correct | Edited value correct | Lost |
|---|---:|---:|---:|
| Reserved | 297 / 384 | 384 / 384 | 0 |
| Advanced | 411 / 768 | 768 / 768 | 0 |
| Balanced | 402 / 768 | 768 / 768 | 0 |
| Changed instructions | 160 / 256 | 253 / 256 | 0 |
| Different frames | 63 / 128 | 116 / 128 | 0 |

The first three panels had identical edited token lists at width 36 and shuffled width 47. A separate exposed arithmetic check rose from 563 to 640 of 640 on both schedules. The harder code check kept five passes out of eight. Two generations stopped at the length limit and one failed. One incomplete answer changed. This small code panel cannot exclude code regressions.

For every question in the last two rows, a paired control kept the expression and changed the request. The math path transmitted on 108 of 384 controls. Responses changed on 147, including 54 changes with the path quiet. A supplementary rubric graded 208 explicit requests. Five definitely improved and 20 definitely regressed. The other requests were outside this rubric. Never count a false activation alone as a wrong answer.

One loss was a yes/no question while the arithmetic route was silent. The wrong decision persisted at widths 36, 1, 17 and reversed 36. The first residual difference occurred at layer 9 on its first visit. We sampled 19 of 56 visits using the observed trace. At nine, sending an edited state into the earlier model transferred the error. At six, sending the earlier state back restored the decision. All six worked in both directions. They show where one decision can be changed downstream. They do not identify six independent causes.

### Another controller and another test

Before collecting new answers we froze an additional controller that can reduce the arithmetic signal. A preflight found that a rehearsal script used 19 directions and the actual candidate used 22. We bound the new fit to those 22, checked all 7,216 recorded decisions, and kept the question set unchanged. This follow-up is separate from the original locked comparison.

All 120 new single-number requests passed with both edits. The accompanying 120 nonstandard requests were harder. The host passed 64, the first edit 60 and the later controller 68. A shuffled repeat of the later controller passed 66. Comparing both repeats against the first edit, seven controls improved consistently and one prior success was at risk. Against the host, eight improved consistently and six prior successes were at risk. Four of those six failed both times. The two that changed grade in the repeat had no transmitted arithmetic signal.

When revisiting the 208 previously graded controls, the second controller recovered 14 definite failures of the first edit with no definite reverse change among those controls. One earlier correct numeric response failed. The updated controller still passed all 5,928 familiar sensory decisions at shuffled width 113. Even a controller that matches every calibration response needs new tests.

### Ordinary reading remains a release blocker

The text baseline was the research host with its previous shared edits and attention settings. This differs from the physical 206 photo comparison. On 480 WikiText test excerpts, next-token hits fell from 11,785 to 11,399 of 30,237. The edit gained 91 and lost 477. Average negative log likelihood rose from 3.3695 to 3.6105. A 24-excerpt training diagnostic rose from 643 to 644 hits by the time the first three inherited banks were installed, then fell to 622 with the block 34 bank. These are incremental additions in one order. Interactions may depend on the order.

### A repair that protects the sensory gains

[Follow the same decisions through four versions](REPAIR.html). After observing the failures we ran a separate repair study. The previous test panels now serve as replay checks. No held-out question or target was used to fit a weight. The proposed changes and interpretation were informed by earlier failures.

We measured an existing signal at the first attention block. A learned gain from this signal multiplied the outputs of selected up projections in blocks 9, 17, 26 and 34, including both visits to the repeated blocks. Six candidate profiles were compared on 24 training excerpts and 144 familiar sensory decisions. The selected profile used a minimum activity multiplier of 1/16,384 when the signal was absent. This is strong suppression on text. The stored neuron weights remained unchanged by this modulation.

| Checkpoint | Reading hits of 30,237 | Mean log loss | Sensory hits of 8,000 |
|---|---:|---:|---:|
| Earlier reference for each task | 11,785 | 3.36951 | 5,662 |
| First combined edit | 11,399 | 3.61049 | 7,171 |
| Six measured directions | 11,791 | 3.36960 | 7,157 |
| Wider energy measurement | 11,791 | 3.36960 | 7,171 |

Both links restored the yes/no decision in all four layouts. We also checked the full answer in the original layout. Of 477 reading losses, 467 recovered. Only 10 of the 91 new reading wins survived. Twelve previously missed positions became correct and six previously retained successes were lost. Relative to the earlier host, the result is 22 gains and 16 losses, with slightly worse mean log loss. This narrow result needs an independent text test.

The first detector weakened the sensory path on 50 decisions. This lost 16 first-edit answers and gained two. We kept its six projection rows and added 50 rows to impose a lower bound on measured energy across directions. The radius used the minimum source norm on 20,480 training states divided by 16. For a stress test, 2,000 synthetic rotations into the earlier null space went from zero to 2,000 full-strength signals. Rotations here concern a hidden vector.

The wider version matched every first-edit choice and margin across all 8,000 external decisions in both layouts. It matched all 5,928 familiar choices and margins in one recheck. This removes the damage from the first reading repair and also gives up its two extra sensory gains. All 224 original external losses remain in the first layout.

On reading, 289,381 previously nonzero up-projection values rounded to zero after scaling, out of 106,782,720 measured values across the selected slices and visits. The same check found zero additional underflows on 8,000 sensory decisions at width 113. These counts refer to individual activations. No neuron or weight was deleted to obtain these results. Energy alone is a poor choice if a source also carries large unrelated signals.

## What the visual and temporal tests establish

A separate two-frame study passed earlier and current images to an engineered path in the host, with no text question. A decoder reconstructed the predicted frame from an internal state. Training used 12 translations on other photographs. Each test reused 156 subjects with two opposite trajectories and identical present frames. Background and scale changed between panels. The study used small photographs on constructed scenes. Motion was prescribed.

| Background | Correct confident direction | Repeated present as history | Predicted error | Copy current frame |
|---|---:|---:|---:|---:|
| Smooth | 312 / 312 | 115 / 312 | 0.0691 | 0.3183 |
| Textured | 312 / 312 | 114 / 312 | 0.0836 | 0.3247 |

Error is root mean squared RGB error on pixels where a channel changed by more than 0.05 on a zero to one scale. Predictions are clipped to that scale. Full-frame errors were 0.0236 and 0.0436. Swapping the earlier image switched every direction. Cutting the relay removed every confident direction. Swaps after the cut left the measured final state unchanged. Streaming preserved the decoded direction and camera state, with some later numerical differences. The measurements establish controlled extrapolation. They leave unseen motion, physical prediction, independent planning and creative generation open.

The separate temporal transfer comparison improved from 370 to 389 of 432, gaining 31 and losing 12. On one 288-case subset, changing the cache schedule flipped one answer. Substituting a single timing value in each direction moved the predicted location and the answer. Self-copy controls left both unchanged.

The combined model also took text instructions about a two-by-two board. It answered 576 of 576 on new cases, 571 of 576 after reordering, 768 of 768 after two turns and 504 of 512 after three. Interference reduced this to 323 of 512. Only 128 correct responses also followed the complete measured internal path. These are discrete transitions, far from general 3D reasoning.

## Where the speedups apply

* On six real activation workloads, the ratio of the 206 median wall time to packed time ranged from 50.84× to 5,561.51×, including setup. Against the improved 207 serial implementation the ratios were 1.23, 17.22, 32.13, 0.58, 9.37 and 16.04. The fourth workload favors serial. Five repeats used four CPU threads. The largest relative difference from the singular-value reference was below 0.000001.
* A sparse synthetic search representing 67,108,864 joint choices took 19.82 ms, 2,079.50× faster than vectorized enumeration and 10,050.84× faster than dense enumeration. All found the same best score. At 16,384 choices the sparse method achieved only 0.62× the vectorized speed. Its advantage depends on sparse, correct dependencies.
* A fixed-state GPU readout screened 524,288 comparisons with matching choices, plus six complete host checks. Its median speed ratio was 6,003.18× warm and 227.68× with capture. A lookup comparison yielded 2,962.78× against full rescanning and 1.02× against binary search. These ratios apply only to those operations. No thousandfold model-wide speedup has been established.

## Check the record

Run `python evidence/frontier.py` to recheck the aggregate relationships using the standard library. The [numeric record](evidence/frontier.json) includes the joint transition tables, margins, timings, interventions, and counts. Read [the guide](FIELDGUIDE.md) to run small experiments locally. The source checkpoint, raw panels, stored activations and local galleries are excluded. The archive cannot reproduce the full host by itself. The private release record distinguishes the original lock from subsequent recovery attempts.
