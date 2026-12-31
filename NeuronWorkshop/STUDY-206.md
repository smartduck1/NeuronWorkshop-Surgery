# Inside a turn

**Dory learned a limited spatial prediction that its answers depend on.** We can recover a predicted future position before the question appears, replace that information and often change the answer in the expected direction. A second experiment carries it through another turn. These are supervised tasks on a four-corner board. A compact rule table is still a possible explanation. We have no evidence here for conscious imagery, general scene generation or autonomous planning.

[Inspect individual boards](IMAGINATION.html) · [Use the tools](IMAGINATION.md) · [Check the previous checkpoint](STUDY-205.md)

## The primary test

Dory received two sentences describing an object and a quarter turn. No image or tool request appeared in the prompt. We scored the highest logit in the entire vocabulary at the end of each of two fixed continuations. Column and row were asked in separate runs. The model could produce any word. Anything outside the intended single word was scored wrong. Both answers must be right to count a board. Two questions about a single board are related observations.

| Same model settings within each comparison | Prior correct | Edited correct | Newly right | Previously right lost | Both axes right |
|---|---:|---:|---:|---:|---:|
| Single turn, new nouns, original wider calculation | 126/256 | 212/256 | 93 | 7 | 30 → 89 of 128 |
| Single turn, new wording, original wider calculation | 284/576 | 320/576 | 142 | 106 | 68 → 81 of 288 |
| Single turn, new nouns, tiled calculation | 126/256 | 211/256 | 92 | 7 | 30 → 89 of 128 |
| Single turn, new wording, tiled calculation | 284/576 | 321/576 | 143 | 106 | 68 → 81 of 288 |
| Two turns, tiled one-turn path versus 205 | 96/192 | 96/192 | 35 | 35 | 24 → 16 of 96 |
| Two turns, new path versus one-turn path, revisited | 96/192 | 154/192 | 60 | 2 | 16 → 61 of 96 |
| Two turns, new path versus one-turn path, fresh nouns | 95/192 | 143/192 | 49 | 1 | 11 → 50 of 96 |
| Two turns, new path versus one-turn path, changed wording | 98/192 | 98/192 | 0 | 0 | 11 → 11 of 96 |

The first four rows compare with version 205. Tiling preserves the calculation shapes of older channels. The two implementations use the same 55 added channels and differ in numerical evaluation. The last three rows compare with the 55-channel tiled model. They do not compare fresh examples with an unedited host. The first two-turn failure motivated training the second path. The original cases became a development check at that point.

## What changed inside the network

DorySteady ran with the earlier 203 recovery and the 205 mixed MLP and attention weights. We left existing rows in place. All changes are reversible. Indices below start at zero.

1. **Construct a visual coordinate frame.** A 32 by 32 board used four placements of the same decal on a matched background. We measured the first 22 layers of the existing visual encoder. A singular value decomposition of the four mean placement contrasts from 32 training textures gave three directions. With within-texture centering, all 32 views of eight other textures matched the correct position. This calibration uses all placements of the same texture. We ran a separate single-image test below.
2. **Find where the initial state still exists.** With a regularized readout the starting position was recoverable on 94 of 96 development boards at block 3 and 60 at block 28. A late-only attempt got 131 of 192 answers. The direct path from block 3 to the answer layer got 110. A decoder sweep encountered an ill-conditioned solve. We retained the training captures, raised the lower regularization bound and tested a new path.
3. **Write at block 3.** We estimated natural response directions by presenting the four visual prototypes in both image slots across 40 backgrounds. Hidden states at the end of the story trained a small predictor of the starting visual code and motion. A paired gated-product fit learned the code of the next state. Its 50 rows operate on all tokens, with an event direction trained to stay quiet on controls. The teacher used analytic rotation labels. Neither the formula nor an answer lookup runs during normal inference.
4. **Relay at 28.** We varied the prediction independently across four prototypes and a blank for each of 112 training stories, each with both questions. We fitted three channels to recover the visual state after the recurrent body. We used transport directions measured through the model’s own attention. The unforced model never receives these teacher substitutions.
5. **Read at 34.** Two channels learn to express the appropriate coordinate using existing word directions. Their training crossed 192 stories and both questions with four states, weaker versions and a blank. This is a task-specific readout. It favors the four answer words. No post-generation filter chooses an answer. The best development run got 172/192. Erasing the early or middle signal cut this to 86 or 101.
6. **Add a later transition.** On the initial two-turn test the block 28 signal at the second event was below threshold on every board. We added 50 rows at block 30. On nine training nouns, all 16 two-turn combinations and four independently substituted first states trained the second transition. The block 34 readout remained frozen. Four separate development nouns selected gain and regularization. Six fresh nouns per follow-up condition checked the change. We kept this 105-channel branch separate.

The one-turn fit used 1,152 story prefixes with 20 training nouns. Six development nouns supplied 96 boards. Eight other nouns with two familiar descriptions supplied 128 test boards. Twelve more with three held-out descriptions supplied 288. Every single-turn group covers four starts and both directions. The initial and final positions recur in training. The wording of the question never changes. The new-noun tests measure transfer of an operation over familiar combinations. They cannot exclude memorization of the eight transitions.

## Does the state influence the answer?

In the wider implementation, we removed the question and stopped at block 3. Its strongest visual contrast matched the target on 128/128 and 185/288 boards. The corresponding signals with the questions had mean cosine similarity above 0.99998. We also checked clean full forwards against instrumented ones. The two implementations both yielded exactly the same early corner counts. The tiled relay at 28 matched 116/128 and 75/288. On the harder set 48 of the 288 signals at 28 fell below the norm threshold of 0.001.

We changed only the outgoing contribution of the newly written channels at the shared position. A donor had the same noun, wording and turn but the other question. We changed either the coordinate needed for the current answer or just the other coordinate. In the two-turn version the donor changes an intermediate coordinate chosen to flip the required final axis. We report the two axes separately. A cut subtracts a write after normalization. Substitution was restricted to the causal tests.

| Tiled condition | Full accuracy | Erase early | Follow intended replacement | Keep original on unrelated swap | Selective on the same question |
|---|---:|---:|---:|---:|---:|
| One turn, new nouns | 211/256 | 129 | 221 | 214 | 167/211 |
| One turn, new wording | 321/576 | 302 | 302 | 321 | 37/321 |
| Two turns, revisited | 154/192 | 97 | 155 | 152 | 93/154 |
| Two turns, fresh nouns | 143/192 | 96 | 145 | 145 | 63/143 |
| Two turns, changed wording | 98/192 | 97 | 97 | 98 | 5/98 |

The fourth column scores the donor’s expected word under the recipient’s question. An originally wrong answer can inflate that total. The last column is stricter. It requires that the same answer starts correct, follows the relevant change and stays correct when the unrelated coordinate changes. On the wider single-turn model, restoring the original block 28 contribution after erasing block 3 recovered 80 of 83 individual losses on familiar wording and 29 of 31 on new wording. We estimated the added contribution in float32 against lower-precision computation. A same-state swap changed the number correct by one on the fresh two-turn set. Treat small differences cautiously.

On fresh two-turn nouns the first and second signals picked the right corner on 80 and 83 of 96 boards. Of the 49 missed answers, 41 still had the correct axis at both measured sites. This points to an opportunity between the second state and the answer. On the changed wording the first signal was right on 90 boards but the second was silent on all 96. A trace marks the first observed mismatch. It cannot by itself identify the cause.

## Does the geometry carry across vision and language?

We placed 128 further image textures, each in four positions, through the visual encoder. We projected a question-free text forecast back into the fitted visual contrast space. We ranked the four shuffled feature vectors of each texture by inner product. No labels entered the ranking. Candidate images vary only by placement. The harder text panel reuses the same image groups.

| Text-only forecast compared with four real encoder outputs | Aligned | Axes cycled | Stories shuffled |
|---|---:|---:|---:|
| New nouns | 116/128 | 26/128 | 43/128 |
| New wording | 179/288 | 68/288 | 76/288 |

In reverse, one independent visual position was assigned per story. Every pair of original and assigned corners appeared eight times. Using a fixed training center and one image at a time, we decoded 71 of 128 whole corners. We projected each measured image signal into the early output directions, using the same magnitude for all images. No corner label entered this conversion. The ordinary model agreed with the assigned visual axis on 131/256 answers. The intervention raised that to 184/256. Cycling the coordinates gave 136/256. Among 128 conflicts between image and story, 24, 88 and 69 answers followed the assigned image respectively. These were controlled substitutions. The system has no demonstrated ability to decide independently to look at a picture or to generate image pixels. The visual basis was explicitly built into the experiment. An abstract spatial code could account for the result.

## Checking earlier capabilities

On a Quadro RTX 5000, widening the matrices changed 49 historical predictions over eight passes. It lost case 2956 from the 5,307 common successes and two previous successes on 141 singleton trials. Two independent photo panels had 17 prediction changes with six losses and five gains. Zeroing every new weight at the new width reproduced every photo prediction of the wide model. This control isolates a shape-dependent numerical effect. It does not identify the exact kernel.

We split the original and added columns into two calculation tiles with one shared L2 denominator. Both take the same hidden state and contribute to the same output. The single-turn version matched every 205 prediction on 5,928 cases across eight schedules, all 4,800 photo predictions and the 138/141 singleton successes. The previous 5,307 common successes include all 5,112 original wins. Prior losses against version 204 remain. The historical set informed earlier calibration.

All 96 arithmetic prefixes and 16 basic code checks passed. The tiled model kept 282/288 separate arithmetic answers, including the same six misses. The wider estimate of 283 disappeared. The harder code tasks kept five passes, one failure and two ungraded responses. Two of 6,816 ordinary next-token decisions changed with tiling. The earlier 240-case text panel remained at 135 unrestricted and 215 restricted correct with no lost successes.

## How much does wording matter?

To avoid counting related questions as independent evidence we resampled groups of nouns and, separately, groups of motions with replacement 3,000 times. The movement-group 95% percentile interval for improvement was +18.4 to +49.6 percentage points on familiar wording, −15.1 to +28.8 on unfamiliar wording and +16.7 to +33.9 on fresh two-turn nouns. The single-turn transfer estimate is uncertain. There are only eight single-turn combinations and sixteen double-turn combinations. These intervals describe sensitivity to the groups in this task. They cannot predict performance on arbitrary descriptions.

## Research context

The distinction between a decodable signal and a signal that actually affects decisions motivated the erase, swap and restore tests. Relevant reading includes *Imagination Helps Visual Reasoning, But Not Yet in Latent Space* (arXiv 2602.22766) and *Pathways of Visual Information Flow in Vision-Language Models* (arXiv 2607.03358). This study uses a different model and supervised intervention design. It makes no claim to reproduce either paper.

## A second event that failed to activate

The 105-channel model initially retained the same correctness on all eight historical schedules. One incorrect prediction on each schedule changed to a different incorrect output. It kept the same 138 singleton successes, 282 separate arithmetic answers and all earlier code passes. It changed ten ordinary next-token predictions. The second transition fired on 48 photo inputs without changing any of the 4,800 decisions.

The shared timing direction enters both halves of the paired gate matrix. We changed this one direction in the gate projection at block 30. All up projections, output columns, and the other layers remained fixed. We fitted event boundaries using six ways to describe the second turn. Only the original phrasing was reused from the previous timing fit. Other token positions, 96 ordinary text sequences and 600 historical sensor examples were negatives. No answer labels were used in that adjustment. The original failed wording informed the investigation and was kept separate from the new tests.

| Two-turn panel | Original → revised | Gains | Losses | Both correct | After cutting the first state |
|---|---:|---:|---:|---:|---:|
| Blocked description, revisited | 98 → 126 of 192 | 34 | 6 | 11 → 36 | 96 |
| Previous fresh nouns, repeated | 143 → 143 of 192 | 0 | 0 | 50 → 50 | 96 |
| New wording A | 64 → 88 of 128 | 30 | 6 | 9 → 28 | 63 |
| New wording B | 62 → 68 of 128 | 19 | 13 | 5 → 14 | 66 |

All 640 ordinary outputs matched clean full forwards with no interventions. On the originally blocked description, median gate input increased from −34.79 to 14.80. The revised state matched 146 of 192 position reads. On wording B it matched only 54 of 128. Cutting the first state reduced correct answers there by only two. The movement-group interval for the last gain was −7.0 to +18.0 percentage points. We cannot claim reliable transfer to arbitrary wording.

The revised model exactly matched 205 on all 47,424 historical predictions across the eight batch schedules. It retained all 5,307 common successes and the same 138/141 singleton successes. The final timing edit preserved all 832 earlier single-turn decisions and all 4,800 independent photo predictions. The new tile gave zero output on those photos. Both arithmetic panels retained their earlier successes. The earlier text panel was unchanged in correctness. All 16 basic code trials produced identical outputs, with five passes and two ungraded outputs on eight harder code trials. Two ordinary text positions changed in 6,816. The older replay panel was used for timing controls. It measures retention of previously tested cases.

## Ruling out question leakage and small-set shortcuts

Two runs with the same story and different questions sometimes gave slightly different vector magnitudes. On all three initial double-turn panels, replacing both questions with identical padding at the original shape reproduced every measured block 28 and 30 vector exactly. The differences between adjacent batch positions remained. Swapping the questions on the revisited panel also left every corresponding vector unchanged. Removing the suffix and shortening the batch changed two of 192 final position readings on the fresh-noun panel. The other two panels showed no changed positions. The evidence is consistent with execution-shape sensitivity. No particular arithmetic kernel was identified.

The ordinary experiment still exposed all eight transitions during fitting. We therefore ran a separate, partial holdout. On each fold we excluded every repetition of one starting column, starting row and direction tuple from the early transition fit. This left 1,008 training prefixes. Each fold tested the missing operation on 12 development prefixes. We kept the existing hidden inputs, timing direction, hyperparameters and visual frame. This does not remove the operation from pretraining, prior selections or downstream layers.

| Representation for the isolated block 3 fit | All operations shown | One operation held out at a time |
|---|---:|---:|
| Three visual contrast features | 93/96 | 31/96 |
| Horizontal and vertical coordinates | 93/96 | 78/96 |
| Rotated coordinate frame | 93/96 | 78/96 |
| Incorrect diagonal correspondence A | 51/96 | 0/96 |
| Incorrect diagonal correspondence B | 47/96 | 0/96 |

These are float32 probe predictions from stored hidden inputs. They differ from the quantized and mounted Dory calculation. Using a two-dimensional square introduces a geometric assumption. It also reduces the writer to 32 rows. These trials cannot separate the effects of dimensionality, geometry and regularization. The result suggests fitting a factorized spatial representation and testing it in the full network on genuinely unseen operations. It does not establish that the present network can reason about arbitrary new motions.

See `evidence/diagnostics.py`, `evidence/holdout.py` and `evidence/precision.py` for the additional recounts. No experimental Dory weights were deployed or included in this research archive.
