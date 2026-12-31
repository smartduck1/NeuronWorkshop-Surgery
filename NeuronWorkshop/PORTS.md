# Earlier tools and today’s interfaces

Open **[Tool library](TOOLBOX.html)** for searchable modules, source locations, function signatures, related interfaces and examples from tests. Select **Earlier tools** to look up an old filename. The same map is in [PORTS.json](PORTS.json).

## What the checks mean

This edition catalogs **636 Python modules** across four packages, excluding package initializers. The older numbered editions were checked for the presence of their source modules, public top-level function and class definitions and directly defined public methods. This is a name and file audit. It cannot establish identical arguments, numerical behavior or hardware support.

| Edition | Modules found | Missing public methods |
|---|---:|---:|
| 201 | 20 | 0 |
| 202 | 26 | 0 |
| 203 | 29 | 0 |
| 204 | 34 | 0 |
| 205 | 43 | 0 |
| 206 | 52 | 0 |
| 207 | 297 | 0 |

## Earlier development sources

The inventory separately tracks **811 earlier source files** with **766 distinct file hashes**. These include older tests, local launchers, provider setup scripts, vendor code and research scripts. Counts refer to files. Several can map to one module. The archive omits private datasets, checkpoints and credentials. Some workflow entries require rebuilding a study on your own model.

“Named APIs retained” means that all recorded names except the main entry point match the current public interface. “Selected APIs” means that only some match. “Rebuilt interface” and workflow entries identify the new starting point. Each JSON record lists matching names, other names, duplicates by hash and links to relevant modules. A link is a suggested starting point. It does not imply a one-for-one replacement.

| Classification | Earlier files |
|---|---:|
| Device harness | 22 |
| Earlier test | 52 |
| Entry script | 32 |
| Hosted job | 11 |
| Named APIs retained | 73 |
| Provider integration | 5 |
| Rebuilt interface | 10 |
| Report viewer | 23 |
| Research workflow | 236 |
| Review and trace | 4 |
| Selected APIs | 200 |
| Study-specific | 107 |
| Support code | 5 |
| Third party | 31 |

## Following a check

The module guide distinguishes a test that entered a function body from one reached through a linked implementation. Test names were recorded during the release checks. Some modules are also exercised indirectly. A recorded call is evidence of execution only, and coverage of every option requires separate testing. The short code views are excerpts from tests. Run the full test command from the source folder to include imports and fixtures. Optional libraries and native clients may be needed. The source archive and all full bundles contain the tests.

| Observation | Modules |
|---|---:|
| Test reached | 629 |
| Via link | 7 |

## File index

For precise name-level details, open the migration tab in the library. The following compact index lists the primary preserved or suggested interface for each file.

### Chain tracing

| Earlier source | Status | Starting point |
|---|---|---|
| `lab189_chain/Open-Lab.ps1` | Entry script | `workshop_core.studio` |
| `lab189_chain/buildprobe.cmd` | Entry script | `workshop_core.studio` |
| `lab189_chain/check_explorer.py` | Report viewer | `workshop_core.studio` |
| `lab189_chain/prepare_native.py` | Research workflow | `workshop_core.delivery` |
| `lab189_chain/test_chaintrace.py` | Earlier test | `wsp_tools.wsp_chaintrace` |
| `lab189_chain/test_probes.py` | Earlier test | `wsp_tools.wsp_chaintrace` |
| `lab189_chain/test_review.py` | Earlier test | `wsp_tools.wsp_chaintrace` |
| `lab189_chain/verify_bundle.py` | Research workflow | `workshop_core.evaluation` |
| `lab189_chain/wsp_archive_trace.py` | Research workflow | `workshop_core.history` |
| `lab189_chain/wsp_causebook.py` | Named APIs retained | `wsp_tools.wsp_causebook` |
| `lab189_chain/wsp_chaintrace.py` | Named APIs retained | `wsp_tools.wsp_chaintrace` |
| `lab189_chain/wsp_compensate.py` | Research workflow | `workshop_core.campaign` |
| `lab189_chain/wsp_explore.py` | Research workflow | `workshop_core.campaign` |
| `lab189_chain/wsp_follow.py` | Selected APIs | `workshop_lab.chain.follow` |
| `lab189_chain/wsp_intervene.py` | Selected APIs | `workshop_lab.chain.intervene` |
| `lab189_chain/wsp_math_review.py` | Study-specific | `wsp_tools.wsp_chaintrace` |
| `lab189_chain/wsp_page_trace.py` | Selected APIs | `workshop_lab.chain.page_trace` |
| `lab189_chain/wsp_probe_case.py` | Research workflow | `workshop_core.signals` |
| `lab189_chain/wsp_q4_trace.py` | Support code | `workshop_lab.chain.q4_trace` |
| `lab189_chain/wsp_reader_bank.py` | Research workflow | `workshop_core.signals` |
| `lab189_chain/wsp_review_run.py` | Research workflow | `workshop_core.campaign` |
| `lab189_chain/wsp_route_repair.py` | Selected APIs | `workshop_lab.chain.route_repair` |
| `lab189_chain/wsp_route_verify.py` | Research workflow | `wsp_tools.wsp_chaintrace` |
| `lab189_chain/wsp_unseen_pages.py` | Research workflow | `workshop_core.media` |
| `lab189_chain/wsp_validate_weights.py` | Review and trace | `wsp_tools.wsp_surgery_doctor` |
| `lab189_chain/wsp_view.py` | Report viewer | `workshop_core.studio` |
| `lab189_chain/wsp_vote_guard.py` | Named APIs retained | `workshop_lab.chain.vote_guard` |

### Color and feedback

| Earlier source | Status | Starting point |
|---|---|---|
| `lab199_prism/art199.py` | Research workflow | `workshop_core.media` |
| `lab199_prism/audit199.py` | Study-specific | `workshop_lab.prism.field199` |
| `lab199_prism/base199.py` | Research workflow | `workshop_core.history` |
| `lab199_prism/bridge199.py` | Selected APIs | `workshop_lab.prism.bridge199` |
| `lab199_prism/capture199.py` | Research workflow | `workshop_core.signals` |
| `lab199_prism/colors199.py` | Research workflow | `workshop_core.media` |
| `lab199_prism/confirm199.py` | Research workflow | `workshop_core.evaluation` |
| `lab199_prism/conflicts199.py` | Research workflow | `workshop_core.campaign` |
| `lab199_prism/conversation199.py` | Research workflow | `workshop_core.port` |
| `lab199_prism/desk199.py` | Report viewer | `workshop_core.studio` |
| `lab199_prism/dream199.py` | Study-specific | `workshop_lab.prism.field199` |
| `lab199_prism/field199.py` | Named APIs retained | `workshop_lab.prism.field199` |
| `lab199_prism/fit199.py` | Research workflow | `workshop_core.campaign` |
| `lab199_prism/gallery199.py` | Report viewer | `workshop_core.studio` |
| `lab199_prism/holdout199.py` | Research workflow | `workshop_core.partition` |
| `lab199_prism/lab199.py` | Study-specific | `workshop_lab.prism.field199` |
| `lab199_prism/lex199.py` | Study-specific | `workshop_lab.prism.field199` |
| `lab199_prism/load199.py` | Research workflow | `workshop_core.history` |
| `lab199_prism/memo199.py` | Study-specific | `workshop_lab.prism.field199` |
| `lab199_prism/model199.py` | Study-specific | `workshop_lab.prism.field199` |
| `lab199_prism/optic199.py` | Named APIs retained | `workshop_lab.prism.optic199` |
| `lab199_prism/pack199.py` | Research workflow | `workshop_core.delivery` |
| `lab199_prism/prompts199.py` | Study-specific | `workshop_lab.prism.field199` |
| `lab199_prism/refine199.py` | Research workflow | `workshop_core.teacher` |
| `lab199_prism/release199.py` | Report viewer | `workshop_core.studio` |
| `lab199_prism/replay199.py` | Study-specific | `workshop_lab.prism.field199` |
| `lab199_prism/smoke199.py` | Research workflow | `workshop_core.evaluation` |
| `lab199_prism/stream199.py` | Research workflow | `workshop_core.port` |
| `lab199_prism/tests199.py` | Earlier test | `workshop_lab.prism.field199` |
| `lab199_prism/trainfield199.py` | Study-specific | `workshop_lab.prism.field199` |
| `lab199_prism/tune199.py` | Study-specific | `workshop_lab.prism.field199` |
| `lab199_prism/worker199.py` | Research workflow | `workshop_core.port` |
| `lab199_prism/zoom199.py` | Study-specific | `workshop_lab.prism.field199` |

### Connected grafts

| Earlier source | Status | Starting point |
|---|---|---|
| `lab200_graft/audit200.py` | Study-specific | `workshop_core.transplant` |
| `lab200_graft/bake200.py` | Research workflow | `workshop_core.delivery` |
| `lab200_graft/base200.py` | Research workflow | `workshop_core.history` |
| `lab200_graft/capture200.py` | Research workflow | `workshop_core.signals` |
| `lab200_graft/chain200.py` | Research workflow | `wsp_tools.wsp_chaintrace` |
| `lab200_graft/check200.py` | Report viewer | `workshop_core.studio` |
| `lab200_graft/compare200.py` | Study-specific | `workshop_core.transplant` |
| `lab200_graft/fit200.py` | Selected APIs | `workshop_lab.graft.fit200` |
| `lab200_graft/gallery200.py` | Report viewer | `workshop_core.studio` |
| `lab200_graft/host200.py` | Research workflow | `workshop_core.weave` |
| `lab200_graft/literal200.py` | Research workflow | `workshop_core.weave` |
| `lab200_graft/panel200.py` | Study-specific | `workshop_core.transplant` |
| `lab200_graft/probe200.py` | Selected APIs | `workshop_lab.graft.probe200` |
| `lab200_graft/rescue200.py` | Research workflow | `workshop_core.campaign` |
| `lab200_graft/series200.py` | Study-specific | `workshop_core.transplant` |
| `lab200_graft/splice200.py` | Selected APIs | `workshop_lab.graft.splice200` |
| `lab200_graft/steady200.py` | Study-specific | `workshop_core.transplant` |
| `lab200_graft/stimulus200.py` | Study-specific | `workshop_core.transplant` |
| `lab200_graft/trial200.py` | Selected APIs | `workshop_lab.graft.trial200` |
| `lab200_graft/try200.py` | Research workflow | `workshop_core.campaign` |

### Cross-runtime tests

| Earlier source | Status | Starting point |
|---|---|---|
| `lab187_cross/challenge.py` | Research workflow | `workshop_core.evaluation` |
| `lab187_cross/phone/kbbench/app/src/main/java/Bench.kt` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_cross/phone/kbbench/app/src/main/java/Editor.kt` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_cross/phone/kbbench/app/src/main/java/ProgressTest.kt` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_cross/phone/kbbench/app/src/main/java/SettingsTest.kt` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_cross/phone/kbbench/app/src/main/java/Typing.kt` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_cross/test_cross.py` | Earlier test | `wsp_tools.wsp_native_ab` |
| `lab187_cross/wsp_attribution.py` | Named APIs retained | `workshop_lab.storage.attribution` |
| `lab187_cross/wsp_challenge_report.py` | Report viewer | `workshop_core.studio` |
| `lab187_cross/wsp_crossrun.py` | Research workflow | `workshop_core.evaluation` |
| `lab187_cross/wsp_fingerprint.py` | Selected APIs | `workshop_lab.storage.fingerprint` |
| `lab187_cross/wsp_history.py` | Selected APIs | `workshop_lab.cross.history` |
| `lab187_cross/wsp_impact.py` | Named APIs retained | `workshop_lab.device.impact` |
| `lab187_cross/wsp_repeat.py` | Selected APIs | `workshop_lab.cross.repeat` |
| `lab187_cross/wsp_safepool.py` | Selected APIs | `workshop_lab.cross.safepool` |

### Device parity

| Earlier source | Status | Starting point |
|---|---|---|
| `lab186/ProbeActivity.kt` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab186/guards.py` | Study-specific | `wsp_tools.wsp_native_ab` |
| `lab186/paths186.py` | Study-specific | `wsp_tools.wsp_native_ab` |
| `lab186/probe.py` | Study-specific | `wsp_tools.wsp_native_ab` |
| `lab186/repeat186.py` | Study-specific | `wsp_tools.wsp_native_ab` |
| `lab186/test_186.py` | Earlier test | `wsp_tools.wsp_native_ab` |
| `lab186/voice_assets_186.py` | Research workflow | `workshop_core.media` |
| `lab186/wsp_cases.py` | Research workflow | `workshop_core.media` |
| `lab186/wsp_confirm.py` | Research workflow | `workshop_core.evaluation` |
| `lab186/wsp_design.py` | Research workflow | `wsp_tools.tolkio_alphaedit_joiner` |
| `lab186/wsp_device.py` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab186/wsp_difficulty.py` | Selected APIs | `workshop_lab.speech.difficulty` |
| `lab186/wsp_distribution.py` | Provider integration | `workshop_core.delivery` |
| `lab186/wsp_front.py` | Selected APIs | `workshop_lab.device.front` |
| `lab186/wsp_gain.py` | Research workflow | `wsp_tools.tolkio_alphaedit_joiner` |
| `lab186/wsp_guard.py` | Research workflow | `workshop_core.evaluation` |
| `lab186/wsp_history.py` | Selected APIs | `workshop_lab.device.history` |
| `lab186/wsp_identity.py` | Research workflow | `workshop_core.partition` |
| `lab186/wsp_impact.py` | Named APIs retained | `workshop_lab.device.impact` |
| `lab186/wsp_lossless.py` | Selected APIs | `workshop_lab.device.lossless` |
| `lab186/wsp_mt.py` | Research workflow | `workshop_core.media` |
| `lab186/wsp_r2.py` | Provider integration | `workshop_core.delivery` |
| `lab186/wsp_repeat_trace.py` | Research workflow | `workshop_core.evaluation` |
| `lab186/wsp_report186.py` | Report viewer | `workshop_core.studio` |
| `lab186/wsp_rescue.py` | Named APIs retained | `workshop_lab.device.rescue` |
| `lab186/wsp_verify186.py` | Research workflow | `workshop_core.evaluation` |

### Device sweeps

| Earlier source | Status | Starting point |
|---|---|---|
| `lab187_sweep/DecisionProbe.java` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/TextParity.kt` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/androidcheck/HeadProbe.java` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/androidcheck/android_probe.py` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/base-LangId.kt` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/capture_build.py` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/paired.py` | Named APIs retained | `workshop_lab.sweep.paired` |
| `lab187_sweep/run_parity.py` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/sweep_inputs.py` | Selected APIs | `workshop_lab.sweep.sweep_inputs` |
| `lab187_sweep/test_audit.py` | Earlier test | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/test_pages.py` | Earlier test | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/test_report.js` | Earlier test | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/wsp_audit.py` | Study-specific | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/wsp_checkpoint.py` | Research workflow | `workshop_core.history` |
| `lab187_sweep/wsp_conditions.py` | Selected APIs | `workshop_lab.sweep.conditions` |
| `lab187_sweep/wsp_decisions.py` | Study-specific | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/wsp_field.py` | Study-specific | `wsp_tools.wsp_native_ab` |
| `lab187_sweep/wsp_history.py` | Selected APIs | `workshop_lab.storage.history` |
| `lab187_sweep/wsp_lenses.py` | Selected APIs | `workshop_lab.sweep.lenses` |
| `lab187_sweep/wsp_pages.py` | Selected APIs | `workshop_lab.sweep.pages` |
| `lab187_sweep/wsp_store.py` | Named APIs retained | `workshop_lab.vision.store` |
| `lab187_sweep/wsp_stress.py` | Research workflow | `workshop_core.campaign` |
| `lab187_sweep/wsp_verify_heads.py` | Research workflow | `wsp_tools.tolkio_alphaedit_joiner` |

### Evidence

| Earlier source | Status | Starting point |
|---|---|---|
| `lab187_evidence/bench_build.cmd` | Entry script | `workshop_core.studio` |
| `lab187_evidence/test_wsp_evidence.py` | Earlier test | `workshop_core.evaluation` |
| `lab187_evidence/view_test.js` | Report viewer | `workshop_core.studio` |
| `lab187_evidence/wsp_bounds.py` | Selected APIs | `workshop_lab.evidence.bounds` |
| `lab187_evidence/wsp_calibrate.py` | Named APIs retained | `workshop_lab.evidence.calibrate` |
| `lab187_evidence/wsp_capacity.py` | Research workflow | `workshop_core.signals` |
| `lab187_evidence/wsp_carryover.py` | Research workflow | `workshop_core.campaign` |
| `lab187_evidence/wsp_check_models.py` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187_evidence/wsp_clock.py` | Selected APIs | `workshop_lab.evidence.clock` |
| `lab187_evidence/wsp_crossrun.py` | Research workflow | `workshop_core.evaluation` |
| `lab187_evidence/wsp_cube.py` | Selected APIs | `workshop_lab.evidence.cube` |
| `lab187_evidence/wsp_deck.py` | Selected APIs | `workshop_lab.evidence.deck` |
| `lab187_evidence/wsp_equivalence.py` | Named APIs retained | `workshop_lab.evidence.equivalence` |
| `lab187_evidence/wsp_geometry.py` | Selected APIs | `workshop_lab.evidence.geometry` |
| `lab187_evidence/wsp_health.py` | Selected APIs | `workshop_lab.evidence.health` |
| `lab187_evidence/wsp_history.py` | Selected APIs | `workshop_lab.storage.history` |
| `lab187_evidence/wsp_identify.py` | Selected APIs | `workshop_lab.evidence.identify` |
| `lab187_evidence/wsp_isolate.py` | Study-specific | `workshop_core.evaluation` |
| `lab187_evidence/wsp_lineage.py` | Selected APIs | `workshop_lab.evidence.lineage` |
| `lab187_evidence/wsp_native.py` | Research workflow | `workshop_core.delivery` |
| `lab187_evidence/wsp_portability.py` | Selected APIs | `workshop_lab.evidence.portability` |
| `lab187_evidence/wsp_repair.py` | Selected APIs | `workshop_lab.evidence.repair` |
| `lab187_evidence/wsp_replica.py` | Research workflow | `workshop_core.delivery` |
| `lab187_evidence/wsp_report.py` | Report viewer | `workshop_core.studio` |
| `lab187_evidence/wsp_review.py` | Support code | `workshop_lab.recovery.review` |
| `lab187_evidence/wsp_samepanel.py` | Research workflow | `workshop_core.partition` |
| `lab187_evidence/wsp_sentinels.py` | Named APIs retained | `workshop_lab.evidence.sentinels` |
| `lab187_evidence/wsp_series.py` | Research workflow | `workshop_core.campaign` |
| `lab187_evidence/wsp_snapshot.py` | Research workflow | `workshop_core.history` |
| `lab187_evidence/wsp_splice.py` | Rebuilt interface | `workshop_lab.recovery.splice` |
| `lab187_evidence/wsp_transfer.py` | Research workflow | `workshop_core.delivery` |
| `lab187_evidence/wsp_triplets.py` | Selected APIs | `workshop_lab.evidence.triplets` |
| `lab187_evidence/wsp_verdict.py` | Selected APIs | `workshop_lab.evidence.verdict` |

### Image and sound

| Earlier source | Status | Starting point |
|---|---|---|
| `lab194_studio/base194.py` | Research workflow | `workshop_core.history` |
| `lab194_studio/check194.py` | Report viewer | `workshop_core.studio` |
| `lab194_studio/collect194.py` | Research workflow | `workshop_core.signals` |
| `lab194_studio/external194.py` | Study-specific | `workshop_lab.studio.music194` |
| `lab194_studio/glyph194.py` | Research workflow | `workshop_core.media` |
| `lab194_studio/hear194.py` | Selected APIs | `workshop_lab.studio.hear194` |
| `lab194_studio/live194.py` | Research workflow | `workshop_core.port` |
| `lab194_studio/motion194.py` | Research workflow | `workshop_core.media` |
| `lab194_studio/music194.py` | Selected APIs | `workshop_lab.studio.music194` |
| `lab194_studio/ocr194.ps1` | Research workflow | `workshop_core.media` |
| `lab194_studio/pack194.py` | Research workflow | `workshop_core.delivery` |
| `lab194_studio/pair194.py` | Study-specific | `workshop_lab.studio.music194` |
| `lab194_studio/play194.py` | Study-specific | `workshop_lab.studio.music194` |
| `lab194_studio/qa194.py` | Study-specific | `workshop_lab.studio.music194` |
| `lab194_studio/release194.py` | Report viewer | `workshop_core.studio` |
| `lab194_studio/repair194.py` | Selected APIs | `workshop_lab.studio.repair194` |
| `lab194_studio/reserve194.py` | Research workflow | `workshop_core.partition` |
| `lab194_studio/scalar194.py` | Study-specific | `workshop_lab.studio.music194` |
| `lab194_studio/scene194.py` | Research workflow | `workshop_core.media` |
| `lab194_studio/studio194.py` | Study-specific | `workshop_lab.studio.music194` |
| `lab194_studio/tests194.py` | Earlier test | `workshop_lab.studio.music194` |
| `lab194_studio/visual194.py` | Research workflow | `workshop_core.media` |

### Initial workshops

| Earlier source | Status | Starting point |
|---|---|---|
| `frontier_20261212/WSP Demo.cmd` | Entry script | `workshop_core.studio` |
| `frontier_20261212/test_wsp_advanced.py` | Earlier test | `wsp_tools.wsp_lab` |
| `frontier_20261212/test_wsp_lab.py` | Earlier test | `wsp_tools.wsp_lab` |
| `frontier_20261212/test_wsp_portable.py` | Earlier test | `wsp_tools.wsp_lab` |
| `frontier_20261212/wsp_atlas.py` | Selected APIs | `workshop_lab.frontier.atlas` |
| `frontier_20261212/wsp_behavior.py` | Selected APIs | `workshop_lab.frontier.behavior` |
| `frontier_20261212/wsp_capture.py` | Rebuilt interface | `workshop_lab.frontier.capture` |
| `frontier_20261212/wsp_challenge.py` | Research workflow | `workshop_core.evaluation` |
| `frontier_20261212/wsp_codebook.py` | Selected APIs | `workshop_lab.frontier.codebook` |
| `frontier_20261212/wsp_constraints.py` | Selected APIs | `workshop_lab.frontier.constraints` |
| `frontier_20261212/wsp_delta.py` | Selected APIs | `workshop_lab.frontier.delta` |
| `frontier_20261212/wsp_dispatch.py` | Selected APIs | `workshop_lab.frontier.dispatch` |
| `frontier_20261212/wsp_factors.py` | Named APIs retained | `wsp_tools.wsp_factors` |
| `frontier_20261212/wsp_fresh.py` | Study-specific | `wsp_tools.wsp_lab` |
| `frontier_20261212/wsp_fullprobe.py` | Selected APIs | `workshop_lab.frontier.fullprobe` |
| `frontier_20261212/wsp_fwsp.py` | Named APIs retained | `wsp_tools.wsp_fwsp` |
| `frontier_20261212/wsp_lab.py` | Named APIs retained | `wsp_tools.wsp_lab` |
| `frontier_20261212/wsp_listen.py` | Research workflow | `workshop_core.media` |
| `frontier_20261212/wsp_pack.py` | Selected APIs | `workshop_lab.frontier.pack` |
| `frontier_20261212/wsp_phase.py` | Selected APIs | `workshop_lab.frontier.phase` |
| `frontier_20261212/wsp_play.py` | Selected APIs | `workshop_lab.frontier.play` |
| `frontier_20261212/wsp_precision.py` | Named APIs retained | `wsp_tools.wsp_precision` |
| `frontier_20261212/wsp_precision2.py` | Selected APIs | `workshop_lab.frontier.precision2` |
| `frontier_20261212/wsp_readout.py` | Selected APIs | `workshop_lab.frontier.readout` |
| `frontier_20261212/wsp_review.py` | Research workflow | `workshop_core.campaign` |
| `frontier_20261212/wsp_route_demo.py` | Selected APIs | `workshop_lab.frontier.route_demo` |
| `frontier_20261212/wsp_scale.py` | Selected APIs | `workshop_lab.frontier.scale` |
| `frontier_20261212/wsp_scope.py` | Selected APIs | `workshop_lab.frontier.scope` |
| `frontier_20261212/wsp_score.py` | Named APIs retained | `workshop_lab.frontier.score` |
| `frontier_20261212/wsp_signal_tracer.py` | Named APIs retained | `wsp_tools.wsp_signal_tracer` |
| `frontier_20261212/wsp_surgery_doctor.py` | Named APIs retained | `wsp_tools.wsp_surgery_doctor` |
| `frontier_20261212/wsp_surgery_toolkit.py` | Named APIs retained | `wsp_tools.wsp_surgery_toolkit` |
| `frontier_20261212/wsp_voice.py` | Selected APIs | `workshop_lab.frontier.voice` |
| `frontier_20261212/wsp_voice_audio.py` | Research workflow | `workshop_core.media` |
| `frontier_20261212/wsp_voice_rank.py` | Selected APIs | `workshop_lab.frontier.voice_rank` |

### Internal visual states

| Earlier source | Status | Starting point |
|---|---|---|
| `lab195_mind/audit195.py` | Study-specific | `workshop_lab.mind.thought195` |
| `lab195_mind/augment195.py` | Study-specific | `workshop_lab.mind.thought195` |
| `lab195_mind/base195.py` | Research workflow | `workshop_core.history` |
| `lab195_mind/cases195.py` | Study-specific | `workshop_lab.mind.thought195` |
| `lab195_mind/challenge195.py` | Research workflow | `workshop_core.evaluation` |
| `lab195_mind/curriculum195.py` | Research workflow | `workshop_core.teacher` |
| `lab195_mind/fit195.py` | Research workflow | `workshop_core.campaign` |
| `lab195_mind/gallery195.py` | Report viewer | `workshop_core.studio` |
| `lab195_mind/inner195.py` | Selected APIs | `workshop_lab.mind.inner195` |
| `lab195_mind/inspect195.py` | Research workflow | `workshop_core.signals` |
| `lab195_mind/language195.py` | Study-specific | `workshop_lab.mind.thought195` |
| `lab195_mind/learn_thought195.py` | Research workflow | `workshop_core.teacher` |
| `lab195_mind/loop195.py` | Study-specific | `workshop_lab.mind.thought195` |
| `lab195_mind/measure195.py` | Selected APIs | `workshop_lab.mind.measure195` |
| `lab195_mind/mind195.py` | Study-specific | `workshop_lab.mind.thought195` |
| `lab195_mind/pack195.py` | Research workflow | `workshop_core.delivery` |
| `lab195_mind/propose195.py` | Study-specific | `workshop_lab.mind.thought195` |
| `lab195_mind/repair195.py` | Research workflow | `workshop_core.campaign` |
| `lab195_mind/reserve195.py` | Research workflow | `workshop_core.partition` |
| `lab195_mind/score_challenge195.py` | Study-specific | `workshop_lab.mind.thought195` |
| `lab195_mind/sensitivity195.py` | Research workflow | `wsp_tools.wsp_chaintrace` |
| `lab195_mind/sight195.py` | Research workflow | `workshop_core.media` |
| `lab195_mind/test195.py` | Earlier test | `workshop_lab.mind.thought195` |
| `lab195_mind/tests195.py` | Earlier test | `workshop_lab.mind.thought195` |
| `lab195_mind/text195.py` | Study-specific | `workshop_lab.mind.thought195` |
| `lab195_mind/thought195.py` | Selected APIs | `workshop_lab.mind.thought195` |
| `lab195_mind/trace195.py` | Research workflow | `wsp_tools.wsp_chaintrace` |
| `lab195_mind/train195.py` | Study-specific | `workshop_lab.mind.thought195` |
| `lab195_mind/try195.py` | Research workflow | `workshop_core.campaign` |
| `lab195_mind/verify195.py` | Research workflow | `workshop_core.evaluation` |

### Live Surgery

| Earlier source | Status | Starting point |
|---|---|---|
| `lab190_live/Open-Live.ps1` | Entry script | `workshop_core.studio` |
| `lab190_live/buildgates.cmd` | Entry script | `workshop_core.studio` |
| `lab190_live/buildink.cmd` | Entry script | `workshop_core.studio` |
| `lab190_live/buildq.cmd` | Entry script | `workshop_core.studio` |
| `lab190_live/buildref.cmd` | Entry script | `workshop_core.studio` |
| `lab190_live/code_checks.py` | Named APIs retained | `wsp_tools.code_checks` |
| `lab190_live/code_witness.py` | Named APIs retained | `wsp_tools.code_witness` |
| `lab190_live/collect.py` | Research workflow | `workshop_core.signals` |
| `lab190_live/demo.py` | Study-specific | `wsp_tools.wsp_live_surgery` |
| `lab190_live/functional.py` | Study-specific | `wsp_tools.wsp_live_surgery` |
| `lab190_live/ink_compare.py` | Selected APIs | `workshop_lab.live.ink_compare` |
| `lab190_live/ink_native.py` | Rebuilt interface | `workshop_lab.live.ink_native` |
| `lab190_live/ink_repair.py` | Selected APIs | `workshop_lab.live.ink_repair` |
| `lab190_live/ink_selective.py` | Selected APIs | `workshop_lab.live.ink_selective` |
| `lab190_live/length_probe.py` | Research workflow | `workshop_core.prefix` |
| `lab190_live/live_results.py` | Selected APIs | `wsp_tools.live_results` |
| `lab190_live/live_rubric.py` | Named APIs retained | `wsp_tools.live_rubric` |
| `lab190_live/loader_audit.py` | Review and trace | `wsp_tools.wsp_surgery_doctor` |
| `lab190_live/native_q4_base.py` | Support code | `workshop_lab.live.native_q4_base` |
| `lab190_live/pinpoint.py` | Selected APIs | `workshop_lab.live.pinpoint` |
| `lab190_live/prepare_gates.py` | Study-specific | `wsp_tools.wsp_live_surgery` |
| `lab190_live/prepare_ink.py` | Study-specific | `wsp_tools.wsp_live_surgery` |
| `lab190_live/prepare_q.py` | Study-specific | `wsp_tools.wsp_live_surgery` |
| `lab190_live/prepare_reference.py` | Study-specific | `wsp_tools.wsp_live_surgery` |
| `lab190_live/q_native.py` | Selected APIs | `workshop_lab.live.q_native` |
| `lab190_live/q_refine.py` | Research workflow | `workshop_core.teacher` |
| `lab190_live/q_repair.py` | Selected APIs | `workshop_lab.live.q_repair` |
| `lab190_live/repair.py` | Selected APIs | `workshop_lab.live.repair` |
| `lab190_live/restore_sources.py` | Research workflow | `workshop_core.history` |
| `lab190_live/run_live.py` | Research workflow | `workshop_core.evaluation` |
| `lab190_live/test_code.py` | Earlier test | `wsp_tools.wsp_live_surgery` |
| `lab190_live/test_interactions.py` | Earlier test | `wsp_tools.wsp_live_surgery` |
| `lab190_live/test_live.py` | Earlier test | `wsp_tools.wsp_live_surgery` |
| `lab190_live/test_native.py` | Earlier test | `wsp_tools.wsp_live_surgery` |
| `lab190_live/test_search.py` | Earlier test | `wsp_tools.wsp_live_surgery` |
| `lab190_live/test_tx.py` | Earlier test | `wsp_tools.wsp_live_surgery` |
| `lab190_live/visual_report.py` | Report viewer | `workshop_core.studio` |

### Model transplantation

| Earlier source | Status | Starting point |
|---|---|---|
| `lab191_franken/abstain.py` | Selected APIs | `workshop_lab.synthesis.abstain` |
| `lab191_franken/bot.py` | Research workflow | `workshop_core.teacher` |
| `lab191_franken/build.py` | Research workflow | `workshop_core.weave` |
| `lab191_franken/catalog.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/directions.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/early.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/end_to_end.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/exchange.py` | Research workflow | `workshop_core.weave` |
| `lab191_franken/freeze.py` | Research workflow | `workshop_core.delivery` |
| `lab191_franken/functional.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/media.py` | Selected APIs | `workshop_lab.synthesis.media` |
| `lab191_franken/melded.py` | Selected APIs | `workshop_lab.synthesis.melded` |
| `lab191_franken/native.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/negatives.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/pilot.py` | Research workflow | `workshop_core.weave` |
| `lab191_franken/probe_depth.py` | Research workflow | `workshop_core.signals` |
| `lab191_franken/prove.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/read_depth.py` | Research workflow | `workshop_core.signals` |
| `lab191_franken/record.py` | Research workflow | `workshop_core.signals` |
| `lab191_franken/relay.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/relay_data.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/stress.py` | Research workflow | `workshop_core.evaluation` |
| `lab191_franken/stress_data.py` | Research workflow | `workshop_core.evaluation` |
| `lab191_franken/surgery.py` | Selected APIs | `workshop_lab.synthesis.surgery` |
| `lab191_franken/teacher.py` | Selected APIs | `workshop_lab.synthesis.teacher` |
| `lab191_franken/teacher_voice.py` | Research workflow | `workshop_core.media` |
| `lab191_franken/test_lab.py` | Earlier test | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/through.py` | Study-specific | `wsp_tools.wsp_frankenstining` |
| `lab191_franken/transfer.py` | Selected APIs | `workshop_lab.synthesis.transfer` |
| `lab191_franken/trial.py` | Research workflow | `workshop_core.weave` |
| `lab191_franken/validate.py` | Research workflow | `workshop_core.evaluation` |
| `lab191_franken/weave.py` | Research workflow | `workshop_core.weave` |
| `lab191_franken/wide.py` | Study-specific | `wsp_tools.wsp_frankenstining` |

### Original tools

| Earlier source | Status | Starting point |
|---|---|---|
| `Inkling2_Joint_Surgery_v3_Colab.ipynb` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `Qwen4_WSP_AntiSpiral_Coding_Colab.ipynb` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `WSP 185.cmd` | Entry script | `workshop_core.studio` |
| `WSP 186.cmd` | Entry script | `workshop_core.studio` |
| `WSP 187.cmd` | Entry script | `workshop_core.studio` |
| `WSP 188.cmd` | Entry script | `workshop_core.studio` |
| `WSP Frontier.cmd` | Entry script | `workshop_core.studio` |
| `WSP Lab.cmd` | Entry script | `workshop_core.studio` |
| `WSP Next.cmd` | Entry script | `workshop_core.studio` |
| `archive_checkpoints_to_h.py` | Provider integration | `workshop_core.delivery` |
| `audit_qwen4_layers_and_health.py` | Review and trace | `wsp_tools.wsp_surgery_doctor` |
| `backup_version.py` | Provider integration | `workshop_core.delivery` |
| `bench_mixed_asr.py` | Research workflow | `workshop_core.media` |
| `bench_spectral_mixed_asr.py` | Research workflow | `workshop_core.media` |
| `build_colab_package.py` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `build_qwen4_wsp_bundle.py` | Research workflow | `wsp_tools.wsp_qwen4_surgery_lab` |
| `cache_eval.py` | Research workflow | `workshop_core.media` |
| `cloud_dual_brain_and_bon.py` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `cloud_frontier_surgery_run.py` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `cloud_inkling_run.py` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `cloud_master_4in1_run.py` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `cloud_watchdog.py` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `cloud_weight_lab_run.py` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `eval_goal_pools_and_mtp.py` | Research workflow | `workshop_core.evaluation` |
| `eval_inkling_v4_and_wm.py` | Research workflow | `workshop_core.evaluation` |
| `eval_q4_c5_beat_c3_screen.py` | Research workflow | `workshop_core.evaluation` |
| `eval_q4_c5_full_28probe.py` | Research workflow | `workshop_core.evaluation` |
| `eval_q4_c6_wm_dbg_ab.py` | Research workflow | `workshop_core.evaluation` |
| `eval_q4_c7_rec_dpo_ab.py` | Research workflow | `workshop_core.evaluation` |
| `eval_q4_debug_bench.py` | Research workflow | `workshop_core.evaluation` |
| `eval_q4_drag_large_repo.py` | Research workflow | `workshop_core.evaluation` |
| `eval_q4_h200_surgery.py` | Research workflow | `workshop_core.evaluation` |
| `eval_q4_hard_stitch_and_tools.py` | Research workflow | `workshop_core.evaluation` |
| `eval_q4_stitch_project.py` | Research workflow | `workshop_core.evaluation` |
| `eval_v3_and_cfo_suite.py` | Research workflow | `workshop_core.evaluation` |
| `eval_whitematter_and_loop_surgery.py` | Research workflow | `workshop_core.evaluation` |
| `harvest_q4_dpo_and_teacher.py` | Research workflow | `workshop_core.teacher` |
| `inkling_loop_graft.py` | Selected APIs | `wsp_tools.inkling_loop_graft` |
| `integrate_v3_blackwell.py` | Study-specific | `wsp_tools.wsp_live_surgery` |
| `layer_doctor.py` | Selected APIs | `wsp_tools.layer_doctor` |
| `local_gpu_guard.py` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `local_strata_surgery_lab.py` | Research workflow | `wsp_tools.wsp_qwen4_surgery_lab` |
| `local_strata_surgery_round2.py` | Research workflow | `wsp_tools.wsp_qwen4_surgery_lab` |
| `mixed_quant_export.py` | Selected APIs | `wsp_tools.mixed_quant_export` |
| `pack_strata_implants.py` | Named APIs retained | `wsp_tools.pack_strata_implants` |
| `run_fwsp_and_verify_both.py` | Research workflow | `workshop_core.evaluation` |
| `run_v2_hybrid.py` | Research workflow | `workshop_core.evaluation` |
| `run_v2_stock.py` | Research workflow | `workshop_core.evaluation` |
| `run_v2_sweep.py` | Research workflow | `workshop_core.evaluation` |
| `ship_model.py` | Provider integration | `workshop_core.delivery` |
| `sweep_v3_layer_graft.py` | Research workflow | `wsp_tools.wsp_qwen4_surgery_lab` |
| `test_avds.py` | Earlier test | `wsp_tools.wsp_live_surgery` |
| `test_local_project_suite.py` | Earlier test | `wsp_tools.wsp_live_surgery` |
| `test_wsp_lab.py` | Earlier test | `wsp_tools.wsp_live_surgery` |
| `tolkio_alphaedit_joiner.py` | Named APIs retained | `wsp_tools.tolkio_alphaedit_joiner` |
| `tolkio_pulse_audit.py` | Selected APIs | `wsp_tools.tolkio_pulse_audit` |
| `train_lid_v2.py` | Research workflow | `workshop_core.media` |
| `tts_xray_opt.py` | Named APIs retained | `wsp_tools.tts_xray_opt` |
| `verify_3d_calc_and_2pass_live.py` | Research workflow | `workshop_core.evaluation` |
| `verify_deconflicted_and_fixes.py` | Review and trace | `wsp_tools.wsp_surgery_doctor` |
| `verify_full_local_stack.py` | Research workflow | `workshop_core.evaluation` |
| `verify_preread_live.py` | Research workflow | `workshop_core.prefix` |
| `verify_q4_thinkfix_and_fwsp.py` | Research workflow | `workshop_core.evaluation` |
| `verify_qwen4_looped_live.py` | Research workflow | `workshop_core.evaluation` |
| `verify_strata_wsp_live.py` | Research workflow | `workshop_core.evaluation` |
| `verify_upgraded_memory_and_spiral.py` | Research workflow | `workshop_core.evaluation` |
| `verify_v2_onnx.py` | Research workflow | `workshop_core.evaluation` |
| `volume_eval.py` | Research workflow | `workshop_core.media` |
| `watchdog.py` | Hosted job | `wsp_tools.wsp_cloud_watchdogs` |
| `weight_xray.py` | Selected APIs | `wsp_tools.weight_xray` |
| `wsp.py` | Selected APIs | `wsp_tools.wsp` |
| `wsp_anchor.py` | Entry script | `workshop_core.studio` |
| `wsp_attention_surgeon.py` | Selected APIs | `wsp_tools.wsp_attention_surgeon` |
| `wsp_automata.py` | Selected APIs | `wsp_tools.wsp_automata` |
| `wsp_backward_goal.py` | Selected APIs | `wsp_tools.wsp_backward_goal` |
| `wsp_bayes.py` | Selected APIs | `wsp_tools.wsp_bayes` |
| `wsp_behavior.py` | Selected APIs | `wsp_tools.wsp_behavior` |
| `wsp_bench.py` | Named APIs retained | `wsp_tools.wsp_bench` |
| `wsp_bench_hard.py` | Named APIs retained | `wsp_tools.wsp_bench_hard` |
| `wsp_calc.py` | Selected APIs | `wsp_tools.wsp_calc` |
| `wsp_circuit_tracer.py` | Selected APIs | `wsp_tools.wsp_circuit_tracer` |
| `wsp_cloud_watchdogs.py` | Named APIs retained | `wsp_tools.wsp_cloud_watchdogs` |
| `wsp_code_drag.py` | Named APIs retained | `wsp_tools.wsp_code_drag` |
| `wsp_coding.py` | Selected APIs | `wsp_tools.wsp_coding` |
| `wsp_compiler.py` | Selected APIs | `wsp_tools.wsp_compiler` |
| `wsp_computer_use_loop.py` | Selected APIs | `wsp_tools.wsp_computer_use_loop` |
| `wsp_connections.py` | Entry script | `workshop_core.studio` |
| `wsp_continuous_runtime.py` | Selected APIs | `wsp_tools.wsp_continuous_runtime` |
| `wsp_count_plan_bench.py` | Rebuilt interface | `wsp_tools.wsp_count_plan_bench` |
| `wsp_dpo_bestofn_distill.py` | Rebuilt interface | `wsp_tools.wsp_dpo_bestofn_distill` |
| `wsp_dual_brain_bridge.py` | Selected APIs | `wsp_tools.wsp_dual_brain_bridge` |
| `wsp_factors.py` | Named APIs retained | `wsp_tools.wsp_factors` |
| `wsp_fastweights.py` | Selected APIs | `wsp_tools.wsp_fastweights` |
| `wsp_feedback.py` | Entry script | `workshop_core.studio` |
| `wsp_flow198.py` | Entry script | `workshop_core.studio` |
| `wsp_frankenstining.py` | Rebuilt interface | `wsp_tools.wsp_frankenstining` |
| `wsp_frontier.py` | Entry script | `workshop_core.studio` |
| `wsp_frontier_eval.py` | Selected APIs | `wsp_tools.wsp_frontier_eval` |
| `wsp_fwsp.py` | Named APIs retained | `wsp_tools.wsp_fwsp` |
| `wsp_gate_repair.py` | Entry script | `workshop_core.studio` |
| `wsp_graft200.py` | Entry script | `workshop_core.studio` |
| `wsp_imagination.py` | Entry script | `workshop_core.studio` |
| `wsp_inkling2_runtime.py` | Selected APIs | `wsp_tools.wsp_inkling2_runtime` |
| `wsp_joint192.py` | Entry script | `workshop_core.studio` |
| `wsp_joint_v3_train.py` | Named APIs retained | `wsp_tools.wsp_joint_v3_train` |
| `wsp_lab.py` | Named APIs retained | `wsp_tools.wsp_lab` |
| `wsp_linalg.py` | Selected APIs | `wsp_tools.wsp_linalg` |
| `wsp_live_interactions.py` | Named APIs retained | `wsp_tools.wsp_live_interactions` |
| `wsp_live_port.py` | Named APIs retained | `wsp_tools.wsp_live_port` |
| `wsp_live_surgery.py` | Named APIs retained | `wsp_tools.wsp_live_surgery` |
| `wsp_logic.py` | Selected APIs | `wsp_tools.wsp_logic` |
| `wsp_math_engine.py` | Selected APIs | `wsp_tools.wsp_math_engine` |
| `wsp_metacog.py` | Selected APIs | `wsp_tools.wsp_metacog` |
| `wsp_micro_sim.py` | Selected APIs | `wsp_tools.wsp_micro_sim` |
| `wsp_mind195.py` | Entry script | `workshop_core.studio` |
| `wsp_motherboard.py` | Selected APIs | `wsp_tools.wsp_motherboard` |
| `wsp_native_ab.py` | Selected APIs | `wsp_tools.wsp_native_ab` |
| `wsp_numtheory.py` | Selected APIs | `wsp_tools.wsp_numtheory` |
| `wsp_paths193.py` | Entry script | `workshop_core.studio` |
| `wsp_precision.py` | Named APIs retained | `wsp_tools.wsp_precision` |
| `wsp_prism199.py` | Entry script | `workshop_core.studio` |
| `wsp_prompt_tuner.py` | Selected APIs | `wsp_tools.wsp_prompt_tuner` |
| `wsp_pulse_clock.py` | Selected APIs | `wsp_tools.wsp_pulse_clock` |
| `wsp_qwen4_lora_train.py` | Selected APIs | `wsp_tools.wsp_qwen4_lora_train` |
| `wsp_qwen4_surgery_lab.py` | Named APIs retained | `wsp_tools.wsp_qwen4_surgery_lab` |
| `wsp_readout.py` | Named APIs retained | `wsp_tools.wsp_readout` |
| `wsp_recursive_thought_rewriter.py` | Rebuilt interface | `wsp_tools.wsp_recursive_thought_rewriter` |
| `wsp_rolling_scratchpad.py` | Selected APIs | `wsp_tools.wsp_rolling_scratchpad` |
| `wsp_route_demo.py` | Selected APIs | `wsp_tools.wsp_route_demo` |
| `wsp_router.py` | Selected APIs | `wsp_tools.wsp_router` |
| `wsp_score.py` | Named APIs retained | `wsp_tools.wsp_score` |
| `wsp_sense196.py` | Entry script | `workshop_core.studio` |
| `wsp_signal_tracer.py` | Named APIs retained | `wsp_tools.wsp_signal_tracer` |
| `wsp_spatial3d.py` | Selected APIs | `wsp_tools.wsp_spatial3d` |
| `wsp_spectral.py` | Selected APIs | `wsp_tools.wsp_spectral` |
| `wsp_stability.py` | Entry script | `workshop_core.studio` |
| `wsp_stress_bench_v2.py` | Rebuilt interface | `wsp_tools.wsp_stress_bench_v2` |
| `wsp_studio194.py` | Entry script | `workshop_core.studio` |
| `wsp_surgery.py` | Named APIs retained | `wsp_tools.wsp_surgery` |
| `wsp_surgery_doctor.py` | Named APIs retained | `wsp_tools.wsp_surgery_doctor` |
| `wsp_surgery_toolkit.py` | Named APIs retained | `wsp_tools.wsp_surgery_toolkit` |
| `wsp_thinking_lessons.py` | Rebuilt interface | `wsp_tools.wsp_thinking_lessons` |
| `wsp_time_sense.py` | Selected APIs | `wsp_tools.wsp_time_sense` |
| `wsp_tool_lora_train.py` | Selected APIs | `wsp_tools.wsp_tool_lora_train` |
| `wsp_vision_transplant.py` | Selected APIs | `wsp_tools.wsp_vision_transplant` |
| `wsp_watchdog.py` | Selected APIs | `wsp_tools.wsp_watchdog` |
| `wsp_weight_classifier.py` | Named APIs retained | `wsp_tools.wsp_weight_classifier` |
| `wsp_weight_lab.py` | Selected APIs | `wsp_tools.wsp_weight_lab` |
| `wsp_whitematter_train.py` | Named APIs retained | `wsp_tools.wsp_whitematter_train` |
| `wsp_wire_tracer.py` | Selected APIs | `wsp_tools.wsp_wire_tracer` |
| `wsp_world197.py` | Entry script | `workshop_core.studio` |

### Prediction and planning

| Earlier source | Status | Starting point |
|---|---|---|
| `lab197_world/base197.py` | Research workflow | `workshop_core.history` |
| `lab197_world/base197_live.py` | Research workflow | `workshop_core.history` |
| `lab197_world/capture197.py` | Research workflow | `workshop_core.signals` |
| `lab197_world/check_games197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/deeper197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/echo197.py` | Named APIs retained | `workshop_lab.world.echo197` |
| `lab197_world/fall197.py` | Named APIs retained | `workshop_lab.world.fall197` |
| `lab197_world/fit_echo197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/fit_fall197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/fit_future197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/fit_revision197.py` | Research workflow | `wsp_tools.tolkio_alphaedit_joiner` |
| `lab197_world/fit_transfer197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/future197.py` | Selected APIs | `workshop_lab.world.future197` |
| `lab197_world/games197.py` | Selected APIs | `workshop_lab.world.games197` |
| `lab197_world/gate197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/least197.py` | Selected APIs | `workshop_lab.world.least197` |
| `lab197_world/live197.py` | Selected APIs | `workshop_lab.world.live197` |
| `lab197_world/load197.py` | Research workflow | `workshop_core.history` |
| `lab197_world/online197.py` | Research workflow | `workshop_core.port` |
| `lab197_world/pack197.py` | Research workflow | `workshop_core.delivery` |
| `lab197_world/plan197.py` | Selected APIs | `workshop_lab.world.plan197` |
| `lab197_world/report197.py` | Report viewer | `workshop_core.studio` |
| `lab197_world/rescue197.py` | Selected APIs | `workshop_lab.world.rescue197` |
| `lab197_world/revise197.py` | Named APIs retained | `workshop_lab.world.revise197` |
| `lab197_world/select197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/shield197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/short197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/start197.py` | Research workflow | `workshop_core.port` |
| `lab197_world/test_echo197.py` | Earlier test | `workshop_lab.world.plan197` |
| `lab197_world/test_fall197.py` | Earlier test | `workshop_lab.world.plan197` |
| `lab197_world/test_future197.py` | Earlier test | `workshop_lab.world.plan197` |
| `lab197_world/test_revision197.py` | Earlier test | `workshop_lab.world.plan197` |
| `lab197_world/test_transfer197.py` | Earlier test | `workshop_lab.world.plan197` |
| `lab197_world/tests197.py` | Earlier test | `workshop_lab.world.plan197` |
| `lab197_world/trace197.py` | Research workflow | `wsp_tools.wsp_chaintrace` |
| `lab197_world/transfer197.py` | Named APIs retained | `workshop_lab.world.transfer197` |
| `lab197_world/use197.py` | Study-specific | `workshop_lab.world.plan197` |
| `lab197_world/verify197.py` | Research workflow | `workshop_core.evaluation` |
| `lab197_world/world197.py` | Study-specific | `workshop_lab.world.plan197` |

### Recovery

| Earlier source | Status | Starting point |
|---|---|---|
| `lab187_repair/InklingClock.ps1` | Research workflow | `workshop_core.prefix` |
| `lab187_repair/test_repair.py` | Earlier test | `workshop_core.campaign` |
| `lab187_repair/wsp_bridge.py` | Study-specific | `workshop_core.campaign` |
| `lab187_repair/wsp_casebook.py` | Research workflow | `workshop_core.teacher` |
| `lab187_repair/wsp_coda.py` | Selected APIs | `workshop_lab.recovery.coda` |
| `lab187_repair/wsp_counterexample.py` | Selected APIs | `workshop_lab.recovery.counterexample` |
| `lab187_repair/wsp_deck.py` | Selected APIs | `workshop_lab.recovery.deck` |
| `lab187_repair/wsp_dose.py` | Selected APIs | `workshop_lab.recovery.dose` |
| `lab187_repair/wsp_driver.py` | Research workflow | `workshop_core.campaign` |
| `lab187_repair/wsp_equivalence.py` | Support code | `workshop_lab.recovery.equivalence` |
| `lab187_repair/wsp_eval.py` | Selected APIs | `workshop_lab.recovery.eval` |
| `lab187_repair/wsp_experiment.py` | Research workflow | `workshop_core.campaign` |
| `lab187_repair/wsp_fence.py` | Research workflow | `workshop_core.campaign` |
| `lab187_repair/wsp_frontier.py` | Selected APIs | `workshop_lab.recovery.frontier` |
| `lab187_repair/wsp_history.py` | Selected APIs | `workshop_lab.storage.history` |
| `lab187_repair/wsp_lineage.py` | Selected APIs | `workshop_lab.recovery.lineage` |
| `lab187_repair/wsp_probes.py` | Research workflow | `workshop_core.evaluation` |
| `lab187_repair/wsp_proof.py` | Research workflow | `workshop_core.evaluation` |
| `lab187_repair/wsp_recheck.py` | Research workflow | `workshop_core.evaluation` |
| `lab187_repair/wsp_report.py` | Report viewer | `workshop_core.studio` |
| `lab187_repair/wsp_rescue.py` | Selected APIs | `workshop_lab.recovery.rescue` |
| `lab187_repair/wsp_response.py` | Selected APIs | `workshop_lab.recovery.response` |
| `lab187_repair/wsp_review.py` | Support code | `workshop_lab.recovery.review` |
| `lab187_repair/wsp_scan.py` | Selected APIs | `workshop_lab.recovery.scan` |
| `lab187_repair/wsp_scout.py` | Research workflow | `workshop_core.campaign` |
| `lab187_repair/wsp_search.py` | Selected APIs | `workshop_lab.recovery.search` |
| `lab187_repair/wsp_second.py` | Research workflow | `workshop_core.campaign` |
| `lab187_repair/wsp_splice.py` | Rebuilt interface | `workshop_lab.recovery.splice` |
| `lab187_repair/wsp_switch.py` | Research workflow | `workshop_core.campaign` |
| `lab187_repair/wsp_timefix.py` | Research workflow | `workshop_core.prefix` |
| `lab187_repair/wsp_verdict.py` | Selected APIs | `workshop_lab.recovery.verdict` |
| `lab187_repair/wsp_witness.py` | Selected APIs | `workshop_lab.recovery.witness` |

### Release checks

| Earlier source | Status | Starting point |
|---|---|---|
| `lab187/test_187.py` | Earlier test | `workshop_core.delivery` |
| `lab187/test_reuse.py` | Earlier test | `workshop_core.delivery` |
| `lab187/verify_187.py` | Research workflow | `workshop_core.evaluation` |
| `lab187/wsp_attribution.py` | Named APIs retained | `workshop_lab.storage.attribution` |
| `lab187/wsp_device.py` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab187/wsp_distribution.py` | Selected APIs | `workshop_lab.storage.distribution` |
| `lab187/wsp_fingerprint.py` | Selected APIs | `workshop_lab.storage.fingerprint` |
| `lab187/wsp_gain.py` | Research workflow | `wsp_tools.tolkio_alphaedit_joiner` |
| `lab187/wsp_gate.py` | Selected APIs | `workshop_lab.storage.gate` |
| `lab187/wsp_history.py` | Selected APIs | `workshop_lab.storage.history` |
| `lab187/wsp_impact.py` | Named APIs retained | `workshop_lab.device.impact` |
| `lab187/wsp_plan.py` | Named APIs retained | `workshop_lab.storage.plan` |
| `lab187/wsp_pool.py` | Research workflow | `wsp_tools.tolkio_alphaedit_joiner` |
| `lab187/wsp_probe.py` | Research workflow | `workshop_core.evaluation` |
| `lab187/wsp_reuse.py` | Selected APIs | `workshop_lab.storage.reuse` |
| `lab187/wsp_store.py` | Named APIs retained | `workshop_lab.vision.store` |
| `lab187/wsp_wire.py` | Selected APIs | `workshop_lab.storage.wire` |

### Sensory exchange

| Earlier source | Status | Starting point |
|---|---|---|
| `lab196_sense/base196.py` | Research workflow | `workshop_core.history` |
| `lab196_sense/bench196.py` | Research workflow | `workshop_core.evaluation` |
| `lab196_sense/branch196.py` | Research workflow | `workshop_core.history` |
| `lab196_sense/capture196.py` | Research workflow | `workshop_core.signals` |
| `lab196_sense/cortex196.py` | Selected APIs | `workshop_lab.senses.cortex196` |
| `lab196_sense/ears196.py` | Selected APIs | `workshop_lab.senses.ears196` |
| `lab196_sense/fit_ears196.py` | Research workflow | `workshop_core.media` |
| `lab196_sense/fit_exchange196.py` | Selected APIs | `workshop_lab.senses.fit_exchange196` |
| `lab196_sense/fit_eye196.py` | Selected APIs | `workshop_lab.senses.fit_eye196` |
| `lab196_sense/fit_sound196.py` | Selected APIs | `workshop_lab.senses.fit_sound196` |
| `lab196_sense/fit_surface196.py` | Study-specific | `workshop_lab.senses.cortex196` |
| `lab196_sense/fit_turn196.py` | Selected APIs | `workshop_lab.senses.fit_turn196` |
| `lab196_sense/grade196.py` | Research workflow | `workshop_core.evaluation` |
| `lab196_sense/inspect196.py` | Research workflow | `workshop_core.signals` |
| `lab196_sense/intervene196.py` | Named APIs retained | `workshop_lab.senses.intervene196` |
| `lab196_sense/links196.py` | Selected APIs | `workshop_lab.senses.links196` |
| `lab196_sense/load196.py` | Research workflow | `workshop_core.history` |
| `lab196_sense/loop196.py` | Selected APIs | `workshop_lab.senses.loop196` |
| `lab196_sense/pack196.py` | Research workflow | `workshop_core.delivery` |
| `lab196_sense/prompts196.py` | Study-specific | `workshop_lab.senses.cortex196` |
| `lab196_sense/repair196.py` | Research workflow | `workshop_core.campaign` |
| `lab196_sense/stage196.py` | Study-specific | `workshop_lab.senses.cortex196` |
| `lab196_sense/surface196.py` | Named APIs retained | `workshop_lab.senses.surface196` |
| `lab196_sense/tests196.py` | Earlier test | `workshop_lab.senses.cortex196` |
| `lab196_sense/theatre196.py` | Study-specific | `workshop_lab.senses.cortex196` |
| `lab196_sense/use196.py` | Study-specific | `workshop_lab.senses.cortex196` |
| `lab196_sense/verify196.py` | Research workflow | `workshop_core.evaluation` |

### Shared circuits

| Earlier source | Status | Starting point |
|---|---|---|
| `lab192_joint/align192.py` | Research workflow | `workshop_core.weave` |
| `lab192_joint/common192.py` | Study-specific | `workshop_core.weave` |
| `lab192_joint/compare192.py` | Selected APIs | `workshop_lab.joint.compare192` |
| `lab192_joint/compile192.py` | Research workflow | `workshop_core.weave` |
| `lab192_joint/continuous192.py` | Research workflow | `workshop_core.port` |
| `lab192_joint/control192.py` | Study-specific | `workshop_core.weave` |
| `lab192_joint/fresh192.py` | Study-specific | `workshop_core.weave` |
| `lab192_joint/joint192.py` | Research workflow | `workshop_core.weave` |
| `lab192_joint/learn192.py` | Research workflow | `workshop_core.teacher` |
| `lab192_joint/listen192.py` | Selected APIs | `workshop_lab.joint.listen192` |
| `lab192_joint/machine192.py` | Study-specific | `workshop_core.weave` |
| `lab192_joint/pack192.py` | Research workflow | `workshop_core.delivery` |
| `lab192_joint/parity192.py` | Research workflow | `wsp_tools.wsp_chaintrace` |
| `lab192_joint/render192.py` | Study-specific | `workshop_core.weave` |
| `lab192_joint/repair192.py` | Selected APIs | `workshop_lab.joint.repair192` |
| `lab192_joint/report192.py` | Report viewer | `workshop_core.studio` |
| `lab192_joint/scan192.py` | Selected APIs | `workshop_lab.joint.scan192` |
| `lab192_joint/second192.py` | Study-specific | `workshop_core.weave` |
| `lab192_joint/sense192.py` | Study-specific | `workshop_core.weave` |
| `lab192_joint/states192.py` | Research workflow | `workshop_core.signals` |
| `lab192_joint/testbed192.py` | Research workflow | `workshop_core.evaluation` |
| `lab192_joint/tests192.py` | Earlier test | `workshop_core.weave` |

### Speech and deployment

| Earlier source | Status | Starting point |
|---|---|---|
| `lab_next/build_report.py` | Report viewer | `workshop_core.studio` |
| `lab_next/guards.py` | Study-specific | `workshop_lab.acoustic.consensus` |
| `lab_next/paths186.py` | Study-specific | `workshop_lab.acoustic.consensus` |
| `lab_next/prepare_probe.py` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab_next/probe.py` | Study-specific | `workshop_lab.acoustic.consensus` |
| `lab_next/run_device.py` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab_next/test_186.py` | Earlier test | `workshop_lab.acoustic.consensus` |
| `lab_next/test_next.py` | Earlier test | `workshop_lab.acoustic.consensus` |
| `lab_next/wsp_acoustic.py` | Research workflow | `workshop_core.media` |
| `lab_next/wsp_attribution.py` | Named APIs retained | `workshop_lab.storage.attribution` |
| `lab_next/wsp_cases.py` | Selected APIs | `workshop_lab.speech.cases` |
| `lab_next/wsp_confirm.py` | Research workflow | `workshop_core.evaluation` |
| `lab_next/wsp_consensus.py` | Selected APIs | `workshop_lab.acoustic.consensus` |
| `lab_next/wsp_design.py` | Selected APIs | `workshop_lab.speech.design` |
| `lab_next/wsp_device.py` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab_next/wsp_difficulty.py` | Selected APIs | `workshop_lab.speech.difficulty` |
| `lab_next/wsp_distribution.py` | Selected APIs | `workshop_lab.storage.distribution` |
| `lab_next/wsp_factorial.py` | Research workflow | `workshop_core.partition` |
| `lab_next/wsp_followup.py` | Research workflow | `workshop_core.partition` |
| `lab_next/wsp_gain.py` | Research workflow | `wsp_tools.tolkio_alphaedit_joiner` |
| `lab_next/wsp_gate.py` | Selected APIs | `workshop_lab.storage.gate` |
| `lab_next/wsp_guard.py` | Selected APIs | `workshop_lab.speech.guard` |
| `lab_next/wsp_history.py` | Selected APIs | `workshop_lab.storage.history` |
| `lab_next/wsp_impact.py` | Named APIs retained | `workshop_lab.device.impact` |
| `lab_next/wsp_noise.py` | Research workflow | `workshop_core.media` |
| `lab_next/wsp_replay.py` | Study-specific | `workshop_lab.acoustic.consensus` |
| `lab_next/wsp_rescue.py` | Study-specific | `workshop_lab.acoustic.consensus` |
| `lab_next/wsp_store.py` | Named APIs retained | `workshop_lab.vision.store` |
| `lab_next/wsp_trials.py` | Research workflow | `workshop_core.campaign` |
| `lab_next/wsp_verify186.py` | Research workflow | `workshop_core.evaluation` |
| `lab_next/wsp_verify_next.py` | Research workflow | `workshop_core.evaluation` |

### Speech heads

| Earlier source | Status | Starting point |
|---|---|---|
| `lab185/test_wsp185.py` | Earlier test | `workshop_lab.speech.tdt` |
| `lab185/wsp_branch.py` | Selected APIs | `workshop_lab.speech.branch` |
| `lab185/wsp_cases.py` | Selected APIs | `workshop_lab.speech.cases` |
| `lab185/wsp_confirm.py` | Selected APIs | `workshop_lab.speech.confirm` |
| `lab185/wsp_design.py` | Selected APIs | `workshop_lab.speech.design` |
| `lab185/wsp_diagnose.py` | Selected APIs | `workshop_lab.speech.diagnose` |
| `lab185/wsp_difficulty.py` | Selected APIs | `workshop_lab.speech.difficulty` |
| `lab185/wsp_gain.py` | Named APIs retained | `workshop_lab.speech.gain` |
| `lab185/wsp_guard.py` | Selected APIs | `workshop_lab.speech.guard` |
| `lab185/wsp_history.py` | Selected APIs | `workshop_lab.speech.history` |
| `lab185/wsp_interactions.py` | Named APIs retained | `workshop_lab.speech.interactions` |
| `lab185/wsp_protect.py` | Selected APIs | `workshop_lab.speech.protect` |
| `lab185/wsp_report185.py` | Report viewer | `workshop_core.studio` |
| `lab185/wsp_reprobe.py` | Research workflow | `workshop_core.media` |
| `lab185/wsp_reserve.py` | Selected APIs | `workshop_lab.speech.reserve` |
| `lab185/wsp_review.py` | Research workflow | `workshop_core.campaign` |
| `lab185/wsp_specialists.py` | Research workflow | `wsp_tools.tolkio_alphaedit_joiner` |
| `lab185/wsp_speechset.py` | Research workflow | `workshop_core.media` |
| `lab185/wsp_stabilize.py` | Selected APIs | `workshop_lab.speech.stabilize` |
| `lab185/wsp_tdt.py` | Selected APIs | `workshop_lab.speech.tdt` |
| `lab185/wsp_verify185.py` | Research workflow | `workshop_core.evaluation` |

### Streaming and time

| Earlier source | Status | Starting point |
|---|---|---|
| `lab198_flow/base198.py` | Research workflow | `workshop_core.history` |
| `lab198_flow/bind198.py` | Research workflow | `workshop_core.weave` |
| `lab198_flow/compile198.py` | Research workflow | `workshop_core.weave` |
| `lab198_flow/contrast198.py` | Study-specific | `workshop_lab.flow.time198` |
| `lab198_flow/cross198.py` | Study-specific | `workshop_lab.flow.time198` |
| `lab198_flow/demo198.py` | Study-specific | `workshop_lab.flow.time198` |
| `lab198_flow/desk198.py` | Report viewer | `workshop_core.studio` |
| `lab198_flow/dissect198.py` | Research workflow | `workshop_core.signals` |
| `lab198_flow/donate198.py` | Research workflow | `workshop_core.weave` |
| `lab198_flow/evaluate198.py` | Research workflow | `workshop_core.evaluation` |
| `lab198_flow/filter198.py` | Study-specific | `workshop_lab.flow.time198` |
| `lab198_flow/finalcheck198.py` | Research workflow | `workshop_core.evaluation` |
| `lab198_flow/fit_clock198.py` | Selected APIs | `workshop_lab.flow.fit_clock198` |
| `lab198_flow/gallery198.py` | Report viewer | `workshop_core.studio` |
| `lab198_flow/guard198.py` | Selected APIs | `workshop_lab.flow.guard198` |
| `lab198_flow/hear198.py` | Research workflow | `workshop_core.media` |
| `lab198_flow/judge198.py` | Study-specific | `workshop_lab.flow.time198` |
| `lab198_flow/load198.py` | Research workflow | `workshop_core.history` |
| `lab198_flow/map198.py` | Study-specific | `workshop_lab.flow.time198` |
| `lab198_flow/model198.py` | Study-specific | `workshop_lab.flow.time198` |
| `lab198_flow/noise198.py` | Research workflow | `workshop_core.media` |
| `lab198_flow/numbers198.py` | Named APIs retained | `workshop_lab.flow.numbers198` |
| `lab198_flow/pack198.py` | Research workflow | `workshop_core.delivery` |
| `lab198_flow/phrases198.py` | Study-specific | `workshop_lab.flow.time198` |
| `lab198_flow/probenoise198.py` | Research workflow | `workshop_core.media` |
| `lab198_flow/repair198.py` | Research workflow | `workshop_core.campaign` |
| `lab198_flow/resolve198.py` | Study-specific | `workshop_lab.flow.time198` |
| `lab198_flow/sensor198.py` | Study-specific | `workshop_lab.flow.time198` |
| `lab198_flow/smoke198.py` | Research workflow | `workshop_core.evaluation` |
| `lab198_flow/stream198.py` | Research workflow | `workshop_core.port` |
| `lab198_flow/stress198.py` | Research workflow | `workshop_core.evaluation` |
| `lab198_flow/sweep198.py` | Research workflow | `workshop_core.campaign` |
| `lab198_flow/test_numbers198.py` | Earlier test | `workshop_lab.flow.time198` |
| `lab198_flow/tests198.py` | Earlier test | `workshop_lab.flow.time198` |
| `lab198_flow/time198.py` | Selected APIs | `workshop_lab.flow.time198` |
| `lab198_flow/upgrade198.py` | Research workflow | `workshop_core.delivery` |
| `lab198_flow/voicegate198.py` | Named APIs retained | `workshop_lab.flow.voicegate198` |
| `lab198_flow/witness198.py` | Research workflow | `wsp_tools.wsp_chaintrace` |
| `lab198_flow/worker198.py` | Research workflow | `workshop_core.port` |

### Third-party support

| Earlier source | Status | Starting point |
|---|---|---|
| `lab188-runtime/cv2/__init__.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/config-3.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/config.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/data/__init__.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/load_config_py2.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/load_config_py3.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/mat_wrapper/__init__.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/misc/__init__.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/misc/version.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/typing/__init__.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/utils/__init__.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/cv2/version.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/__init__.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/constants.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/gguf.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/gguf_reader.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/gguf_writer.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/lazy.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/metadata.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/quants.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/scripts/gguf_convert_endian.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/scripts/gguf_dump.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/scripts/gguf_editor_gui.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/scripts/gguf_hash.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/scripts/gguf_new_metadata.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/scripts/gguf_set_metadata.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/tensor_mapping.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/utility.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/gguf/vocab.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/zstandard/__init__.py` | Third party | `workshop_core.formats` |
| `lab188-runtime/zstandard/backend_cffi.py` | Third party | `workshop_core.formats` |

### Vision diagnostics

| Earlier source | Status | Starting point |
|---|---|---|
| `lab188/PageCheck.kt` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab188/ReaderCheck.kt` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab188/handwriting_example.py` | Research workflow | `workshop_core.media` |
| `lab188/review_188.py` | Research workflow | `workshop_core.evaluation` |
| `lab188/test_binary.py` | Earlier test | `workshop_core.media` |
| `lab188/test_changeatlas.py` | Earlier test | `workshop_core.media` |
| `lab188/test_channelpath.py` | Earlier test | `workshop_core.media` |
| `lab188/test_counteraudit.py` | Earlier test | `workshop_core.media` |
| `lab188/test_evidence.py` | Earlier test | `workshop_core.media` |
| `lab188/test_fieldmap.py` | Earlier test | `workshop_core.media` |
| `lab188/test_guardedit.py` | Earlier test | `workshop_core.media` |
| `lab188/test_impact.py` | Earlier test | `workshop_core.media` |
| `lab188/test_interactions.py` | Earlier test | `workshop_core.media` |
| `lab188/verify_188.py` | Research workflow | `workshop_core.evaluation` |
| `lab188/vision_inputs.py` | Selected APIs | `workshop_lab.vision.vision_inputs` |
| `lab188/vision_jvm.py` | Device harness | `wsp_tools.wsp_native_ab` |
| `lab188/wsp_binary.py` | Selected APIs | `workshop_lab.vision.binary` |
| `lab188/wsp_blanktwins.py` | Research workflow | `workshop_core.media` |
| `lab188/wsp_captioncheck.py` | Research workflow | `workshop_core.media` |
| `lab188/wsp_changeatlas.py` | Selected APIs | `workshop_lab.vision.changeatlas` |
| `lab188/wsp_channel.py` | Selected APIs | `workshop_lab.vision.channel` |
| `lab188/wsp_channelpath.py` | Selected APIs | `workshop_lab.vision.channelpath` |
| `lab188/wsp_counteraudit.py` | Named APIs retained | `workshop_lab.vision.counteraudit` |
| `lab188/wsp_density.py` | Selected APIs | `workshop_lab.vision.density` |
| `lab188/wsp_edittrace.py` | Selected APIs | `workshop_lab.vision.edittrace` |
| `lab188/wsp_evidence.py` | Selected APIs | `workshop_lab.vision.evidence` |
| `lab188/wsp_fieldmap.py` | Named APIs retained | `workshop_lab.vision.fieldmap` |
| `lab188/wsp_gapcodec.py` | Selected APIs | `workshop_lab.vision.gapcodec` |
| `lab188/wsp_gapfit.py` | Selected APIs | `workshop_lab.vision.gapfit` |
| `lab188/wsp_gapfront.py` | Selected APIs | `workshop_lab.vision.gapfront` |
| `lab188/wsp_gaptest.py` | Research workflow | `workshop_core.media` |
| `lab188/wsp_guardedit.py` | Selected APIs | `workshop_lab.vision.guardedit` |
| `lab188/wsp_history.py` | Named APIs retained | `workshop_lab.vision.history` |
| `lab188/wsp_inferenceguard.py` | Named APIs retained | `workshop_lab.vision.inferenceguard` |
| `lab188/wsp_interactions.py` | Selected APIs | `workshop_lab.vision.interactions` |
| `lab188/wsp_ledger.py` | Research workflow | `workshop_core.history` |
| `lab188/wsp_marginmap.py` | Selected APIs | `workshop_lab.vision.marginmap` |
| `lab188/wsp_margintrail.py` | Named APIs retained | `workshop_lab.vision.margintrail` |
| `lab188/wsp_moments.cpp` | Research workflow | `workshop_core.media` |
| `lab188/wsp_paperfit.py` | Selected APIs | `workshop_lab.vision.paperfit` |
| `lab188/wsp_readercheck.py` | Selected APIs | `workshop_lab.vision.readercheck` |
| `lab188/wsp_readout.py` | Selected APIs | `workshop_lab.vision.readout` |
| `lab188/wsp_recompose.py` | Selected APIs | `workshop_lab.vision.recompose` |
| `lab188/wsp_reconcile.py` | Selected APIs | `workshop_lab.vision.reconcile` |
| `lab188/wsp_scorefold.py` | Selected APIs | `workshop_lab.vision.scorefold` |
| `lab188/wsp_store.py` | Named APIs retained | `workshop_lab.vision.store` |
| `lab188/wsp_text.py` | Selected APIs | `workshop_lab.vision.text` |
| `lab188/wsp_tillgrade.py` | Named APIs retained | `workshop_lab.vision.tillgrade` |

### Weight directions

| Earlier source | Status | Starting point |
|---|---|---|
| `lab193_paths/base193.py` | Research workflow | `workshop_core.history` |
| `lab193_paths/capture193.py` | Research workflow | `workshop_core.signals` |
| `lab193_paths/confirm193.py` | Research workflow | `workshop_core.evaluation` |
| `lab193_paths/data193.py` | Study-specific | `workshop_core.paths` |
| `lab193_paths/experiment193.py` | Study-specific | `workshop_core.paths` |
| `lab193_paths/explore193.py` | Research workflow | `workshop_core.campaign` |
| `lab193_paths/fresh193.py` | Study-specific | `workshop_core.paths` |
| `lab193_paths/impact193.py` | Selected APIs | `workshop_lab.paths.impact193` |
| `lab193_paths/model193.py` | Study-specific | `workshop_core.paths` |
| `lab193_paths/pack193.py` | Research workflow | `workshop_core.delivery` |
| `lab193_paths/paint193.py` | Selected APIs | `workshop_lab.paths.paint193` |
| `lab193_paths/paths193.py` | Selected APIs | `workshop_lab.paths.paths193` |
| `lab193_paths/prospective193.py` | Study-specific | `workshop_core.paths` |
| `lab193_paths/report193.py` | Report viewer | `workshop_core.studio` |
| `lab193_paths/search193.py` | Research workflow | `workshop_core.campaign` |
| `lab193_paths/teach193.py` | Research workflow | `workshop_core.teacher` |
| `lab193_paths/tests193.py` | Earlier test | `workshop_core.paths` |
| `lab193_paths/verify193.py` | Research workflow | `workshop_core.evaluation` |
| `lab193_paths/vision193.py` | Research workflow | `workshop_core.media` |
