"""Open models, preview weight edits, compare graded answers and finalize checkpoints through LiveChain. Connect a built-in runner or your own runtime. Some tensor routines require PyTorch."""

import copy, hashlib, json, os, tempfile
from pathlib import Path

from .wsp_chaintrace import compare, trace as _trace, digest, validate, need
from .wsp_schedules import ScheduleChain, compare_schedules as compare_schedules, survival as survival


def immutable(path, data):
    path = Path(path)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=1).encode()
    path.parent.mkdir(exist_ok=True, parents=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        from workshop_core.common import publish_file
        publish_file(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return hashlib.sha256(raw).hexdigest()


def checked(rows):
    rows = copy.deepcopy(list(rows))
    need(len(rows) > 0, "no graded rows")
    for r in rows:
        validate(r)
        force = r.get("force", [-1])
        need(
            bool(r.get("ids"))
            and r.get("layer") is None
            and (r.get("forced") is None or r.get("forced") is False)
            and isinstance(force, (tuple, list))
            and force
            and type(force[0]) is int
            and force[0] == -1
            and r.get("requested", r.get("limit")) == r.get("limit")
            and not r.get("diagnostic", False),
            "non-free evaluation",
        )
        if "pieces" in r:
            need(isinstance(r["pieces"], list), "invalid pieces")
        if "checks" in r:
            bits = r["checks"]
            need(
                isinstance(bits, list) and bits and all(v is None or type(v) is bool for v in bits),
                "invalid input outcomes",
            )
            need(
                (r["ok"] is None and all(v is None for v in bits))
                or (all(v is not None for v in bits) and r["ok"] is all(bits)),
                "inconsistent input outcomes",
            )
    need(len({r["id"] for r in rows}) == len(rows), "duplicate case ID")
    return {r["id"]: r for r in rows}


def _check_shape(a, b):
    need(len(a.get("checks", [])) == len(b.get("checks", [])), "input panel drift")
    if a["ids"] == b["ids"] and a["stop"] == b["stop"]:
        need(a.get("checks") == b.get("checks"), "input grader drift")


def _input_moves(refs, after):
    lost, won = {}, {}
    for k, r in after.items():
        for source in refs:
            _check_shape(source[k], r)
        if r["stop"] != "stop":
            continue
        for i, bit in enumerate(r.get("checks", [])):
            before = [ref[k]["checks"][i] if ref[k]["stop"] == "stop" else None for ref in refs]
            if True in before and bit is False:
                lost.setdefault(k, []).append(i)
            if all(y is False for y in before) and bit is True:
                won.setdefault(k, []).append(i)
    return lost, won


def trace(nodes):
    """Follow individual input outcomes along each branch, including within partially correct functions."""
    nodes = list(nodes)
    result = _trace(nodes)
    history = {}
    for node, record in zip(nodes, result):
        current = checked(node["rows"])
        parent = node["parent"]
        if parent is None:
            known, active, first = {}, {}, {}
        else:
            last, origin, ongoing, initial = history[parent]
            known, active, first = origin.copy(), ongoing.copy(), initial.copy()
            for k, r in current.items():
                _check_shape(last[k], r)
        restored = []
        for k, r in current.items():
            if r["stop"] != "stop":
                continue
            for pos, bit in enumerate(r.get("checks", [])):
                idx = k, pos
                if bit is True:
                    if idx in active:
                        restored.append(active.pop(idx))
                    known[idx] = node["name"]
                elif r["stop"] == "stop" and bit is False and idx in known and idx not in active:
                    row = dict(
                        id=k,
                        index=pos,
                        last_good=known[idx],
                        first_observed_bad=node["name"],
                        adjacent=known[idx] == parent,
                    )
                    active[idx] = row
                    first.setdefault(idx, row)
        history[node["name"]] = (current, known, active, first)
        if any("checks" in r for r in current.values()):
            record.update(
                input_first_losses=list(first.values()),
                input_open_losses=list(active.values()),
                input_restored=restored,
            )
    return result


def prefix_leads(a, b):
    """Track only decisions reached under the same input. Later margins are not comparable."""
    first = compare(a, b, details=False)["first"]
    if not ("scores" in a and "scores" in b):
        return None
    n = min(len(a["ids"]), len(b["ids"]))
    end = n if first is None else min(n, first)
    points = []
    for i in range(end):
        l, r = [x["scores"][i]["logits"] for x in (a, b)]
        left, right = l[0] - l[1], r[0] - r[1]
        points.append(
            dict(
                position=i,
                token=a["ids"][i],
                before=left,
                after=right,
                drop=left - right,
            )
        )
    if not points:
        return None
    hardest = min(points, key=lambda r: r["after"])
    worst = max(points, key=lambda r: r["drop"])
    return dict(
        count=end,
        weakest=hardest,
        largest_drop=worst,
        watch=bool(a["ok"] and b["ok"] and hardest["after"] <= 0.10 and hardest["drop"] >= 0.05),
    )


def decision(parent, proposal, protected=(), require_gain=True):
    """Every earlier success must survive. Unknown, incomplete, or incomparable evidence blocks promotion."""
    need(type(require_gain) is bool, "invalid gain setting")
    a, b = checked(parent), checked(proposal)
    refs = [a] + [checked(x) for x in protected]
    need(all(r.keys() == b.keys() for r in refs), "different case panels")
    changes = [compare(a[k], b[k]) for k in sorted(a)]
    for ref in refs[1:]:
        for k, v in b.items():
            compare(ref[k], v, details=False)
    wanted = {k for k in b if any(r[k]["ok"] is True for r in refs)}
    gains = sorted(
        k for k in b if a[k]["ok"] is False and a[k]["stop"] == "stop" and b[k]["ok"] is True
    )
    input_losses, input_gains = _input_moves(refs, b)
    dropped = sorted(k for k in wanted if b[k]["ok"] is not True)
    pending = sorted(
        k for k in b if any(r[k]["ok"] is None or r[k]["stop"] != "stop" for r in refs + [b])
    )
    near = {
        k: z
        for k in a
        if "scores" in a[k] and "scores" in b[k] and (z := prefix_leads(a[k], b[k])) and z["watch"]
    }
    return dict(
        near_ties=near,
        n=len(a),
        baseline=sum(v["ok"] is True for v in a.values()),
        candidate=sum(v["ok"] is True for v in b.values()),
        gains=gains,
        required=len(wanted),
        missing=dropped,
        pending=pending,
        rewritten=sorted(x["id"] for x in changes if x["rewritten"]),
        forks=[x for x in changes if x["state"] != "equal"],
        input_losses=input_losses,
        input_gains=input_gains,
        eligible=not dropped
        and not input_losses
        and not pending
        and (bool(gains) or not require_gain),
        previous=digest(a),
        proposed=digest(b),
        references=[digest(r) for r in refs],
    )


def repeat(left, right, *, allow_equivalent=True):
    a, b = checked(left), checked(right)
    need(a.keys() == b.keys(), "repeat coverage")
    alternate = []
    for k in a:
        z = compare(a[k], b[k], details=False)
        _check_shape(a[k], b[k])
        if z["state"] == "equal":
            continue
        need(
            allow_equivalent and z["rewritten"] and a[k]["stop"] == b[k]["stop"] == "stop",
            "unstable repetition " + k,
        )
        alternate.append(k)
    return sorted(alternate)


def paired(parent, proposal, protected=(), *, require_gain=True):
    protected = list(protected)
    panels = [parent, proposal, *protected]
    n = len(parent)
    need(
        n >= 2 and all(len(g) == n for g in panels),
        "require two or more matched passes per checkpoint",
    )
    audits = []
    for g in panels:
        audits.append([repeat(g[0], g[i]) for i in range(1, n)])
    result = decision(parent[0], proposal[0], [g[0] for g in protected], require_gain)
    result.update(passes=n, repeat_rewrites=audits, evidence=digest(panels))
    return result


def compatible_rows(ref, trial):
    """Explicitly audit a changed case panel without treating mismatches as regressions."""
    a, b = checked(ref), checked(trial)
    need(a.keys() == b.keys(), "panel drift")
    for key in a:
        compare(a[key], b[key], details=False)
        _check_shape(a[key], b[key])


class LiveChain:
    """Bind an isolated deterministic evaluation to a live edit. The caller owns the model exclusively."""

    @staticmethod
    def project(base,folder,**settings):
        """Open a project using any supported weight storage."""
        from workshop_core.history import Project
        return Project(base,folder,**settings)

    @staticmethod
    def replay_branch(evidence, *, history=None, case=None, include_answers=False):
        """Verify saved grades and inspect each checkpoint, batch and repeat."""
        from workshop_core.chain import trace_report
        return trace_report(evidence, history=history, case=case, include_answers=include_answers)

    @staticmethod
    def runtime_parity(reference, trial, *, detail=24):
        """Compare grades, answers and observed signals under the same checkpoint and test."""
        from workshop_core.parity import compare_reports
        return compare_reports(reference,trial,detail=detail)

    @staticmethod
    def audit_grades(evidence, policy=None, **options):
        """Inspect hidden losses and shared sources without granting approval."""
        from workshop_core.rubric import audit_grades
        return audit_grades(evidence, policy, **options)

    @staticmethod
    def pack_workspace(project, revision, archive, **settings):
        """Make a private Studio workspace with one selected CLI branch and optional reports."""
        from workshop_core.workspace import pack
        return pack(project,revision,archive,**settings)

    @staticmethod
    def workbench(project,revision="base"):
        """Connect library APIs to stored weights, native objects and trusted plans."""
        from workshop_core.workbench import Workbench
        return Workbench(project,revision)

    @staticmethod
    def stage_many(project,recipes,**options):
        """Store independent reversible weight edits from the same parent with a shared input pass."""
        return project.stage_many(recipes,**options)

    @staticmethod
    def layer_map(project,revision="base",*,atlas=None,**options):
        """Compare stored density and row transitions. Reuse a LayerAtlas for repeated scans."""
        from workshop_core.density import LayerAtlas
        return (LayerAtlas(0) if atlas is None else atlas).scan(project,revision,**options)

    @staticmethod
    def forecast(source,plan,**options):
        """Preview joint rounding and collapsed edits before paying for a model forward."""
        from workshop_core.projection import forecast
        return forecast(source,plan,**options)

    @staticmethod
    def stage_forecast(project,plan,index,**options):
        """Stage the selected strength after verifying exactly which stored values change."""
        from workshop_core.projection import stage
        return stage(project,plan,index,**options)

    @staticmethod
    def screen_path(project,plan,panel,**options):
        """Estimate direction strengths, then replay the proposed leader and its stored values."""
        from workshop_core.path_sweep import screen
        return screen(project,plan,panel,**options)

    @staticmethod
    def trace_transmission(project,revision,plan,**options):
        """Inspect the whole declared linear path through stored weights or factor pairs."""
        from workshop_core.transmission import analyze
        return analyze(project,revision,plan,**options)

    @staticmethod
    def to_pocket(project,revision,output=None,**options):
        """Write a sparse branch notebook for the offline single-file editor."""
        from workshop_core.pocket import export_book
        return export_book(project,revision,output,**options)

    @staticmethod
    def from_pocket(model,notebook,history):
        """Reconstruct all verified Pocket checkpoints in a new local history."""
        from workshop_core.pocket import import_book
        return import_book(model,notebook,history)

    @staticmethod
    def open_runtime(project,**options):
        """Run on-demand checkpoint selections across architectures without installing patches in the host."""
        from .wsp_inkling2_runtime import PortableRuntime
        return PortableRuntime(project,**options)

    @staticmethod
    def custom_format(source,folder,codec,**options):
        """Keep native and numerical histories linked through explicit local read and write callbacks."""
        from workshop_core.native import NativeFlow
        return NativeFlow(source,folder,codec,**options)

    @staticmethod
    def wiring(project,donor,**options):
        """Propose connections on paired activations or directly implant specified channels."""
        from .wsp_frankenstining import Frankenstein
        return Frankenstein(project,donor,**options)

    @staticmethod
    def signals(project,revision,plan,runner,output,**options):
        """Record stable layer observations, keeping fit and check sources separate."""
        from workshop_core.signals import capture
        return capture(project,revision,plan,runner,output,**options)

    @staticmethod
    def pair_signals(host,donor,plan,output,**options):
        """Pair observations by event ID and prepare a wiring proposal."""
        from workshop_core.signals import pair
        return pair(host,donor,plan,output,**options)

    @staticmethod
    def native_model(model,folder,name,argv,**options):
        """Open an explicitly trusted external read/write program and two linked histories."""
        from workshop_core.exchange import mirror
        return mirror(model,folder,name,argv,**options)

    @staticmethod
    def graph():
        """Create an independent branch-aware computation graph for replay and sensitivity checks."""
        from workshop_core.paths import SignalGraph
        return SignalGraph()

    @staticmethod
    def causal(reference,trial,**options):
        """Replay both directions at each activation and test clean self-copies."""
        from workshop_core.causal import scan
        return scan(reference,trial,**options)

    @staticmethod
    def trace_circuit(model,tokenizer,clean_prompt,corrupt_prompt,good_str,bad_str,**options):
        """Locate a divergent token and intervene inside a PyTorch language model."""
        from .wsp_circuit_tracer import causal_patch_scan
        return causal_patch_scan(model,tokenizer,clean_prompt,corrupt_prompt,good_str,bad_str,**options)

    @staticmethod
    def compact_graph(project,plan,**options):
        """Search for a smaller standalone ONNX representation with verified constant readback."""
        from workshop_lab.device.lossless import stage_compact
        return stage_compact(project,plan,**options)

    @staticmethod
    def repair_votes(project,plan,**options):
        """Check a shared matrix across page, segment and batch voting layouts."""
        from workshop_lab.chain.vote_guard import from_plan
        return from_plan(project,plan,**options)

    @staticmethod
    def repair_head(project,recording,labels,target,layer,**options):
        """Fit on one split, protect named responses and require gains on separate check events."""
        from .tolkio_alphaedit_joiner import patch_joiner_onnx_weight
        return patch_joiner_onnx_weight(project,recording,labels,target,layer,**options)

    @staticmethod
    def prefix_probe(project,revision,cases,**options):
        """Benchmark single-use prefix caches at one checkpoint with cold controls."""
        from workshop_core.prefix import probe
        return probe(project,revision,cases,**options)

    @staticmethod
    def teach(project,revision,panel,runner,folder,**options):
        """Resume restarted answer revisions with input-only requests and training feedback."""
        from .wsp_thinking_lessons import teach
        return teach(project,revision,panel,runner,folder,**options)

    @staticmethod
    def spectrum(project,settings,**options):
        """Scale selected singular directions of any dense matrix or LoRA product."""
        from workshop_core.spectrum import stage
        return stage(project,settings,**options)

    @staticmethod
    def rollout(block,**options):
        """Build an untrained audiovisual network sharing a supplied dense block across recurrent passes."""
        from workshop_lab.world.recurrent import SharedRollout
        return SharedRollout(block,**options)

    @staticmethod
    def capture_edit(project,before,after,**options):
        """Preserve all changes between two live states as an exact checked revision."""
        from workshop_core.adapters import capture_edit
        return capture_edit(project,before,after,**options)

    @staticmethod
    def mix_channels(project,left,right,fractions,**options):
        """Fuse compatible Conv2d channels and stage the reconstructed native weights."""
        from workshop_lab.vision.channelpath import reconstruct
        return LiveChain.capture_edit(project,left,reconstruct(left,right,fractions),**options)

    @staticmethod
    def evidence_table(project,reports,**options):
        """Run multi-parent comparisons and rescue analysis on stable graded evidence."""
        from workshop_lab.storage.replay import EvidenceTable
        return EvidenceTable(project,reports,**options)

    @staticmethod
    def signature(project,reports,**options):
        """Choose a short validation panel separating the listed checkpoints. Pass runner to verify it."""
        return LiveChain.evidence_table(project,reports).signature(**options)

    @staticmethod
    def identify(project,signature,runner,**options):
        """Check an unknown model against known answer patterns. This is a behavioral comparison."""
        from workshop_lab.storage.fingerprint import identify
        return identify(project,signature,runner,**options)

    @staticmethod
    def credit_bounds(labels,levels,**options):
        """Bound each switch's contribution using only measured outcomes and the binary outcome range."""
        from workshop_core.credit import binary_bounds
        return binary_bounds(labels,levels,**options)

    @staticmethod
    def diagnose(study,case,**options):
        """Compare measured switches for a validation case and trace the first divergence."""
        from workshop_core.interventions import diagnose
        return diagnose(study,case,**options)

    @staticmethod
    def campaign(project,folder,plan,validation,runner,**options):
        """Open a resumable stateful search. Validation cases must stay separate from test cases."""
        from workshop_core.campaign import Campaign
        return Campaign(project,folder,plan,validation,runner,**options)

    @staticmethod
    def density(project,revision="base",**settings):
        """Count stored zeros, inactive axes and changed values at a project checkpoint."""
        from workshop_core.diagnostics import survey
        return survey(project,revision,**settings)

    @staticmethod
    def adapter(project,source,**settings):
        """Stage a low-rank adapter as an independent checkpoint."""
        from workshop_core.adapters import stage_lora
        return stage_lora(project,source,**settings)

    @staticmethod
    def train_head(project,target,features,classes,**settings):
        """Train a guarded output correction on labelled training features."""
        from workshop_core.teacher import stage_readout
        return stage_readout(project,target,features,classes,**settings)

    @staticmethod
    def save_branch(project,revision,output):
        """Export a minimal transferable branch, excluding sibling experiments."""
        from workshop_core.branch import export_branch
        return export_branch(project.ledger,revision,output)

    @staticmethod
    def judge_revision(project,revision,panel,runner,**settings):
        """Replay parent and child cases and report stable gains and losses."""
        from workshop_core.evaluation import evaluate
        return evaluate(project,revision,panel,runner,**settings)

    @staticmethod
    def finalize(project,revision,output,**settings):
        """Write an independent checkpoint with a verified undo receipt."""
        return project.bake(revision,output,**settings)

    @staticmethod
    def check_model(source,*,execute=False,**options):
        """Plan or run isolated compatibility checks on a file or model directory."""
        from workshop_core import trial
        if type(execute)is not bool:raise ValueError("Choose a boolean execution setting")
        return (trial.run if execute else trial.plan)(source,**options)

    @staticmethod
    def restore_original(folder,output,*,sha256):
        """Restore every original byte using only an export with private recovery and its saved pin."""
        from workshop_core.rescue import restore
        return restore(folder,output,sha256=sha256)

    @staticmethod
    def trace_conditions(previous, proposed, target, **settings):
        """Match consistent gains and losses across conditions and batch shapes."""
        if "." in (__package__ or ""):
            from ..neuronkit.signal_errors import compare
        else:
            from neuronkit.signal_errors import compare
        return compare(previous, proposed, target, **settings)

    @staticmethod
    def repair_clock(weight, bias, states, labels, **settings):
        """Adjust the original phase and time projection against recorded events."""
        if "." in (__package__ or ""):
            from ..neuronkit.event_repair import fit
        else:
            from neuronkit.event_repair import fit
        return fit(weight, bias, states, labels, **settings)

    @staticmethod
    def choose_columns(case, **settings):
        """Try interacting readout columns and verify independent mixed assignments."""
        if "." in (__package__ or ""):
            from ..neuronkit.weave import choose
        else:
            from neuronkit.weave import choose
        return choose(case, **settings)

    @staticmethod
    def compare_strength(earlier, later, last, **settings):
        """Separate amplitude changes from channel switches and downstream state changes."""
        if "." in (__package__ or ""):
            from ..neuronkit.amplitude import trace
        else:
            from neuronkit.amplitude import trace
        return trace(earlier, later, last, **settings)

    @staticmethod
    def swap_strength(probe, reference, donor, mask, **settings):
        """Run a matched continuous strength intervention across full or chunked input."""
        if "." in (__package__ or ""):
            from ..neuronkit.amplitude import exchange
        else:
            from neuronkit.amplitude import exchange
        return exchange(probe, reference, donor, mask, **settings)

    @staticmethod
    def check_levels(bank, **settings):
        """Track latent activity that wakes after stored scaling and rounding."""
        if "." in (__package__ or ""):
            from ..neuronkit.option_scope import scan
        else:
            from neuronkit.option_scope import scan
        return scan(bank, **settings)

    @staticmethod
    def static_gain(coefficients, **settings):
        """Build a fixed, positive per-unit gain after each stored activation."""
        if "." in (__package__ or ""):
            from ..neuronkit.option_scope import Scale
        else:
            from neuronkit.option_scope import Scale
        return Scale(coefficients, **settings)

    @staticmethod
    def maximize_floor(schedule, scores, eligible, **settings):
        """Protect hard requirements and lift the weakest measured score."""
        if "." in (__package__ or ""):
            from ..neuronkit.floor_search import maximize
        else:
            from neuronkit.floor_search import maximize
        return maximize(schedule, scores, eligible, **settings)

    @staticmethod
    def active_scope(*signals, **settings):
        """Find possible dependencies across all supplied activation levels."""
        if "." in (__package__ or ""):
            from ..neuronkit.scope_grid import support
        else:
            from neuronkit.scope_grid import support
        return support(*signals, **settings)

    @staticmethod
    def plan_scopes(dependencies, levels, **settings):
        """Compile shared trials under explicit dependency assumptions."""
        if "." in (__package__ or ""):
            from ..neuronkit.scope_grid import plan
        else:
            from neuronkit.scope_grid import plan
        return plan(dependencies, levels, **settings)

    @staticmethod
    def solve_scopes(schedule, reward, **settings):
        """Optimize joint discrete edits after checking the response table."""
        if "." in (__package__ or ""):
            from ..neuronkit.choice_graph import solve
        else:
            from neuronkit.choice_graph import solve
        return solve(schedule, reward, **settings)

    @staticmethod
    def label_families(targets, surfaces, **settings):
        """Distinguish verified spellings from different category names."""
        if "." in (__package__ or ""):
            from ..neuronkit.token_family import Family
        else:
            from neuronkit.token_family import Family
        return Family.words(targets, surfaces, **settings)

    @staticmethod
    def joint_gradients(projection, execute, score, **settings):
        """Check the partial derivatives of appended readout weights."""
        if "." in (__package__ or ""):
            from ..neuronkit.joint_factors import measure
        else:
            from neuronkit.joint_factors import measure
        return measure(projection, execute, score, **settings)

    @staticmethod
    def anchored_frame(matrix, index, **settings):
        """Allow selected columns to move while holding the rest fixed."""
        if "." in (__package__ or ""):
            from ..neuronkit.fixed_arc import frame
        else:
            from neuronkit.fixed_arc import frame
        return frame(matrix, index, **settings)

    @staticmethod
    def repair_rotation(matrix, index, output, source, lower, **settings):
        """Solve margin constraints in the tangent plane and check stored rotations."""
        if "." in (__package__ or ""):
            from ..neuronkit.turn_repair import fit
        else:
            from neuronkit.turn_repair import fit
        return fit(matrix, index, output, source, lower, **settings)

    @staticmethod
    def event_surface(clock, phase, labels, group, clocks, leads, **settings):
        """Choose clock and phase thresholds for complete trials."""
        if "." in (__package__ or ""):
            from ..neuronkit.phase_surface import select
        else:
            from neuronkit.phase_surface import select
        return select(clock, phase, labels, group, clocks, leads, **settings)

    @staticmethod
    def event_index(clock, phase, labels, group, clocks, leads, **settings):
        """Compile trial boundaries and change protection priorities."""
        if "." in (__package__ or ""):
            from ..neuronkit.event_index import Index
        else:
            from neuronkit.event_index import Index
        return Index(clock, phase, labels, group, clocks, leads, **settings)

    @staticmethod
    def confirm_event(weight, bias, bands, agreement, **settings):
        """Let phase confidence supplement timing within a cap."""
        if "." in (__package__ or ""):
            from ..neuronkit.cue_confidence import Agreement
        else:
            from neuronkit.cue_confidence import Agreement
        return Agreement(weight, bias, bands, agreement, **settings)

    @staticmethod
    def shape_clock(clock, phase, parameters, **settings):
        """Build confidence-adjusted event scores."""
        if "." in (__package__ or ""):
            from ..neuronkit.cue_confidence import shift
        else:
            from neuronkit.cue_confidence import shift
        return shift(clock, phase, parameters, **settings)

    @staticmethod
    def bind_contacts(weight, bias, bands, agreement, **settings):
        """Share one projection across multiple firing regions."""
        if "." in (__package__ or ""):
            from ..neuronkit.contact_union import Union
        else:
            from neuronkit.contact_union import Union
        return Union(weight, bias, bands, agreement, **settings)

    @staticmethod
    def recover_events(clock, phase, labels, group, prior, agreement, clocks, leads, **settings):
        """Restore missed temporal events under prior successes."""
        if "." in (__package__ or ""):
            from ..neuronkit.contact_union import supplement
        else:
            from neuronkit.contact_union import supplement
        return supplement(clock, phase, labels, group, prior, agreement, clocks, leads, **settings)

    @staticmethod
    def align_visits(order, visits, **settings):
        """Match saved batches to original example indices."""
        if "." in (__package__ or ""):
            from ..neuronkit.example_order import align
        else:
            from neuronkit.example_order import align
        return align(order, visits, **settings)

    @staticmethod
    def timed_read(weight, bias, bands, **settings):
        """Run a learned phase reader on decoder activations."""
        if "." in (__package__ or ""):
            from ..neuronkit.phase_fit import Timed
        else:
            from neuronkit.phase_fit import Timed
        return Timed(weight, bias, bands, **settings)

    @staticmethod
    def learn_timing(x, labels, **settings):
        """Fit event and phase projections without location labels."""
        if "." in (__package__ or ""):
            from ..neuronkit.phase_fit import learn
        else:
            from neuronkit.phase_fit import learn
        return learn(x, labels, **settings)

    @staticmethod
    def phase_content(x, phase, **settings):
        """Learn a categorical projection on active events."""
        if "." in (__package__ or ""):
            from ..neuronkit.phase_fit import content
        else:
            from neuronkit.phase_fit import content
        return content(x, phase, **settings)

    @staticmethod
    def phase_intervals(signal, phase, labels, group, **settings):
        """Compile exact trial thresholds with phase and timing constraints."""
        if "." in (__package__ or ""):
            from ..neuronkit.phase_intervals import collect
        else:
            from neuronkit.phase_intervals import collect
        return collect(signal, phase, labels, group, **settings)

    @staticmethod
    def inspect_channels(layer, **settings):
        """Check stored edges and compare a previous neuron bank."""
        if "." in (__package__ or ""):
            from ..neuronkit.channel_report import audit
        else:
            from neuronkit.channel_report import audit
        return audit(layer, **settings)

    @staticmethod
    def channel_activity(**settings):
        """Observe per-channel signs, silence and nonfinite values."""
        if "." in (__package__ or ""):
            from ..neuronkit.channel_report import Activity
        else:
            from neuronkit.channel_report import Activity
        return Activity(**settings)

    @staticmethod
    def channel_merge(old, **settings):
        """Monitor both branches during physical extension."""
        if "." in (__package__ or ""):
            from ..neuronkit.coexist import Merge
        else:
            from neuronkit.coexist import Merge
        return Merge(old, **settings)

    @staticmethod
    def concordance(**settings):
        """Limit angular deflection from an added write."""
        if "." in (__package__ or ""):
            from ..neuronkit.coexist import Concordance
        else:
            from neuronkit.coexist import Concordance
        return Concordance(**settings)

    @staticmethod
    def append_channels(block, parts, merge, **settings):
        """Temporarily extend an MLP, verifying retained neurons."""
        if "." in (__package__ or ""):
            from ..neuronkit.coexist import append
        else:
            from neuronkit.coexist import append
        return append(block, parts, merge, **settings)

    @staticmethod
    def shared_gain(old, **settings):
        """Balance angular gain and old activity with an explicit retention floor."""
        if "." in (__package__ or ""):
            from ..neuronkit.paired_gain import Shared
        else:
            from neuronkit.paired_gain import Shared
        return Shared(old, **settings)

    @staticmethod
    def measure_writes(earlier, incoming, **settings):
        """Measure alignment and constraints for two simultaneous writes."""
        if "." in (__package__ or ""):
            from ..neuronkit.angular_mix import measure
        else:
            from neuronkit.angular_mix import measure
        return measure(earlier, incoming, **settings)

    @staticmethod
    def search_gain(pair, band, tangent, support, **settings):
        """Find feasible strengths for opposing writes across a grid."""
        if "." in (__package__ or ""):
            from ..neuronkit.gain_surface import solve
        else:
            from neuronkit.gain_surface import solve
        return solve(pair, band, tangent, support, **settings)

    @staticmethod
    def separate_banks(earlier, incoming, minimum, **settings):
        """Separate overlapping readouts while bounding within-bank distortion."""
        if "." in (__package__ or ""):
            from ..neuronkit.principal_frame import separate
        else:
            from neuronkit.principal_frame import separate
        return separate(earlier, incoming, minimum, **settings)

    @staticmethod
    def cross_gram(earlier, incoming, **settings):
        """Control overlap between two matrix subspaces."""
        if "." in (__package__ or ""):
            from ..neuronkit.cross_gram import CrossGram
        else:
            from neuronkit.cross_gram import CrossGram
        return CrossGram(earlier, incoming, **settings)

    @staticmethod
    def required_alignment(ratio, earlier_tangent, incoming_tangent, **settings):
        """Derive the lowest alignment for an allowed gain interval."""
        if "." in (__package__ or ""):
            from ..neuronkit.angular_guard import required
        else:
            from neuronkit.angular_guard import required
        return required(ratio, earlier_tangent, incoming_tangent, **settings)

    @staticmethod
    def angular_conditions(design, old, new, earlier_tangent, incoming_tangent, **settings):
        """Inspect which signals can satisfy both angle bounds."""
        if "." in (__package__ or ""):
            from ..neuronkit.angular_guard import conditions
        else:
            from neuronkit.angular_guard import conditions
        return conditions(design, old, new, earlier_tangent, incoming_tangent, **settings)

    @staticmethod
    def angular_guard(design, old, new, targets, **settings):
        """Try changing subspace overlap under measured constraints."""
        if "." in (__package__ or ""):
            from ..neuronkit.angular_guard import solve
        else:
            from neuronkit.angular_guard import solve
        return solve(design, old, new, targets, **settings)

    @staticmethod
    def capture_merge(block, context, **settings):
        """Record the MLP cut for a bounded suffix replay."""
        if "." in (__package__ or ""):
            from ..neuronkit.merged_cut import capture
        else:
            from neuronkit.merged_cut import capture
        return capture(block, context, **settings)

    @staticmethod
    def explain_conflict(schedule, passed, **settings):
        """Find a minimal conflict and replay every one-case omission."""
        if "." in (__package__ or ""):
            from ..neuronkit.conflicts import explain
        else:
            from neuronkit.conflicts import explain
        return explain(schedule, passed, **settings)

    @staticmethod
    def inspect_checkpoint(source, **settings):
        """Compare stored gated rows and their incoming and outgoing connections on CPU."""
        if "." in (__package__ or ""):
            from ..neuronkit.checkpoint_density import inspect_files
        else:
            from neuronkit.checkpoint_density import inspect_files
        return inspect_files(source, **settings)

    @staticmethod
    def record_graph(model, **settings):
        """Record the forward path, local hooks and module identities before temporary edits."""
        if "." in (__package__ or ""):
            from ..neuronkit.graph_watch import capture
        else:
            from neuronkit.graph_watch import capture
        return capture(model, **settings)

    @staticmethod
    def run_stages(campaign, steps, **settings):
        """Admit recoverable stages while leaving a time reserve at stage boundaries."""
        if "." in (__package__ or ""):
            from ..neuronkit.run_window import advance
        else:
            from neuronkit.run_window import advance
        return advance(campaign, steps, **settings)

    @staticmethod
    def verify_cues(inputs, roles, **settings):
        """Verify that only one source changed on each controlled input edge."""
        if "." in (__package__ or ""):
            from ..neuronkit.switch_grid import verify_inputs
        else:
            from neuronkit.switch_grid import verify_inputs
        return verify_inputs(inputs, roles, **settings)

    @staticmethod
    def check_both(answers, labels, **settings):
        """Separate switching with both cues from switching to a wrong answer."""
        if "." in (__package__ or ""):
            from ..neuronkit.switch_grid import review
        else:
            from neuronkit.switch_grid import review
        return review(answers, labels, **settings)

    @staticmethod
    def compare_switches(previous, proposed, **settings):
        """Compare correct or conflicting responses across crossed repeats."""
        if "." in (__package__ or ""):
            from ..neuronkit.switch_grid import compare
        else:
            from neuronkit.switch_grid import compare
        return compare(previous, proposed, **settings)

    @staticmethod
    def plan_relay_swap(signal, stratum, **settings):
        """Pair signal exchanges with same-category controls, without target labels."""
        if "." in (__package__ or ""):
            from ..neuronkit.relay_audit import design
        else:
            from neuronkit.relay_audit import design
        return design(signal, stratum, **settings)

    @staticmethod
    def audit_relay(target, early, late, answer, **settings):
        """Trace eight combinations of early, late and final correctness."""
        if "." in (__package__ or ""):
            from ..neuronkit.relay_audit import trail
        else:
            from neuronkit.relay_audit import trail
        return trail(target, early, late, answer, **settings)

    @staticmethod
    def score_relay_swap(signal, stratum, partners, original, self_copy, sham, cross, **settings):
        """Test donor tracking against self-copy and same-category controls."""
        if "." in (__package__ or ""):
            from ..neuronkit.relay_audit import transfer
        else:
            from neuronkit.relay_audit import transfer
        return transfer(signal, stratum, partners, original, self_copy, sham, cross, **settings)

    @staticmethod
    def swap_relay(module, columns, positions, **settings):
        """Intervene on native and direct paths separately at one recorded visit."""
        if "." in (__package__ or ""):
            from ..neuronkit.relay_swap import split_input
        else:
            from neuronkit.relay_swap import split_input
        return split_input(module, columns, positions, **settings)

    @staticmethod
    def check_response_contracts(rows, earlier, later, **settings):
        """Score changes against explicit output requests, retaining unresolved responses."""
        if "." in (__package__ or ""):
            from ..neuronkit.request_grade import compare
        else:
            from neuronkit.request_grade import compare
        return compare(rows, earlier, later, **settings)

    @staticmethod
    def fit_deference(states, compatible, protected, **settings):
        """Limit an existing permission from observed compatibility while protecting measured states."""
        if "." in (__package__ or ""):
            from ..neuronkit.deference import fit
        else:
            from neuronkit.deference import fit
        return fit(states, compatible, protected, **settings)

    @staticmethod
    def sweep_boundary(sites, run, ids, row, home, away, **settings):
        """Measure one direction of a recurrent hidden-prefix intervention, with self controls."""
        if "." in (__package__ or ""):
            from ..neuronkit.boundary_sweep import sweep
        else:
            from neuronkit.boundary_sweep import sweep
        return sweep(sites, run, ids, row, home, away, **settings)

    @staticmethod
    def pair_boundaries(before, after, **settings):
        """Match two opposed boundary sweeps and compare both choices and margins."""
        if "." in (__package__ or ""):
            from ..neuronkit.boundary_sweep import pair
        else:
            from neuronkit.boundary_sweep import pair
        return pair(before, after, **settings)

    @staticmethod
    def fit_veto(positive, negative, groups, protected, **settings):
        """Fit paired inhibitory directions that preserve the specified hidden states."""
        if "." in (__package__ or ""):
            from ..neuronkit.paired_veto import fit
        else:
            from neuronkit.paired_veto import fit
        return fit(positive, negative, groups, protected, **settings)

    @staticmethod
    def compare_runs(baseline, candidate, **settings):
        """Compare graded answers under reordered and repeated generation."""
        if "." in (__package__ or ""):
            from ..neuronkit.repeat_outcomes import compare
        else:
            from neuronkit.repeat_outcomes import compare
        return compare(baseline, candidate, **settings)

    @staticmethod
    def reinforce_energy(gain, live, quiet, **settings):
        """Cover blind directions of an energy detector and verify its stored spectral floor."""
        if "." in (__package__ or ""):
            from ..neuronkit.energy_guard import reinforce
        else:
            from neuronkit.energy_guard import reinforce
        return reinforce(gain, live, quiet, **settings)

    @staticmethod
    def connect_recurrent(root, source, slots, schedule, gain, **settings):
        """Apply one learned gain in a verified order across repeated visits."""
        if "." in (__package__ or ""):
            from ..neuronkit.recurrent_gain import connect
        else:
            from neuronkit.recurrent_gain import connect
        return connect(root, source, slots, schedule, gain, **settings)

    @staticmethod
    def rotate_basis(weight, direction, travel, **settings):
        """Move along a rotation while preserving column geometry."""
        if "." in (__package__ or ""):
            from ..neuronkit.orbit import orbit
        else:
            from neuronkit.orbit import orbit
        return orbit(weight, direction, travel, **settings)

    @staticmethod
    def stable_response(site, execute, score, **settings):
        """Compare factored gradients at several scales before ranking edits."""
        if "." in (__package__ or ""):
            from ..neuronkit.tailgrad import checked
        else:
            from neuronkit.tailgrad import checked
        return checked(site, execute, score, **settings)

    @staticmethod
    def check_scales(y, raw, scales, rtol, atol, **settings):
        """Check sensitivity to scaling and report usable rows."""
        if "." in (__package__ or ""):
            from ..neuronkit.grad_scaling import certify
        else:
            from neuronkit.grad_scaling import certify
        return certify(y, raw, scales, rtol, atol, **settings)

    @staticmethod
    def cell_search(weight, output, source, slack, **settings):
        """Search single parameter interventions from factored gradients."""
        if "." in (__package__ or ""):
            from ..neuronkit.needle import Finder
        else:
            from neuronkit.needle import Finder
        return Finder(weight, output, source, slack, **settings)

    @staticmethod
    def cell_index(finder, **settings):
        """Index reusable bounds for repeated single parameter searches."""
        if "." in (__package__ or ""):
            from ..neuronkit.needle_index import Index
        else:
            from neuronkit.needle_index import Index
        return Index(finder, **settings)

    @staticmethod
    def cell_window(index, targets, radius, **settings):
        """Compile an ordered set of target edits and their bounds."""
        if "." in (__package__ or ""):
            from ..neuronkit.needle_window import compile_window
        else:
            from neuronkit.needle_window import compile_window
        return compile_window(index, targets, radius, **settings)

    @staticmethod
    def gradient_identity(configuration, *inputs, **settings):
        """Bind factors to the input data and run configuration."""
        if "." in (__package__ or ""):
            from ..neuronkit.gradient_archive import identity
        else:
            from neuronkit.gradient_archive import identity
        return identity(configuration, *inputs, **settings)

    @staticmethod
    def save_gradients(ledger, name, factors, slack, **settings):
        """Persist factors and guards for the current ledger revision."""
        if "." in (__package__ or ""):
            from ..neuronkit.gradient_archive import remember
        else:
            from neuronkit.gradient_archive import remember
        return remember(ledger, name, factors, slack, **settings)

    @staticmethod
    def restore_gradients(ledger, key, **settings):
        """Reopen a factored archive only in a matching context."""
        if "." in (__package__ or ""):
            from ..neuronkit.gradient_archive import reopen
        else:
            from neuronkit.gradient_archive import reopen
        return reopen(ledger, key, **settings)

    @staticmethod
    def recover_patch(ledger, key, **settings):
        """Recover a ranked edit from a verified archive."""
        if "." in (__package__ or ""):
            from ..neuronkit.gradient_archive import patch
        else:
            from neuronkit.gradient_archive import patch
        return patch(ledger, key, **settings)

    @staticmethod
    def motion_book(conditions, note, **settings):
        """Assemble a local gallery of motion experiments and ablations."""
        if "." in (__package__ or ""):
            from ..neuronkit.motion_book import MotionBook
        else:
            from neuronkit.motion_book import MotionBook
        return MotionBook(conditions, note, **settings)

    @staticmethod
    def storage_receipt(sent, received, **settings):
        """Locate rounding, endpoint and transport differences in a packet."""
        if "." in (__package__ or ""):
            from ..neuronkit.storage_audit import inspect
        else:
            from neuronkit.storage_audit import inspect
        return inspect(sent, received, **settings)

    @staticmethod
    def mix_table(original, final, base, prediction, measured, **settings):
        """Build a linear search table with guard and disagreement costs."""
        if "." in (__package__ or ""):
            from ..neuronkit.guarded_mix import design
        else:
            from neuronkit.guarded_mix import design
        return design(original, final, base, prediction, measured, **settings)

    @staticmethod
    def solve_mix(table, values, **settings):
        """Select feasible strengths on a discrete grid and report search limits."""
        if "." in (__package__ or ""):
            from ..neuronkit.guarded_mix import solve
        else:
            from neuronkit.guarded_mix import solve
        return solve(table, values, **settings)

    @staticmethod
    def joint_cells(bank, choices, targets, **settings):
        """Choose cells together subject to cost, connectivity and retention limits."""
        if "." in (__package__ or ""):
            from ..neuronkit.cooperate import cooperate
        else:
            from neuronkit.cooperate import cooperate
        return cooperate(bank, choices, targets, **settings)

    @staticmethod
    def observe_logits(ids, logits, labels, **settings):
        """Capture the best allowed token and strongest rival by example."""
        if "." in (__package__ or ""):
            from ..neuronkit.margin_trace import Observation
        else:
            from neuronkit.margin_trace import Observation
        return Observation.from_logits(ids, logits, labels, **settings)

    @staticmethod
    def trace_margins(previous, current, **settings):
        """Separate true changes, alternate credit, rival shifts and prediction error."""
        if "." in (__package__ or ""):
            from ..neuronkit.margin_trace import trace
        else:
            from neuronkit.margin_trace import trace
        return trace(previous, current, **settings)

    @staticmethod
    def time_grid(photos, **settings):
        """Build matched trials for past, present and predicted location."""
        if "." in (__package__ or ""):
            from ..neuronkit.time_grid import design
        else:
            from neuronkit.time_grid import design
        return design(photos, **settings)

    @staticmethod
    def separate_motion(first, second, **settings):
        """Separate local movement and appearance from background change."""
        if "." in (__package__ or ""):
            from ..neuronkit.impulse_pair import split
        else:
            from neuronkit.impulse_pair import split
        return split(first, second, **settings)

    @staticmethod
    def confirm_motion(bank, reader, witness, **settings):
        """Check candidate motion using a second learned view."""
        if "." in (__package__ or ""):
            from ..neuronkit.impulse_pair import Confirmed
        else:
            from neuronkit.impulse_pair import Confirmed
        return Confirmed(bank, reader, witness, **settings)

    @staticmethod
    def transport_target(current, direction, goal, **settings):
        """Measure target movement along each proposed direction."""
        if "." in (__package__ or ""):
            from ..neuronkit.transport_bound import measure
        else:
            from neuronkit.transport_bound import measure
        return measure(current, direction, goal, **settings)

    @staticmethod
    def transport_floor(measurements, groups, **settings):
        """Estimate a conservative lower displacement across groups."""
        if "." in (__package__ or ""):
            from ..neuronkit.transport_bound import calibrate
        else:
            from neuronkit.transport_bound import calibrate
        return calibrate(measurements, groups, **settings)

    @staticmethod
    def local_focus(metrics, **settings):
        """Measure local agreement between two sensory states."""
        if "." in (__package__ or ""):
            from ..neuronkit.paired_focus import Local
        else:
            from neuronkit.paired_focus import Local
        return Local(metrics, **settings)

    @staticmethod
    def joint_focus(metrics, **settings):
        """Combine local and global motion evidence."""
        if "." in (__package__ or ""):
            from ..neuronkit.paired_focus import Joined
        else:
            from neuronkit.paired_focus import Joined
        return Joined(metrics, **settings)

    @staticmethod
    def time_bank(**settings):
        """Keep observed and predicted sensory states in causal order."""
        if "." in (__package__ or ""):
            from ..neuronkit.time_bank import Register
        else:
            from neuronkit.time_bank import Register
        return Register(**settings)

    @staticmethod
    def time_selector(weight, bias, bands, **settings):
        """Select a temporal view from an internal activation."""
        if "." in (__package__ or ""):
            from ..neuronkit.time_recall import Select
        else:
            from neuronkit.time_recall import Select
        return Select(weight, bias, bands, **settings)

    @staticmethod
    def time_recall(selector, **settings):
        """Read a temporal view using existing sensory projections."""
        if "." in (__package__ or ""):
            from ..neuronkit.time_recall import Recall
        else:
            from neuronkit.time_recall import Recall
        return Recall(selector, **settings)

    @staticmethod
    def time_path(root, sensor, control, source, unit, **settings):
        """Bind a causal memory to a recurrent visit and remove it on exit."""
        if "." in (__package__ or ""):
            from ..neuronkit.time_recall import connect
        else:
            from neuronkit.time_recall import connect
        return connect(root, sensor, control, source, unit, **settings)

    @staticmethod
    def sequence_fork(cell, channels, **settings):
        """Keep a tentative sensory state and its continued alternative."""
        if "." in (__package__ or ""):
            from ..neuronkit.forks import Fork
        else:
            from neuronkit.forks import Fork
        return Fork(cell, channels, **settings)

    @staticmethod
    def feedback_unit(sensor, judge, tentative, **settings):
        """Review a sensory event at a later layer using tied weights."""
        if "." in (__package__ or ""):
            from ..neuronkit.reentry import Return
        else:
            from neuronkit.reentry import Return
        return Return(sensor, judge, tentative, **settings)

    @staticmethod
    def feedback_tap(source, **settings):
        """Expose a physical source for a later neural correction."""
        if "." in (__package__ or ""):
            from ..neuronkit.reentry import landing
        else:
            from neuronkit.reentry import landing
        return landing(source, **settings)

    @staticmethod
    def feedback_path(root, sensor, source, control, unit, **settings):
        """Mount one temporary revision edge. Supply a cache binding."""
        if "." in (__package__ or ""):
            from ..neuronkit.reentry import connect
        else:
            from neuronkit.reentry import connect
        return connect(root, sensor, source, control, unit, **settings)

    @staticmethod
    def match_worlds(original, swapped, peer, **settings):
        """Compare an intervention with its independent natural partner."""
        if "." in (__package__ or ""):
            from ..neuronkit.counterpath import correspondence
        else:
            from neuronkit.counterpath import correspondence
        return correspondence(original, swapped, peer, **settings)

    @staticmethod
    def verify_path(original, swapped, blocked, both, **settings):
        """Check a paired intervention against copy and severed controls."""
        if "." in (__package__ or ""):
            from ..neuronkit.counterpath import contrast
        else:
            from neuronkit.counterpath import contrast
        return contrast(original, swapped, blocked, both, **settings)

    @staticmethod
    def union_fit(signals, desired, scale, **settings):
        """Find a small union of two-signal activation regions."""
        if "." in (__package__ or ""):
            from ..neuronkit.orthants import fit
        else:
            from neuronkit.orthants import fit
        return fit(signals, desired, scale, **settings)

    @staticmethod
    def region_cell(bands, **settings):
        """Create a cooperative activation with the calibrated corner regions."""
        if "." in (__package__ or ""):
            from ..neuronkit.orthants import Union
        else:
            from neuronkit.orthants import Union
        return Union(bands, **settings)

    @staticmethod
    def environment_fit(x, y, factors, **settings):
        """Bound activation separation under additive uncertainty."""
        if "." in (__package__ or ""):
            from ..neuronkit.environments import fit
        else:
            from neuronkit.environments import fit
        return fit(x, y, factors, **settings)

    @staticmethod
    def split_environment(x, y, factors, **settings):
        """Fit the same perturbation family via small marginal supports."""
        if "." in (__package__ or ""):
            from ..neuronkit.marginal_hull import fit
        else:
            from neuronkit.marginal_hull import fit
        return fit(x, y, factors, **settings)

    @staticmethod
    def verify_environment(x, y, factors, result, **settings):
        """Rebuild primal and dual bounds on the original measurements."""
        if "." in (__package__ or ""):
            from ..neuronkit.environments import verify
        else:
            from neuronkit.environments import verify
        return verify(x, y, factors, result, **settings)

    @staticmethod
    def exposure(x, y, factors, directions, **settings):
        """Test proposed directions over all additive perturbation choices."""
        if "." in (__package__ or ""):
            from ..neuronkit.environments import expose
        else:
            from neuronkit.environments import expose
        return expose(x, y, factors, directions, **settings)

    @staticmethod
    def blend_path(scores, mask, effects, **settings):
        """Compare two proposals across a continuous blend interval."""
        if "." in (__package__ or ""):
            from ..neuronkit.blend_bound import Path
        else:
            from neuronkit.blend_bound import Path
        return Path(scores, mask, effects, **settings)

    @staticmethod
    def blend_index(path, **settings):
        """Trim dominated affine scores for repeated discrete blend searches."""
        if "." in (__package__ or ""):
            from ..neuronkit.blend_index import Index
        else:
            from neuronkit.blend_index import Index
        return Index(path, **settings)

    @staticmethod
    def storage_gate(positive, negative, sensitivity, **settings):
        """Find conjunctive directions sharing thresholds across storage formats."""
        if "." in (__package__ or ""):
            from ..neuronkit.common_bands import fit
        else:
            from neuronkit.common_bands import fit
        return fit(positive, negative, sensitivity, **settings)

    @staticmethod
    def motion_guess(bank, **settings):
        """Infer a movement and transport the observed temporal difference."""
        if "." in (__package__ or ""):
            from ..neuronkit.anticipate import Anticipate
        else:
            from neuronkit.anticipate import Anticipate
        return Anticipate(bank, **settings)

    @staticmethod
    def verify_motion(bank, **settings):
        """Check forward and reverse agreement before extrapolation."""
        if "." in (__package__ or ""):
            from ..neuronkit.motion_check import Consistent
        else:
            from neuronkit.motion_check import Consistent
        return Consistent(bank, **settings)

    @staticmethod
    def motion_invariants(bank, **settings):
        """Compile conserved features of approximately periodic maps."""
        if "." in (__package__ or ""):
            from ..neuronkit.integrals import compile_fixed
        else:
            from neuronkit.integrals import compile_fixed
        return compile_fixed(bank, **settings)

    @staticmethod
    def appearance_basis(states, differences, **settings):
        """Calibrate two channel metrics from matched subjects."""
        if "." in (__package__ or ""):
            from ..neuronkit.continuity import calibrate
        else:
            from neuronkit.continuity import calibrate
        return calibrate(states, differences, **settings)

    @staticmethod
    def appearance_fit(representation, features, positive, **settings):
        """Fit a learned appearance veto on paired substitutions."""
        if "." in (__package__ or ""):
            from ..neuronkit.continuity import learn
        else:
            from neuronkit.continuity import learn
        return learn(representation, features, positive, **settings)

    @staticmethod
    def appearance_laws(metrics, projection, **settings):
        """Add invariant diagnostics to an appearance representation."""
        if "." in (__package__ or ""):
            from ..neuronkit.continuity_law import Laws
        else:
            from neuronkit.continuity_law import Laws
        return Laws(metrics, projection, **settings)

    @staticmethod
    def tracked_motion(bank, reader, **settings):
        """Require matched appearance and motion for a prediction."""
        if "." in (__package__ or ""):
            from ..neuronkit.continuity import Tracked
        else:
            from neuronkit.continuity import Tracked
        return Tracked(bank, reader, **settings)

    @staticmethod
    def forecast_unit(mechanism, **settings):
        """Carry a prediction on consecutive camera embeddings."""
        if "." in (__package__ or ""):
            from ..neuronkit.future_wire import Ahead
        else:
            from neuronkit.future_wire import Ahead
        return Ahead(mechanism, **settings)

    @staticmethod
    def forecast_path(root, sensor, unit, **settings):
        """Use a temporary forecasting connection with stream isolation."""
        if "." in (__package__ or ""):
            from ..neuronkit.future_wire import connect
        else:
            from neuronkit.future_wire import connect
        return connect(root, sensor, unit, **settings)

    @staticmethod
    def temporal_pairs(photos, velocity, **settings):
        """Make time-reversed pairs with an identical second observation."""
        if "." in (__package__ or ""):
            from ..neuronkit.pursuit import plates
        else:
            from neuronkit.pursuit import plates
        return plates(photos, velocity, **settings)

    @staticmethod
    def temporal_grid(photos, **settings):
        """Create four starts by four endpoints with static controls."""
        if "." in (__package__ or ""):
            from ..neuronkit.crossroads import square
        else:
            from neuronkit.crossroads import square
        return square(photos, **settings)

    @staticmethod
    def temporal_limits(series, prompt, **settings):
        """Measure exact single-observation answer ceilings on the supplied rows."""
        if "." in (__package__ or ""):
            from ..neuronkit.junction import ceiling
        else:
            from neuronkit.junction import ceiling
        return ceiling(series, prompt, **settings)

    @staticmethod
    def temporal_score(series, answers, **settings):
        """Score crossed destinations and changed or preserved coordinates."""
        if "." in (__package__ or ""):
            from ..neuronkit.junction import measure
        else:
            from neuronkit.junction import measure
        return measure(series, answers, **settings)

    @staticmethod
    def capture_response(site, execute, score, **settings):
        """Record factored response derivatives on a single-use projection."""
        if "." in (__package__ or ""):
            from ..neuronkit.tailgrad import measure
        else:
            from neuronkit.tailgrad import measure
        return measure(site, execute, score, **settings)

    @staticmethod
    def edit_factors(output, source, lower, **settings):
        """Fit matrix changes against score intervals with protected spans."""
        if "." in (__package__ or ""):
            from ..neuronkit.outer_bound import fit
        else:
            from neuronkit.outer_bound import fit
        return fit(output, source, lower, **settings)

    @staticmethod
    def link_echo(x, y, **settings):
        """Match centers from paired hidden writes. Check on unseen inputs."""
        if "." in (__package__ or ""):
            from ..neuronkit.echo import fit
        else:
            from neuronkit.echo import fit
        return fit(x, y, **settings)

    @staticmethod
    def echo(root, source, receiver, unit, **settings):
        """Temporarily connect two live projections before native normalization."""
        if "." in (__package__ or ""):
            from ..neuronkit.echo import connect
        else:
            from neuronkit.echo import connect
        return connect(root, source, receiver, unit, **settings)

    @staticmethod
    def flow_fit(previous, event, subsequent, **settings):
        """Recover repeated transformations from paired state transitions."""
        if "." in (__package__ or ""):
            from ..neuronkit.stateflow import learn
        else:
            from neuronkit.stateflow import learn
        return learn(previous, event, subsequent, **settings)

    @staticmethod
    def history_cell(read, keys, codes, operators, limits, **settings):
        """Create an affine recurrent cell driven by hidden feature events."""
        if "." in (__package__ or ""):
            from ..neuronkit.history_wire import History
        else:
            from neuronkit.history_wire import History
        return History(read, keys, codes, operators, limits, **settings)

    @staticmethod
    def receptor(projection, write, limits, **settings):
        """Blend a history into an active subspace and preserve its complement."""
        if "." in (__package__ or ""):
            from ..neuronkit.history_wire import Receptor
        else:
            from neuronkit.history_wire import Receptor
        return Receptor(projection, write, limits, **settings)

    @staticmethod
    def history_wire(root, observations, source, unit, targets, **settings):
        """Attach hidden memory with explicit cache ownership and cleanup."""
        if "." in (__package__ or ""):
            from ..neuronkit.history_wire import connect
        else:
            from neuronkit.history_wire import connect
        return connect(root, observations, source, unit, targets, **settings)

    @staticmethod
    def projection_inverse(writes, down, **settings):
        """Decode isolated writes in their native feature coordinates."""
        if "." in (__package__ or ""):
            from ..neuronkit.recall import invert
        else:
            from neuronkit.recall import invert
        return invert(writes, down, **settings)

    @staticmethod
    def match_channels(states, responses, **settings):
        """Fit only on observed signed responses for each receiver."""
        if "." in (__package__ or ""):
            from ..neuronkit.recall import associate
        else:
            from neuronkit.recall import associate
        return associate(states, responses, **settings)

    @staticmethod
    def recall(directions, magnitude, limits, **settings):
        """Use a common state to drive an existing bank of gated neurons."""
        if "." in (__package__ or ""):
            from ..neuronkit.recall import Recall
        else:
            from neuronkit.recall import Recall
        return Recall(directions, magnitude, limits, **settings)

    @staticmethod
    def sustain(module, order, **settings):
        """Hold an intermediate across decoding to avoid donor retirement."""
        if "." in (__package__ or ""):
            from ..neuronkit.sustain import sustain
        else:
            from neuronkit.sustain import sustain
        return sustain(module, order, **settings)

    @staticmethod
    def guard_path(on, off, groups, previous, **settings):
        """Sweep retention strength under omissions of entire contrast families."""
        if "." in (__package__ or ""):
            from ..neuronkit.retention_curve import fit
        else:
            from neuronkit.retention_curve import fit
        return fit(on, off, groups, previous, **settings)

    @staticmethod
    def readout_span(weight, paths, **settings):
        """Restrict a vocabulary readout to the span of available writes."""
        if "." in (__package__ or ""):
            from ..neuronkit.receptive import project
        else:
            from neuronkit.receptive import project
        return project(weight, paths, **settings)

    @staticmethod
    def attainable(read, target, **settings):
        """Bound full-vocabulary margins with an active set of rivals."""
        if "." in (__package__ or ""):
            from ..neuronkit.receptive import search
        else:
            from neuronkit.receptive import search
        return search(read, target, **settings)

    @staticmethod
    def equalize(x, goal, **settings):
        """Match a reference energy using tied SiLU gate and up neurons."""
        if "." in (__package__ or ""):
            from ..neuronkit.equalize import learn
        else:
            from neuronkit.equalize import learn
        return learn(x, goal, **settings)

    @staticmethod
    def stress_bank(source, target, **settings):
        """Test possible routing mistakes and alternative feature assignments."""
        if "." in (__package__ or ""):
            from ..neuronkit.stress_bank import Battery
        else:
            from neuronkit.stress_bank import Battery
        return Battery(source, target, **settings)

    @staticmethod
    def review_chain(groups, outcomes, axis, truth, baseline, sites):
        """Require every item and intervention within each designated group."""
        if "." in (__package__ or ""):
            from ..neuronkit.transfer_chain import review
        else:
            from neuronkit.transfer_chain import review
        return review(groups, outcomes, axis, truth, baseline, sites)

    @staticmethod
    def alignment_band(original, proposed, **settings):
        """Derive tolerance for the old signal from compatible controls."""
        if "." in (__package__ or ""):
            from ..neuronkit.self_guard import fit
        else:
            from neuronkit.self_guard import fit
        return fit(original, proposed, **settings)

    @staticmethod
    def keep_aligned(receptor, bands, **settings):
        """Preserve compatible projected signals and repair other directions."""
        if "." in (__package__ or ""):
            from ..neuronkit.self_guard import Selective
        else:
            from neuronkit.self_guard import Selective
        return Selective(receptor, bands, **settings)

    @staticmethod
    def protect_scale(receiver, reference, bands, **settings):
        """Keep compatible native writes and couple the rest."""
        if "." in (__package__ or ""):
            from ..neuronkit.self_guard import Concordant
        else:
            from neuronkit.self_guard import Concordant
        return Concordant(receiver, reference, bands, **settings)

    @staticmethod
    def timing_gate(key, bands, limits, **settings):
        """Calibrate response timing on hidden activity and receiver strength."""
        if "." in (__package__ or ""):
            from ..neuronkit.synctime import Timing
        else:
            from neuronkit.synctime import Timing
        return Timing(key, bands, limits, **settings)

    @staticmethod
    def timing_source(root, source, timer, **settings):
        """Bind timing to the observed stream within a single decoder call."""
        if "." in (__package__ or ""):
            from ..neuronkit.synctime import cue
        else:
            from neuronkit.synctime import cue
        return cue(root, source, timer, **settings)

    @staticmethod
    def full_response(x, z, power, drive, rate, columns, **settings):
        """Evaluate the entire projected vocabulary competition for a candidate."""
        if "." in (__package__ or ""):
            from ..neuronkit.full_rivals import response
        else:
            from neuronkit.full_rivals import response
        return response(x, z, power, drive, rate, columns, **settings)

    @staticmethod
    def competing_tokens(weight, states, accepted, **settings):
        """Find high scoring rivals beyond an existing shortlist."""
        if "." in (__package__ or ""):
            from ..neuronkit.contestants import scan
        else:
            from neuronkit.contestants import scan
        return scan(weight, states, accepted, **settings)

    @staticmethod
    def separate_states(x, positive, **settings):
        """Bound the largest gap that a linear activation detector could achieve."""
        if "." in (__package__ or ""):
            from ..neuronkit.polarity import separate
        else:
            from neuronkit.polarity import separate
        return separate(x, positive, **settings)

    @staticmethod
    def check_separation(x, positive, result, **settings):
        """Verify a stored direction and mixture directly against the data."""
        if "." in (__package__ or ""):
            from ..neuronkit.polarity import check
        else:
            from neuronkit.polarity import check
        return check(x, positive, result, **settings)

    @staticmethod
    def group_detectors(on, off, groups, **settings):
        """Fit several active groups against the same controls."""
        if "." in (__package__ or ""):
            from ..neuronkit.committee import separate
        else:
            from neuronkit.committee import separate
        return separate(on, off, groups, **settings)

    @staticmethod
    def select_detectors(active, **settings):
        """Cover required activations with a limited number of directions."""
        if "." in (__package__ or ""):
            from ..neuronkit.committee import cover
        else:
            from neuronkit.committee import cover
        return cover(active, **settings)

    @staticmethod
    def committee(weight, limits, **settings):
        """Read a union of independently calibrated signals."""
        if "." in (__package__ or ""):
            from ..neuronkit.committee import Committee
        else:
            from neuronkit.committee import Committee
        return Committee(weight, limits, **settings)

    @staticmethod
    def check_journey(states, centers, times, answers, expected, correct, **settings):
        """Compare pre-answer milestones with the final prediction."""
        if "." in (__package__ or ""):
            from ..neuronkit.journey import observe
        else:
            from neuronkit.journey import observe
        return observe(states, centers, times, answers, expected, correct, **settings)

    @staticmethod
    def motion_fit(previous, event, subsequent, **settings):
        """Fit separable orthogonal latent motions from paired states."""
        if "." in (__package__ or ""):
            from ..neuronkit.bilateral import learn
        else:
            from neuronkit.bilateral import learn
        return learn(previous, event, subsequent, **settings)

    @staticmethod
    def contraction_fit(previous, event, subsequent, **settings):
        """Fit information-losing spatial changes under a norm bound."""
        if "." in (__package__ or ""):
            from ..neuronkit.contraction import learn
        else:
            from neuronkit.contraction import learn
        return learn(previous, event, subsequent, **settings)

    @staticmethod
    def compress_sensor(frames, donor, features, **settings):
        """Learn an optical bottleneck in the span of actual donor kernels."""
        if "." in (__package__ or ""):
            from ..neuronkit.optic import learn
        else:
            from neuronkit.optic import learn
        return learn(frames, donor, features, **settings)

    @staticmethod
    def remove_nuisance(background, rank, **settings):
        """Learn the background subspace without a labeled subject."""
        if "." in (__package__ or ""):
            from ..neuronkit.surround import learn
        else:
            from neuronkit.surround import learn
        return learn(background, rank, **settings)

    @staticmethod
    def contrast_fit(states, activity, **settings):
        """Match the spatial distribution of contrast to native neuron activity."""
        if "." in (__package__ or ""):
            from ..neuronkit.photorelay import align
        else:
            from neuronkit.photorelay import align
        return align(states, activity, **settings)

    @staticmethod
    def share_budget(tile, **settings):
        """Intervene in normalized channels before a shared L2 normalization."""
        if "." in (__package__ or ""):
            from ..neuronkit.flux import attach
        else:
            from neuronkit.flux import attach
        return attach(tile, **settings)

    @staticmethod
    def deliver_signal(power, target, **settings):
        """Recover raw amplitudes for a bounded normalized write."""
        if "." in (__package__ or ""):
            from ..neuronkit.flux import deliver
        else:
            from neuronkit.flux import deliver
        return deliver(power, target, **settings)

    @staticmethod
    def conjunction_fit(x, desired, scale, **settings):
        """Check whether separate gate bounds can satisfy all controls."""
        if "." in (__package__ or ""):
            from ..neuronkit.conjunction import calibrate
        else:
            from neuronkit.conjunction import calibrate
        return calibrate(x, desired, scale, **settings)

    @staticmethod
    def refine_gate(weight, states, desired, other, band, **settings):
        """Repair one gate while respecting fixed evidence on other paths."""
        if "." in (__package__ or ""):
            from ..neuronkit.conjunction import refine
        else:
            from neuronkit.conjunction import refine
        return refine(weight, states, desired, other, band, **settings)

    @staticmethod
    def bind_events(keys, bands, actions, **settings):
        """Combine multiple activation moments into causal event magnitudes."""
        if "." in (__package__ or ""):
            from ..neuronkit.chord import Chord
        else:
            from neuronkit.chord import Chord
        return Chord(keys, bands, actions, **settings)

    @staticmethod
    def linked_vision(camera, motion, projection, detector, pilot, limits, **settings):
        """Drive a learned visual state from time-sensitive hidden activity."""
        if "." in (__package__ or ""):
            from ..neuronkit.chord import Linked
        else:
            from neuronkit.chord import Linked
        return Linked(camera, motion, projection, detector, pilot, limits, **settings)

    @staticmethod
    def visual_cell(camera, motion, projection, keys, pilot, limits, **settings):
        """Connect sensory dynamics to gated neurons without answer labels."""
        if "." in (__package__ or ""):
            from ..neuronkit.inner_vision import Forecast
        else:
            from neuronkit.inner_vision import Forecast
        return Forecast(camera, motion, projection, keys, pilot, limits, **settings)

    @staticmethod
    def visual_path(root, first, controller, neurons, unit, **settings):
        """Temporarily wire an internal forecast into an isolated eval host."""
        if "." in (__package__ or ""):
            from ..neuronkit.inner_vision import connect
        else:
            from neuronkit.inner_vision import connect
        return connect(root, first, controller, neurons, unit, **settings)

    @staticmethod
    def visual_schedule(enter, actions, **settings):
        """Save and replay only states that can change under fixed control."""
        if "." in (__package__ or ""):
            from ..neuronkit.waypoints import Schedule
        else:
            from neuronkit.waypoints import Schedule
        return Schedule(enter, actions, **settings)

    @staticmethod
    def reach(read, target, **settings):
        """Bound the margin a linear output can achieve within a norm budget."""
        if "." in (__package__ or ""):
            from ..neuronkit.reach import analyze
        else:
            from neuronkit.reach import analyze
        return analyze(read, target, **settings)

    @staticmethod
    def redirect(read, target, states, margin, **settings):
        """Propose a stored column under rehearsal constraints. Check before use."""
        if "." in (__package__ or ""):
            from ..neuronkit.reach import seed
        else:
            from neuronkit.reach import seed
        return seed(read, target, states, margin, **settings)

    @staticmethod
    def transmission(x, z, power, features, rate, read, basis, **settings):
        """Build the compressed response of a normalized, widened MLP."""
        if "." in (__package__ or ""):
            from ..neuronkit.transmit import Transmission
        else:
            from neuronkit.transmit import Transmission
        return Transmission(x, z, power, features, rate, read, basis, **settings)

    @staticmethod
    def transmit(path, accepted, **settings):
        """Learn outgoing receptor columns for the recorded activation paths."""
        if "." in (__package__ or ""):
            from ..neuronkit.transmit import fit
        else:
            from neuronkit.transmit import fit
        return fit(path, accepted, **settings)

    @staticmethod
    def controller(on, off, groups, **settings):
        """Fit a matched hidden contrast with whole-family leave-outs."""
        if "." in (__package__ or ""):
            from ..neuronkit.selective import fit
        else:
            from neuronkit.selective import fit
        return fit(on, off, groups, **settings)

    @staticmethod
    def circuit(source, **settings):
        """Create a route for a decoder, requiring an explicit binding identity."""
        if "." in (__package__ or ""):
            from ..neuronkit.conduit import Route
        else:
            from neuronkit.conduit import Route
        return Route(source, **settings)

    @staticmethod
    def conduit(root, source, receptor, route, **settings):
        """Temporarily connect neural activations through the supplied route."""
        if "." in (__package__ or ""):
            from ..neuronkit.conduit import connect
        else:
            from neuronkit.conduit import connect
        return connect(root, source, receptor, route, **settings)

    @staticmethod
    def counter(folder, **settings):
        """Rehearse a complete synthetic arithmetic transplant on CPU."""
        if "." in (__package__ or ""):
            from ..neuronkit.circuit_demo import run
        else:
            from neuronkit.circuit_demo import run
        return run(folder, **settings)

    @staticmethod
    def screen(grades, *protected, rubric):
        """Prepare a compact multi-run screen for already-graded trials.

        The returned Guard accepts frames from guard.baseline.panel.pack().
        It cannot establish that token generation or grading was valid.
        """
        from .wsp_panels import Panel, Guard

        p, base = Panel.from_mapping(grades, rubric=rubric)
        return Guard(base, *(p.pack(ref) for ref in protected))

    @staticmethod
    def sparse(states, weight, accepted, margin, *, cap, **settings):
        """Search individual cells under joint margin constraints. Optional SciPy."""
        if "." in (__package__ or ""):
            from ..neuronkit.sparse_rank import reweight
        else:
            from neuronkit.sparse_rank import reweight
        return reweight(states, weight, accepted, margin, cap=cap, **settings)

    @staticmethod
    def combinations(names, frames, *references, **settings):
        """Trace minimal causes on all graded cases and plan loss-free steps."""
        from .wsp_combinations import Combinations

        return Combinations(names, frames, *references, **settings)

    @staticmethod
    def arc(weight, layouts, answers, **settings):
        """Reduce a normalized neuron path over the full output vocabulary."""
        if "." in (__package__ or ""):
            from ..neuronkit.arc import prepare
        else:
            from neuronkit.arc import prepare
        return prepare(weight, layouts, answers, **settings)

    @staticmethod
    def trajectory(x, z, power, activation, endpoint, rate, send, **settings):
        """Compute a normalized hidden line for arc. No change to installed weights."""
        if "." in (__package__ or ""):
            from ..neuronkit.vocabulary import trajectory
        else:
            from neuronkit.vocabulary import trajectory
        return trajectory(x, z, power, activation, endpoint, rate, send, **settings)

    @staticmethod
    def implant(x, z, power, rate, read, initial, accepted, quiet, **settings):
        """Fit hidden SiLU neurons for the normalized residual. No live mutation."""
        if "." in (__package__ or ""):
            from ..neuronkit.implant import fit
        else:
            from neuronkit.implant import fit
        return fit(x, z, power, rate, read, initial, accepted, quiet, **settings)

    @staticmethod
    def internal(states, weight, accepted, margin, *, transport, **settings):
        """Solve internal edits through a per-example downstream response."""
        if "." in (__package__ or ""):
            from ..neuronkit.active_rank import repair
        else:
            from neuronkit.active_rank import repair
        return repair(states, weight, accepted, margin, transport=transport, **settings)

    @staticmethod
    def merge(layer, states, candidates, accepted, **options):
        """Choose multiple compatible output edits from a shared parent."""
        if "." in (__package__ or ""):
            from ..neuronkit.merge import propose
        else:
            from neuronkit.merge import propose
        return propose(layer, states, candidates, accepted, **options)

    @staticmethod
    def strengths(layer, states, proposed, accepted, **options):
        """Inspect all blend intervals before staging a readout edit. No write."""
        if "." in (__package__ or ""):
            from ..neuronkit.strength import predict
        else:
            from neuronkit.strength import predict
        return predict(layer, states, proposed, accepted, **options)

    @staticmethod
    def branches(layer, rows, *, stops, **options):
        """Record a real greedy path to forecast its first changed decision."""
        if "." in (__package__ or ""):
            from ..neuronkit.branches import capture
        else:
            from neuronkit.branches import capture
        return capture(layer, rows, stops=stops, **options)

    @staticmethod
    def scheduled(observers, **options):
        """Check every protected win across repeated batch sizes and orderings."""
        return ScheduleChain(observers, **options)

    def journal(self, model, directory, *, identity, resume=False, **options):
        """Bind to sparse per-parameter trials and reversible checkpoints."""
        if "." in (__package__ or ""):
            from ..neuronkit.ledger import Ledger
        else:
            from neuronkit.ledger import Ledger
        need(type(resume) is bool, "resume must be boolean")
        opener = Ledger.open if resume else Ledger.create
        return opener(model, directory, identity=identity, **options).guarded(self)

    def __init__(
        self,
        observe,
        *,
        references=(),
        directory=None,
        require_gain=True,
        repeat_check=True,
    ):
        need(
            callable(observe) and type(require_gain) is bool and type(repeat_check) is bool,
            "invalid observer or trial settings",
        )
        self.observe = observe
        self.references = [list(checked(rows).values()) for rows in references]
        self.require_gain = require_gain
        self.repeat_check = repeat_check
        self.directory = None if directory is None else Path(directory)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=False)
        self.events = []
        self.repetitions = []

    def _repeat(self, rows, model):
        second = list(checked(self.observe(model)).values())
        return dict(rewrites=repeat(rows, second), rows=second)

    def baseline(self, model):
        rows = list(checked(self.observe(model)).values())
        for ref in self.references:
            compatible_rows(rows, ref)
        if self.repeat_check:
            self.repetitions.append(self._repeat(rows, model))
        return rows

    def assess(self, model, parent, label, *, limits=True, identity=None):
        need(
            type(limits) is bool and type(label) is str and label.strip(), "invalid limits or label"
        )
        rows = list(checked(self.observe(model)).values())
        verdict = decision(parent, rows, self.references, self.require_gain)
        replay = self._repeat(rows, model) if self.repeat_check else None
        verdict.update(
            label=label,
            limits=bool(limits),
            accepted=bool(limits) and verdict["eligible"],
        )
        nodes = [
            dict(name="parent", parent=None, rows=parent),
            dict(name="proposed", parent="parent", rows=rows),
        ]
        result = dict(
            identity=identity,
            verdict=verdict,
            checkpoints=nodes,
            trace=trace(nodes),
            references=self.references,
            replay=replay,
            baseline_replay=self.repetitions[-1]
            if self.repeat_check and self.repetitions
            else None,
        )
        if self.directory is not None:
            verdict["record"] = str(len(self.events)).zfill(6) + ".json"
            immutable(self.directory / verdict["record"], result)
        self.events.append(copy.deepcopy(verdict))
        return verdict


def trace_tree(tree, observer=None, *, destination=None):
    """Re-evaluate every branch on the same new questions and restore HEAD even on failure."""
    chain = observer or tree.chain
    need(chain is not None, "missing observer")
    if __package__:
        from .wsp_surgery import _evaluation
    else:
        from wsp_surgery import _evaluation
    head = tree.head_id
    # Refuse to overwrite a user's unrecorded changes.
    tree.verify_current()
    nodes = []
    replays = {}
    try:
        with _evaluation(tree.model):
            for cid in sorted(tree.commits, key=lambda key: len(tree._lineage(key))):
                tree.checkout(cid)
                commit = tree.commits[cid]
                rows = chain.baseline(tree.model)
                tree.verify_current()
                nodes.append(dict(name=cid, parent=commit.parent_id, rows=rows, label=commit.label))
                if getattr(chain, "repeat_check", False):
                    replays[cid] = chain.repetitions[-1]
    finally:
        tree.checkout(head)
    if isinstance(chain, ScheduleChain):
        from .wsp_schedules import trace_schedules

        records = trace_schedules(nodes, protected=chain.references)
    else:
        records = trace(nodes)
    result = dict(head=head, checkpoints=nodes, replays=replays, trace=records)
    result = json.loads(json.dumps(result, allow_nan=False))
    if destination is not None:
        immutable(destination, result)
    return result


def with_tokens(row, item, tokenizer, context, rubric):
    return dict(
        row,
        prompt=item["prompt"],
        expected=item["expected"],
        context=context,
        rubric=digest([rubric, item]),
        tokenizer=tokenizer,
    )


def hf_observer(
    tokenizer,
    cases,
    *,
    tokenizer_id,
    context,
    grade,
    grade_id,
    max_new_tokens=48,
    reset=None,
    token_scores=False,
):
    """A greedy complete-answer observer. No generated code is executed. reset must clear external adaptive state."""
    import torch

    cases = copy.deepcopy(list(cases))
    need(
        bool(cases)
        and len({c["id"] for c in cases}) == len(cases)
        and type(max_new_tokens) is int
        and max_new_tokens > 0,
        "case count or budget",
    )

    @torch.inference_mode()
    def observe(model):
        config = model.generation_config
        need(
            getattr(config, "forced_bos_token_id", None) is None
            and getattr(config, "forced_eos_token_id", None) is None
            and not getattr(config, "forced_decoder_ids", None)
            and not getattr(config, "force_words_ids", None),
            "forced decoding cannot establish a free-run result",
        )
        need(not getattr(model, "training", False), "put the observed model in eval mode")
        encoder = bool(getattr(model.config, "is_encoder_decoder", False))
        eos = getattr(config, "eos_token_id", None)
        if eos is None:
            eos = tokenizer.eos_token_id
        end_ids = eos if isinstance(eos, (tuple, list)) else [eos]
        need(end_ids and all(type(n) is int and n >= 0 for n in end_ids), "unknown EOS")
        results = []
        seen = set()
        for item in cases:
            if reset:
                reset(model)
            tokens = tokenizer(item["prompt"], return_tensors="pt")
            device = model.get_input_embeddings().weight.device
            batch = {
                k: v.to(device) for k, v in tokens.items() if k in ("input_ids", "attention_mask")
            }
            prompt = batch["input_ids"][0].tolist()
            need(tuple(prompt) not in seen, "duplicate tokenized prompt")
            seen.add(tuple(prompt))
            generated = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                return_dict_in_generate=token_scores,
                **({"output_scores": True} if token_scores else {}),
            )
            out = generated.sequences if token_scores else generated
            need(out.ndim == 2 and out.shape[0] == 1, "unexpected generated batch")
            seq = out[0].tolist()
            if not encoder:
                need(seq[: len(prompt)] == prompt, "changed input tokens")
                seq = seq[len(prompt) :]
            else:
                start = getattr(config, "decoder_start_token_id", None)
                if start is None:
                    start = getattr(model.config, "decoder_start_token_id", None)
                if start is None:
                    start = getattr(config, "bos_token_id", None)
                need(seq and type(start) is int and seq[0] == start, "unverified decoder prefix")
                seq = seq[1:]
            need(
                0 < len(seq) <= max_new_tokens and not set(end_ids).intersection(seq[:-1]),
                "missing, extended or post-stop output",
            )
            stop = "stop" if seq and seq[-1] in end_ids else "length"
            ans = tokenizer.decode(seq, skip_special_tokens=True).strip()
            mark = grade(item, ans) if stop == "stop" else None
            extra = {}
            if isinstance(mark, dict) and "checks" in mark:
                extra["checks"] = mark["checks"]
                mark = mark["ok"]
            elif stop != "stop" and item.get("kind") == "function" and item.get("examples"):
                extra["checks"] = [None] * len(item["examples"])
            r = dict(
                id=item["id"],
                prompt_ids=prompt,
                ids=seq,
                answer=ans,
                stop=stop,
                ok=mark,
                free=True,
                **extra,
            )
            if hasattr(tokenizer, "convert_ids_to_tokens"):
                r["pieces"] = [str(piece) for piece in tokenizer.convert_ids_to_tokens(seq)]
            if token_scores:
                scores = generated.scores
                need(0 < len(scores) <= len(seq), "no decision scores")
                need(len(scores) == len(seq), "unmatched decision scores")
                r["scores"] = []
                for pos, (tok, z) in enumerate(zip(seq, scores)):
                    need(
                        z.ndim == 2 and z.shape[0] == 1 and z.shape[1] >= 2,
                        "score shape",
                    )
                    logits, index = z[0].float().topk(2)
                    need(
                        bool(torch.isfinite(logits).all())
                        and float(z[0, tok].float()) == float(logits[0]),
                        "forced or invalid decision",
                    )
                    runner = next(int(x) for x in index.tolist() if x != tok)
                    r["scores"].append(
                        dict(
                            k=pos,
                            preferred=tok,
                            second=runner,
                            emitted=tok,
                            logits=logits.tolist(),
                        )
                    )
            results.append(
                with_tokens(
                    r,
                    item,
                    tokenizer_id,
                    digest(
                        [
                            context,
                            max_new_tokens,
                            "greedy",
                            encoder,
                            sorted(end_ids),
                            {
                                name: getattr(config, name, None)
                                for name in (
                                    "repetition_penalty",
                                    "no_repeat_ngram_size",
                                    "suppress_tokens",
                                    "begin_suppress_tokens",
                                    "min_length",
                                    "min_new_tokens",
                                    "bad_words_ids",
                                    "decoder_start_token_id",
                                )
                            },
                        ]
                    ),
                    grade_id,
                )
            )
        return results

    return observe


def dispatch(model=None, argv=None):
    """Handle explicit --chain commands in any launcher. Other arguments pass through.

    A host can supply its checkpoint filename as model for compare. Supplying
    argv explicitly returns the result without writing to stdout or exiting.
    Use --chain verify --file evidence.json for model-free replay.
    """
    import sys
    import argparse
    selected=sys.argv[1:] if argv is None else list(argv)
    if selected[:1]!=["--chain"]:return None
    from workshop_core.chain import commands,execute
    from workshop_core.common import pretty
    parser=argparse.ArgumentParser(prog="workshop --chain",allow_abbrev=False)
    commands(parser,model=model)
    args=parser.parse_args(selected[1:])
    if argv is not None:return execute(args)
    from workshop_core.progress import terminal
    with terminal():
        result=execute(args)
    print(pretty(result),end="")
    raise SystemExit(0)
