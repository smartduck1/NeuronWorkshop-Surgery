"""Answer-aware transactions for PyTorch surgery and native Strata profiles."""

import copy, hashlib, json, os, tempfile
from pathlib import Path

try:
    from .lab189_chain.wsp_chaintrace import (
        compare,
        trace as _trace,
        digest,
        validate,
        need,
    )
except ImportError:
    try:
        from lab189_chain.wsp_chaintrace import (
            compare,
            trace as _trace,
            digest,
            validate,
            need,
        )
    except ImportError:
        from wsp_chaintrace import compare, trace as _trace, digest, validate, need


def immutable(path, data):
    path = Path(path)
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=1
    ).encode()
    path.parent.mkdir(exist_ok=True, parents=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
    return hashlib.sha256(raw).hexdigest()


def checked(rows):
    rows = copy.deepcopy(list(rows))
    need(len(rows) > 0, "no graded rows")
    for r in rows:
        validate(r)
        need(
            bool(r.get("ids"))
            and r.get("layer") is None
            and r.get("forced") in (None, False)
            and r.get("force", [-1])[0] == -1
            and r.get("requested", r.get("limit")) == r.get("limit")
            and not r.get("diagnostic", False),
            "non-free evaluation",
        )
        if "pieces" in r:
            need(isinstance(r["pieces"], list), "invalid pieces")
        if "checks" in r:
            bits = r["checks"]
            need(
                isinstance(bits, list)
                and bits
                and all(v is None or type(v) is bool for v in bits),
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
        for i, bit in enumerate(r.get("checks", [])):
            before = [ref[k]["checks"][i] for ref in refs]
            if True in before and bit is False:
                lost.setdefault(k, []).append(i)
            if all(y is False for y in before) and bit is True:
                won.setdefault(k, []).append(i)
    return lost, won


def trace(nodes):
    """Follow individual input outcomes along each branch, including within partially correct functions."""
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
            for pos, bit in enumerate(r.get("checks", [])):
                idx = k, pos
                if bit is True:
                    if idx in active:
                        restored.append(active.pop(idx))
                    known[idx] = node["name"]
                elif bit is False and idx in known and idx not in active:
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
    first = compare(a, b)["first"]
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
        watch=bool(
            a["ok"] and b["ok"] and hardest["after"] <= 0.10 and hardest["drop"] >= 0.05
        ),
    )


def decision(parent, proposal, protected=(), require_gain=True):
    """Every earlier success must survive. Unknown, incomplete, or incomparable evidence blocks promotion."""
    a, b = checked(parent), checked(proposal)
    refs = [a] + [checked(x) for x in protected]
    need(all(r.keys() == b.keys() for r in refs), "different case panels")
    changes = [compare(a[k], b[k]) for k in sorted(a)]
    for ref in refs[1:]:
        for k, v in b.items():
            compare(ref[k], v)
    wanted = {k for k in b if any(r[k]["ok"] is True for r in refs)}
    gains = sorted(
        k
        for k in b
        if a[k]["ok"] is False and a[k]["stop"] == "stop" and b[k]["ok"] is True
    )
    input_losses, input_gains = _input_moves(refs, b)
    dropped = sorted(k for k in wanted if b[k]["ok"] is not True)
    pending = sorted(
        k
        for k in b
        if any(r[k]["ok"] is None or r[k]["stop"] != "stop" for r in refs + [b])
    )
    near = {k: z for k in a if (z := prefix_leads(a[k], b[k])) and z["watch"]}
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
        z = compare(a[k], b[k])
        _check_shape(a[k], b[k])
        if z["state"] == "equal":
            continue
        need(
            allow_equivalent
            and z["rewritten"]
            and a[k]["stop"] == b[k]["stop"] == "stop",
            "unstable repetition " + k,
        )
        alternate.append(k)
    return sorted(alternate)


def paired(parent, proposal, protected=(), *, require_gain=True):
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
        compare(a[key], b[key])
        _check_shape(a[key], b[key])


class LiveChain:
    """Bind an isolated deterministic evaluation to a live edit. The caller owns the model exclusively."""

    @staticmethod
    def _frontier_api():
        """Use the isolated Workshop build only on explicit request."""
        if __package__:
            from .lab207_frontier.NeuronWorkshop.wsp_tools.wsp_live_surgery import LiveChain
        else:
            from lab207_frontier.NeuronWorkshop.wsp_tools.wsp_live_surgery import LiveChain
        return LiveChain

    @staticmethod
    def trace_conditions(previous, proposed, target, **settings):
        """Match consistent gains and losses across conditions and batch shapes."""
        return LiveChain._frontier_api().trace_conditions(previous, proposed, target, **settings)

    @staticmethod
    def repair_clock(weight, bias, states, labels, **settings):
        """Adjust the original phase and time projection against recorded events."""
        return LiveChain._frontier_api().repair_clock(weight, bias, states, labels, **settings)

    @staticmethod
    def choose_columns(case, **settings):
        """Try interacting readout columns and verify independent mixed assignments."""
        return LiveChain._frontier_api().choose_columns(case, **settings)

    @staticmethod
    def compare_strength(earlier, later, last, **settings):
        """Separate amplitude changes from channel switches and downstream state changes."""
        return LiveChain._frontier_api().compare_strength(earlier, later, last, **settings)

    @staticmethod
    def swap_strength(probe, reference, donor, mask, **settings):
        """Run a matched continuous strength intervention across full or chunked input."""
        return LiveChain._frontier_api().swap_strength(probe, reference, donor, mask, **settings)

    @staticmethod
    def check_levels(bank, **settings):
        """Track latent activity that wakes after stored scaling and rounding."""
        return LiveChain._frontier_api().check_levels(bank, **settings)

    @staticmethod
    def static_gain(coefficients, **settings):
        """Build a fixed, positive per-unit gain after each stored activation."""
        return LiveChain._frontier_api().static_gain(coefficients, **settings)

    @staticmethod
    def maximize_floor(schedule, scores, eligible, **settings):
        """Protect hard requirements and lift the weakest measured score."""
        return LiveChain._frontier_api().maximize_floor(schedule, scores, eligible, **settings)

    @staticmethod
    def active_scope(*signals, **settings):
        """Find possible dependencies across all supplied activation levels."""
        return LiveChain._frontier_api().active_scope(*signals, **settings)

    @staticmethod
    def plan_scopes(dependencies, levels, **settings):
        """Compile shared trials under explicit dependency assumptions."""
        return LiveChain._frontier_api().plan_scopes(dependencies, levels, **settings)

    @staticmethod
    def solve_scopes(schedule, reward, **settings):
        """Optimize joint discrete edits after checking the response table."""
        return LiveChain._frontier_api().solve_scopes(schedule, reward, **settings)

    @staticmethod
    def label_families(targets, surfaces, **settings):
        """Distinguish verified spellings from different category names."""
        return LiveChain._frontier_api().label_families(targets, surfaces, **settings)

    @staticmethod
    def joint_gradients(projection, execute, score, **settings):
        """Check the partial derivatives of appended readout weights."""
        return LiveChain._frontier_api().joint_gradients(projection, execute, score, **settings)

    @staticmethod
    def anchored_frame(matrix, index, **settings):
        """Allow selected columns to move while holding the rest fixed."""
        return LiveChain._frontier_api().anchored_frame(matrix, index, **settings)

    @staticmethod
    def repair_rotation(matrix, index, output, source, lower, **settings):
        """Solve margin constraints in the tangent plane and check stored rotations."""
        return LiveChain._frontier_api().repair_rotation(matrix, index, output, source, lower, **settings)

    @staticmethod
    def event_surface(clock, phase, labels, group, clocks, leads, **settings):
        """Choose clock and phase thresholds for complete trials."""
        return LiveChain._frontier_api().event_surface(clock, phase, labels, group, clocks, leads, **settings)

    @staticmethod
    def event_index(clock, phase, labels, group, clocks, leads, **settings):
        """Compile trial boundaries and change protection priorities."""
        return LiveChain._frontier_api().event_index(clock, phase, labels, group, clocks, leads, **settings)

    @staticmethod
    def confirm_event(weight, bias, bands, agreement, **settings):
        """Let phase confidence supplement timing within a cap."""
        return LiveChain._frontier_api().confirm_event(weight, bias, bands, agreement, **settings)

    @staticmethod
    def shape_clock(clock, phase, parameters, **settings):
        """Build confidence-adjusted event scores."""
        return LiveChain._frontier_api().shape_clock(clock, phase, parameters, **settings)

    @staticmethod
    def bind_contacts(weight, bias, bands, agreement, **settings):
        """Share one projection across multiple firing regions."""
        return LiveChain._frontier_api().bind_contacts(weight, bias, bands, agreement, **settings)

    @staticmethod
    def recover_events(clock, phase, labels, group, prior, agreement, clocks, leads, **settings):
        """Restore missed temporal events under prior successes."""
        return LiveChain._frontier_api().recover_events(clock, phase, labels, group, prior, agreement, clocks, leads, **settings)

    @staticmethod
    def align_visits(order, visits, **settings):
        """Match saved batches to original example indices."""
        return LiveChain._frontier_api().align_visits(order, visits, **settings)

    @staticmethod
    def timed_read(weight, bias, bands, **settings):
        """Run a learned phase reader on decoder activations."""
        return LiveChain._frontier_api().timed_read(weight, bias, bands, **settings)

    @staticmethod
    def learn_timing(x, labels, **settings):
        """Fit event and phase projections without location labels."""
        return LiveChain._frontier_api().learn_timing(x, labels, **settings)

    @staticmethod
    def phase_content(x, phase, **settings):
        """Learn a categorical projection on active events."""
        return LiveChain._frontier_api().phase_content(x, phase, **settings)

    @staticmethod
    def phase_intervals(signal, phase, labels, group, **settings):
        """Compile exact trial thresholds with phase and timing constraints."""
        return LiveChain._frontier_api().phase_intervals(signal, phase, labels, group, **settings)

    @staticmethod
    def inspect_channels(layer, **settings):
        """Check stored edges and compare a previous neuron bank."""
        return LiveChain._frontier_api().inspect_channels(layer, **settings)

    @staticmethod
    def channel_activity(**settings):
        """Observe per-channel signs, silence and nonfinite values."""
        return LiveChain._frontier_api().channel_activity(**settings)

    @staticmethod
    def channel_merge(old, **settings):
        """Monitor both branches during physical extension."""
        return LiveChain._frontier_api().channel_merge(old, **settings)

    @staticmethod
    def concordance(**settings):
        """Limit angular deflection from an added write."""
        return LiveChain._frontier_api().concordance(**settings)

    @staticmethod
    def append_channels(block, parts, merge, **settings):
        """Temporarily extend an MLP, verifying retained neurons."""
        return LiveChain._frontier_api().append_channels(block, parts, merge, **settings)

    @staticmethod
    def shared_gain(old, **settings):
        """Balance angular gain and old activity with an explicit retention floor."""
        return LiveChain._frontier_api().shared_gain(old, **settings)

    @staticmethod
    def measure_writes(earlier, incoming, **settings):
        """Measure alignment and constraints for two simultaneous writes."""
        return LiveChain._frontier_api().measure_writes(earlier, incoming, **settings)

    @staticmethod
    def search_gain(pair, band, tangent, support, **settings):
        """Find feasible strengths for opposing writes across a grid."""
        return LiveChain._frontier_api().search_gain(pair, band, tangent, support, **settings)

    @staticmethod
    def separate_banks(earlier, incoming, minimum, **settings):
        """Separate overlapping readouts while bounding within-bank distortion."""
        return LiveChain._frontier_api().separate_banks(earlier, incoming, minimum, **settings)

    @staticmethod
    def cross_gram(earlier, incoming, **settings):
        """Control overlap between two matrix subspaces."""
        return LiveChain._frontier_api().cross_gram(earlier, incoming, **settings)

    @staticmethod
    def required_alignment(ratio, earlier_tangent, incoming_tangent, **settings):
        """Derive the lowest alignment for an allowed gain interval."""
        return LiveChain._frontier_api().required_alignment(ratio, earlier_tangent, incoming_tangent, **settings)

    @staticmethod
    def angular_conditions(design, old, new, earlier_tangent, incoming_tangent, **settings):
        """Inspect which signals can satisfy both angle bounds."""
        return LiveChain._frontier_api().angular_conditions(design, old, new, earlier_tangent, incoming_tangent, **settings)

    @staticmethod
    def angular_guard(design, old, new, targets, **settings):
        """Try changing subspace overlap under measured constraints."""
        return LiveChain._frontier_api().angular_guard(design, old, new, targets, **settings)

    @staticmethod
    def capture_merge(block, context, **settings):
        """Record the MLP cut for a bounded suffix replay."""
        return LiveChain._frontier_api().capture_merge(block, context, **settings)

    @staticmethod
    def explain_conflict(schedule, passed, **settings):
        """Find a minimal conflict and replay every one-case omission."""
        return LiveChain._frontier_api().explain_conflict(schedule, passed, **settings)

    @staticmethod
    def inspect_checkpoint(source, **settings):
        """Compare stored gated rows and their incoming and outgoing connections on CPU."""
        return LiveChain._frontier_api().inspect_checkpoint(source, **settings)

    @staticmethod
    def record_graph(model, **settings):
        """Record the forward path, local hooks and module identities before temporary edits."""
        return LiveChain._frontier_api().record_graph(model, **settings)

    @staticmethod
    def run_stages(campaign, steps, **settings):
        """Admit recoverable stages while leaving a time reserve at stage boundaries."""
        return LiveChain._frontier_api().run_stages(campaign, steps, **settings)

    @staticmethod
    def verify_cues(inputs, roles, **settings):
        """Verify that only one source changed on each controlled input edge."""
        return LiveChain._frontier_api().verify_cues(inputs, roles, **settings)

    @staticmethod
    def check_both(answers, labels, **settings):
        """Separate switching with both cues from switching to a wrong answer."""
        return LiveChain._frontier_api().check_both(answers, labels, **settings)

    @staticmethod
    def compare_switches(previous, proposed, **settings):
        """Compare correct or conflicting responses across crossed repeats."""
        return LiveChain._frontier_api().compare_switches(previous, proposed, **settings)

    @staticmethod
    def plan_relay_swap(signal, stratum, **settings):
        """Pair signal exchanges with same-category controls, without target labels."""
        return LiveChain._frontier_api().plan_relay_swap(signal, stratum, **settings)

    @staticmethod
    def audit_relay(target, early, late, answer, **settings):
        """Trace eight combinations of early, late and final correctness."""
        return LiveChain._frontier_api().audit_relay(target, early, late, answer, **settings)

    @staticmethod
    def score_relay_swap(signal, stratum, partners, original, self_copy, sham, cross, **settings):
        """Test donor tracking against self-copy and same-category controls."""
        return LiveChain._frontier_api().score_relay_swap(signal, stratum, partners, original, self_copy, sham, cross, **settings)

    @staticmethod
    def swap_relay(module, columns, positions, **settings):
        """Intervene on native and direct paths separately at one recorded visit."""
        return LiveChain._frontier_api().swap_relay(module, columns, positions, **settings)

    @staticmethod
    def check_response_contracts(rows, earlier, later, **settings):
        """Score changes against explicit output requests, retaining unresolved responses."""
        return LiveChain._frontier_api().check_response_contracts(rows, earlier, later, **settings)

    @staticmethod
    def fit_deference(states, compatible, protected, **settings):
        """Limit an existing permission from observed compatibility while protecting measured states."""
        return LiveChain._frontier_api().fit_deference(states, compatible, protected, **settings)

    @staticmethod
    def sweep_boundary(sites, run, ids, row, home, away, **settings):
        """Measure one direction of a recurrent hidden-prefix intervention, with self controls."""
        return LiveChain._frontier_api().sweep_boundary(sites, run, ids, row, home, away, **settings)

    @staticmethod
    def pair_boundaries(before, after, **settings):
        """Match two opposed boundary sweeps and compare both choices and margins."""
        return LiveChain._frontier_api().pair_boundaries(before, after, **settings)

    @staticmethod
    def fit_veto(positive, negative, groups, protected, **settings):
        """Fit paired inhibitory directions that preserve the specified hidden states."""
        return LiveChain._frontier_api().fit_veto(positive, negative, groups, protected, **settings)

    @staticmethod
    def compare_runs(baseline, candidate, **settings):
        """Compare graded answers under reordered and repeated generation."""
        return LiveChain._frontier_api().compare_runs(baseline, candidate, **settings)

    @staticmethod
    def reinforce_energy(gain, live, quiet, **settings):
        """Cover blind directions of an energy detector and verify its stored spectral floor."""
        return LiveChain._frontier_api().reinforce_energy(gain, live, quiet, **settings)

    @staticmethod
    def connect_recurrent(root, source, slots, schedule, gain, **settings):
        """Apply one learned gain in a verified order across repeated visits."""
        return LiveChain._frontier_api().connect_recurrent(root, source, slots, schedule, gain, **settings)

    @staticmethod
    def rotate_basis(weight, direction, travel, **settings):
        """Move along a rotation while preserving column geometry."""
        return LiveChain._frontier_api().rotate_basis(weight, direction, travel, **settings)

    @staticmethod
    def stable_response(site, execute, score, **settings):
        """Compare factored gradients at several scales before ranking edits."""
        return LiveChain._frontier_api().stable_response(site, execute, score, **settings)

    @staticmethod
    def check_scales(y, raw, scales, rtol, atol, **settings):
        """Check sensitivity to scaling and report usable rows."""
        return LiveChain._frontier_api().check_scales(y, raw, scales, rtol, atol, **settings)

    @staticmethod
    def cell_search(weight, output, source, slack, **settings):
        """Search single parameter interventions from factored gradients."""
        return LiveChain._frontier_api().cell_search(weight, output, source, slack, **settings)

    @staticmethod
    def cell_index(finder, **settings):
        """Index reusable bounds for repeated single parameter searches."""
        return LiveChain._frontier_api().cell_index(finder, **settings)

    @staticmethod
    def cell_window(index, targets, radius, **settings):
        """Compile an ordered set of target edits and their bounds."""
        return LiveChain._frontier_api().cell_window(index, targets, radius, **settings)

    @staticmethod
    def gradient_identity(configuration, *inputs, **settings):
        """Bind factors to the input data and run configuration."""
        return LiveChain._frontier_api().gradient_identity(configuration, *inputs, **settings)

    @staticmethod
    def save_gradients(ledger, name, factors, slack, **settings):
        """Persist factors and guards for the current ledger revision."""
        return LiveChain._frontier_api().save_gradients(ledger, name, factors, slack, **settings)

    @staticmethod
    def restore_gradients(ledger, key, **settings):
        """Reopen a factored archive only in a matching context."""
        return LiveChain._frontier_api().restore_gradients(ledger, key, **settings)

    @staticmethod
    def recover_patch(ledger, key, **settings):
        """Recover a ranked edit from a verified archive."""
        return LiveChain._frontier_api().recover_patch(ledger, key, **settings)

    @staticmethod
    def motion_book(conditions, note, **settings):
        """Assemble a local gallery of motion experiments and ablations."""
        return LiveChain._frontier_api().motion_book(conditions, note, **settings)

    @staticmethod
    def storage_receipt(sent, received, **settings):
        """Locate rounding, endpoint and transport differences in a packet."""
        return LiveChain._frontier_api().storage_receipt(sent, received, **settings)

    @staticmethod
    def mix_table(original, final, base, prediction, measured, **settings):
        """Build a linear search table with guard and disagreement costs."""
        return LiveChain._frontier_api().mix_table(original, final, base, prediction, measured, **settings)

    @staticmethod
    def solve_mix(table, values, **settings):
        """Select feasible strengths on a discrete grid and report search limits."""
        return LiveChain._frontier_api().solve_mix(table, values, **settings)

    @staticmethod
    def joint_cells(bank, choices, targets, **settings):
        """Choose cells together subject to cost, connectivity and retention limits."""
        return LiveChain._frontier_api().joint_cells(bank, choices, targets, **settings)

    @staticmethod
    def observe_logits(ids, logits, labels, **settings):
        """Capture the best allowed token and strongest rival by example."""
        return LiveChain._frontier_api().observe_logits(ids, logits, labels, **settings)

    @staticmethod
    def trace_margins(previous, current, **settings):
        """Separate true changes, alternate credit, rival shifts and prediction error."""
        return LiveChain._frontier_api().trace_margins(previous, current, **settings)

    @staticmethod
    def time_grid(photos, **settings):
        """Build matched trials for past, present and predicted location."""
        return LiveChain._frontier_api().time_grid(photos, **settings)

    @staticmethod
    def separate_motion(first, second, **settings):
        """Separate local movement and appearance from background change."""
        return LiveChain._frontier_api().separate_motion(first, second, **settings)

    @staticmethod
    def confirm_motion(bank, reader, witness, **settings):
        """Check candidate motion using a second learned view."""
        return LiveChain._frontier_api().confirm_motion(bank, reader, witness, **settings)

    @staticmethod
    def transport_target(current, direction, goal, **settings):
        """Measure target movement along each proposed direction."""
        return LiveChain._frontier_api().transport_target(current, direction, goal, **settings)

    @staticmethod
    def transport_floor(measurements, groups, **settings):
        """Estimate a conservative lower displacement across groups."""
        return LiveChain._frontier_api().transport_floor(measurements, groups, **settings)

    @staticmethod
    def local_focus(metrics, **settings):
        """Measure local agreement between two sensory states."""
        return LiveChain._frontier_api().local_focus(metrics, **settings)

    @staticmethod
    def joint_focus(metrics, **settings):
        """Combine local and global motion evidence."""
        return LiveChain._frontier_api().joint_focus(metrics, **settings)

    @staticmethod
    def time_bank(**settings):
        """Keep observed and predicted sensory states in causal order."""
        return LiveChain._frontier_api().time_bank(**settings)

    @staticmethod
    def time_selector(weight, bias, bands, **settings):
        """Select a temporal view from an internal activation."""
        return LiveChain._frontier_api().time_selector(weight, bias, bands, **settings)

    @staticmethod
    def time_recall(selector, **settings):
        """Read a temporal view using existing sensory projections."""
        return LiveChain._frontier_api().time_recall(selector, **settings)

    @staticmethod
    def time_path(root, sensor, control, source, unit, **settings):
        """Bind a causal memory to a recurrent visit and remove it on exit."""
        return LiveChain._frontier_api().time_path(root, sensor, control, source, unit, **settings)

    @staticmethod
    def sequence_fork(cell, channels, **settings):
        """Keep a tentative sensory state and its continued alternative."""
        return LiveChain._frontier_api().sequence_fork(cell, channels, **settings)

    @staticmethod
    def feedback_unit(sensor, judge, tentative, **settings):
        """Review a sensory event at a later layer using tied weights."""
        return LiveChain._frontier_api().feedback_unit(sensor, judge, tentative, **settings)

    @staticmethod
    def feedback_tap(source, **settings):
        """Expose a physical source for a later neural correction."""
        return LiveChain._frontier_api().feedback_tap(source, **settings)

    @staticmethod
    def feedback_path(root, sensor, source, control, unit, **settings):
        """Mount one temporary revision edge. Supply a cache binding."""
        return LiveChain._frontier_api().feedback_path(root, sensor, source, control, unit, **settings)

    @staticmethod
    def match_worlds(original, swapped, peer, **settings):
        """Compare an intervention with its independent natural partner."""
        return LiveChain._frontier_api().match_worlds(original, swapped, peer, **settings)

    @staticmethod
    def verify_path(original, swapped, blocked, both, **settings):
        """Check a paired intervention against copy and severed controls."""
        return LiveChain._frontier_api().verify_path(original, swapped, blocked, both, **settings)

    @staticmethod
    def union_fit(signals, desired, scale, **settings):
        """Find a small union of two-signal activation regions."""
        return LiveChain._frontier_api().union_fit(signals, desired, scale, **settings)

    @staticmethod
    def region_cell(bands, **settings):
        """Create a cooperative activation with the calibrated corner regions."""
        return LiveChain._frontier_api().region_cell(bands, **settings)

    @staticmethod
    def environment_fit(x, y, factors, **settings):
        """Bound activation separation under additive uncertainty."""
        return LiveChain._frontier_api().environment_fit(x, y, factors, **settings)

    @staticmethod
    def split_environment(x, y, factors, **settings):
        """Fit the same perturbation family via small marginal supports."""
        return LiveChain._frontier_api().split_environment(x, y, factors, **settings)

    @staticmethod
    def verify_environment(x, y, factors, result, **settings):
        """Rebuild primal and dual bounds on the original measurements."""
        return LiveChain._frontier_api().verify_environment(x, y, factors, result, **settings)

    @staticmethod
    def exposure(x, y, factors, directions, **settings):
        """Test proposed directions over all additive perturbation choices."""
        return LiveChain._frontier_api().exposure(x, y, factors, directions, **settings)

    @staticmethod
    def blend_path(scores, mask, effects, **settings):
        """Compare two proposals across a continuous blend interval."""
        return LiveChain._frontier_api().blend_path(scores, mask, effects, **settings)

    @staticmethod
    def blend_index(path, **settings):
        """Trim dominated affine scores for repeated discrete blend searches."""
        return LiveChain._frontier_api().blend_index(path, **settings)

    @staticmethod
    def storage_gate(positive, negative, sensitivity, **settings):
        """Find conjunctive directions sharing thresholds across storage formats."""
        return LiveChain._frontier_api().storage_gate(positive, negative, sensitivity, **settings)

    @staticmethod
    def motion_guess(bank, **settings):
        """Infer a movement and transport the observed temporal difference."""
        return LiveChain._frontier_api().motion_guess(bank, **settings)

    @staticmethod
    def verify_motion(bank, **settings):
        """Check forward and reverse agreement before extrapolation."""
        return LiveChain._frontier_api().verify_motion(bank, **settings)

    @staticmethod
    def motion_invariants(bank, **settings):
        """Compile conserved features of approximately periodic maps."""
        return LiveChain._frontier_api().motion_invariants(bank, **settings)

    @staticmethod
    def appearance_basis(states, differences, **settings):
        """Calibrate two channel metrics from matched subjects."""
        return LiveChain._frontier_api().appearance_basis(states, differences, **settings)

    @staticmethod
    def appearance_fit(representation, features, positive, **settings):
        """Fit a learned appearance veto on paired substitutions."""
        return LiveChain._frontier_api().appearance_fit(representation, features, positive, **settings)

    @staticmethod
    def appearance_laws(metrics, projection, **settings):
        """Add invariant diagnostics to an appearance representation."""
        return LiveChain._frontier_api().appearance_laws(metrics, projection, **settings)

    @staticmethod
    def tracked_motion(bank, reader, **settings):
        """Require matched appearance and motion for a prediction."""
        return LiveChain._frontier_api().tracked_motion(bank, reader, **settings)

    @staticmethod
    def forecast_unit(mechanism, **settings):
        """Carry a prediction on consecutive camera embeddings."""
        return LiveChain._frontier_api().forecast_unit(mechanism, **settings)

    @staticmethod
    def forecast_path(root, sensor, unit, **settings):
        """Use a temporary forecasting connection with stream isolation."""
        return LiveChain._frontier_api().forecast_path(root, sensor, unit, **settings)

    @staticmethod
    def temporal_pairs(photos, velocity, **settings):
        """Make time-reversed pairs with an identical second observation."""
        return LiveChain._frontier_api().temporal_pairs(photos, velocity, **settings)

    @staticmethod
    def temporal_grid(photos, **settings):
        """Create four starts by four endpoints with static controls."""
        return LiveChain._frontier_api().temporal_grid(photos, **settings)

    @staticmethod
    def temporal_limits(series, prompt, **settings):
        """Measure exact single-observation answer ceilings on the supplied rows."""
        return LiveChain._frontier_api().temporal_limits(series, prompt, **settings)

    @staticmethod
    def temporal_score(series, answers, **settings):
        """Score crossed destinations and changed or preserved coordinates."""
        return LiveChain._frontier_api().temporal_score(series, answers, **settings)

    @staticmethod
    def capture_response(site, execute, score, **settings):
        """Record factored response derivatives on a single-use projection."""
        return LiveChain._frontier_api().capture_response(site, execute, score, **settings)

    @staticmethod
    def edit_factors(output, source, lower, **settings):
        """Fit matrix changes against score intervals with protected spans."""
        return LiveChain._frontier_api().edit_factors(output, source, lower, **settings)

    @staticmethod
    def link_echo(x, y, **settings):
        """Match centers from paired hidden writes. Check on unseen inputs."""
        return LiveChain._frontier_api().link_echo(x, y, **settings)

    @staticmethod
    def echo(root, source, receiver, unit, **settings):
        """Temporarily connect two live projections before native normalization."""
        return LiveChain._frontier_api().echo(root, source, receiver, unit, **settings)

    @staticmethod
    def flow_fit(previous, event, subsequent, **settings):
        """Recover repeated transformations from paired state transitions."""
        return LiveChain._frontier_api().flow_fit(previous, event, subsequent, **settings)

    @staticmethod
    def history_cell(read, keys, codes, operators, limits, **settings):
        """Create an affine recurrent cell driven by hidden feature events."""
        return LiveChain._frontier_api().history_cell(read, keys, codes, operators, limits, **settings)

    @staticmethod
    def receptor(projection, write, limits, **settings):
        """Blend a history into an active subspace and preserve its complement."""
        return LiveChain._frontier_api().receptor(projection, write, limits, **settings)

    @staticmethod
    def history_wire(root, observations, source, unit, targets, **settings):
        """Attach hidden memory with explicit cache ownership and cleanup."""
        return LiveChain._frontier_api().history_wire(root, observations, source, unit, targets, **settings)

    @staticmethod
    def projection_inverse(writes, down, **settings):
        """Decode isolated writes in their native feature coordinates."""
        return LiveChain._frontier_api().projection_inverse(writes, down, **settings)

    @staticmethod
    def match_channels(states, responses, **settings):
        """Fit only on observed signed responses for each receiver."""
        return LiveChain._frontier_api().match_channels(states, responses, **settings)

    @staticmethod
    def recall(directions, magnitude, limits, **settings):
        """Use a common state to drive an existing bank of gated neurons."""
        return LiveChain._frontier_api().recall(directions, magnitude, limits, **settings)

    @staticmethod
    def sustain(module, order, **settings):
        """Hold an intermediate across decoding to avoid donor retirement."""
        return LiveChain._frontier_api().sustain(module, order, **settings)

    @staticmethod
    def guard_path(on, off, groups, previous, **settings):
        """Sweep retention strength under omissions of entire contrast families."""
        return LiveChain._frontier_api().guard_path(on, off, groups, previous, **settings)

    @staticmethod
    def readout_span(weight, paths, **settings):
        """Restrict a vocabulary readout to the span of available writes."""
        return LiveChain._frontier_api().readout_span(weight, paths, **settings)

    @staticmethod
    def attainable(read, target, **settings):
        """Bound full-vocabulary margins with an active set of rivals."""
        return LiveChain._frontier_api().attainable(read, target, **settings)

    @staticmethod
    def equalize(x, goal, **settings):
        """Match a reference energy using tied SiLU gate and up neurons."""
        return LiveChain._frontier_api().equalize(x, goal, **settings)

    @staticmethod
    def stress_bank(source, target, **settings):
        """Test possible routing mistakes and alternative feature assignments."""
        return LiveChain._frontier_api().stress_bank(source, target, **settings)

    @staticmethod
    def review_chain(groups, outcomes, axis, truth, baseline, sites):
        """Require every item and intervention within each designated group."""
        return LiveChain._frontier_api().review_chain(groups, outcomes, axis, truth, baseline, sites)

    @staticmethod
    def alignment_band(original, proposed, **settings):
        """Derive tolerance for the old signal from compatible controls."""
        return LiveChain._frontier_api().alignment_band(original, proposed, **settings)

    @staticmethod
    def keep_aligned(receptor, bands, **settings):
        """Preserve compatible projected signals and repair other directions."""
        return LiveChain._frontier_api().keep_aligned(receptor, bands, **settings)

    @staticmethod
    def protect_scale(receiver, reference, bands, **settings):
        """Keep compatible native writes and couple the rest."""
        return LiveChain._frontier_api().protect_scale(receiver, reference, bands, **settings)

    @staticmethod
    def timing_gate(key, bands, limits, **settings):
        """Calibrate response timing on hidden activity and receiver strength."""
        return LiveChain._frontier_api().timing_gate(key, bands, limits, **settings)

    @staticmethod
    def timing_source(root, source, timer, **settings):
        """Bind timing to the observed stream within a single decoder call."""
        return LiveChain._frontier_api().timing_source(root, source, timer, **settings)

    @staticmethod
    def full_response(x, z, power, drive, rate, columns, **settings):
        """Evaluate the entire projected vocabulary competition for a candidate."""
        return LiveChain._frontier_api().full_response(x, z, power, drive, rate, columns, **settings)

    @staticmethod
    def competing_tokens(weight, states, accepted, **settings):
        """Find high scoring rivals beyond an existing shortlist."""
        return LiveChain._frontier_api().competing_tokens(weight, states, accepted, **settings)

    @staticmethod
    def separate_states(x, positive, **settings):
        """Bound the largest gap that a linear activation detector could achieve."""
        return LiveChain._frontier_api().separate_states(x, positive, **settings)

    @staticmethod
    def check_separation(x, positive, result, **settings):
        """Verify a stored direction and mixture directly against the data."""
        return LiveChain._frontier_api().check_separation(x, positive, result, **settings)

    @staticmethod
    def group_detectors(on, off, groups, **settings):
        """Fit several active groups against the same controls."""
        return LiveChain._frontier_api().group_detectors(on, off, groups, **settings)

    @staticmethod
    def select_detectors(active, **settings):
        """Cover required activations with a limited number of directions."""
        return LiveChain._frontier_api().select_detectors(active, **settings)

    @staticmethod
    def committee(weight, limits, **settings):
        """Read a union of independently calibrated signals."""
        return LiveChain._frontier_api().committee(weight, limits, **settings)

    @staticmethod
    def check_journey(states, centers, times, answers, expected, correct, **settings):
        """Compare pre-answer milestones with the final prediction."""
        return LiveChain._frontier_api().check_journey(states, centers, times, answers, expected, correct, **settings)

    @staticmethod
    def motion_fit(previous, event, subsequent, **settings):
        """Fit separable orthogonal latent motions from paired states."""
        return LiveChain._frontier_api().motion_fit(previous, event, subsequent, **settings)

    @staticmethod
    def contraction_fit(previous, event, subsequent, **settings):
        """Fit information-losing spatial changes under a norm bound."""
        return LiveChain._frontier_api().contraction_fit(previous, event, subsequent, **settings)

    @staticmethod
    def compress_sensor(frames, donor, features, **settings):
        """Learn an optical bottleneck in the span of actual donor kernels."""
        return LiveChain._frontier_api().compress_sensor(frames, donor, features, **settings)

    @staticmethod
    def remove_nuisance(background, rank, **settings):
        """Learn the background subspace without a labeled subject."""
        return LiveChain._frontier_api().remove_nuisance(background, rank, **settings)

    @staticmethod
    def contrast_fit(states, activity, **settings):
        """Match the spatial distribution of contrast to native neuron activity."""
        return LiveChain._frontier_api().contrast_fit(states, activity, **settings)

    @staticmethod
    def share_budget(tile, **settings):
        """Intervene in normalized channels before a shared L2 normalization."""
        return LiveChain._frontier_api().share_budget(tile, **settings)

    @staticmethod
    def deliver_signal(power, target, **settings):
        """Recover raw amplitudes for a bounded normalized write."""
        return LiveChain._frontier_api().deliver_signal(power, target, **settings)

    @staticmethod
    def conjunction_fit(x, desired, scale, **settings):
        """Check whether separate gate bounds can satisfy all controls."""
        return LiveChain._frontier_api().conjunction_fit(x, desired, scale, **settings)

    @staticmethod
    def refine_gate(weight, states, desired, other, band, **settings):
        """Repair one gate while respecting fixed evidence on other paths."""
        return LiveChain._frontier_api().refine_gate(weight, states, desired, other, band, **settings)

    @staticmethod
    def bind_events(keys, bands, actions, **settings):
        """Combine multiple activation moments into causal event magnitudes."""
        return LiveChain._frontier_api().bind_events(keys, bands, actions, **settings)

    @staticmethod
    def linked_vision(camera, motion, projection, detector, pilot, limits, **settings):
        """Drive a learned visual state from time-sensitive hidden activity."""
        return LiveChain._frontier_api().linked_vision(camera, motion, projection, detector, pilot, limits, **settings)

    @staticmethod
    def visual_cell(camera, motion, projection, keys, pilot, limits, **settings):
        """Connect sensory dynamics to gated neurons without answer labels."""
        return LiveChain._frontier_api().visual_cell(camera, motion, projection, keys, pilot, limits, **settings)

    @staticmethod
    def visual_path(root, first, controller, neurons, unit, **settings):
        """Temporarily wire an internal forecast into an isolated eval host."""
        return LiveChain._frontier_api().visual_path(root, first, controller, neurons, unit, **settings)

    @staticmethod
    def visual_schedule(enter, actions, **settings):
        """Save and replay only states that can change under fixed control."""
        return LiveChain._frontier_api().visual_schedule(enter, actions, **settings)

    @staticmethod
    def reach(read, target, **settings):
        """Bound the margin a linear output can achieve within a norm budget."""
        return LiveChain._frontier_api().reach(read, target, **settings)

    @staticmethod
    def redirect(read, target, states, margin, **settings):
        """Propose a stored column under rehearsal constraints. Check before use."""
        return LiveChain._frontier_api().redirect(read, target, states, margin, **settings)

    @staticmethod
    def transmission(x, z, power, features, rate, read, basis, **settings):
        """Build the compressed response of a normalized, widened MLP."""
        return LiveChain._frontier_api().transmission(x, z, power, features, rate, read, basis, **settings)

    @staticmethod
    def transmit(path, accepted, **settings):
        """Learn outgoing receptor columns for the recorded activation paths."""
        return LiveChain._frontier_api().transmit(path, accepted, **settings)

    @staticmethod
    def controller(on, off, groups, **settings):
        """Fit a matched hidden contrast with whole-family leave-outs."""
        return LiveChain._frontier_api().controller(on, off, groups, **settings)

    @staticmethod
    def circuit(source, **settings):
        """Create a route for a decoder, requiring an explicit binding identity."""
        return LiveChain._frontier_api().circuit(source, **settings)

    @staticmethod
    def conduit(root, source, receptor, route, **settings):
        """Temporarily connect neural activations through the supplied route."""
        return LiveChain._frontier_api().conduit(root, source, receptor, route, **settings)

    @staticmethod
    def counter(folder, **settings):
        """Rehearse a complete synthetic arithmetic transplant on CPU."""
        return LiveChain._frontier_api().counter(folder, **settings)

    @staticmethod
    def screen(grades, *protected, rubric):
        """Pack repeated trial outcomes for quick retention checks."""
        return LiveChain._frontier_api().screen(grades, *protected, rubric=rubric)

    @staticmethod
    def sparse(states, weight, accepted, margin, *, cap, **settings):
        """Price individual coordinates, recheck protected constraints after storage."""
        return LiveChain._frontier_api().sparse(states, weight, accepted, margin, cap=cap,
                                               **settings)

    @staticmethod
    def combinations(names, frames, *references, **settings):
        """Plan a measured sequence from grades packed with LiveChain.screen."""
        return LiveChain._frontier_api().combinations(names, frames, *references, **settings)

    @staticmethod
    def arc(weight, layouts, answers, **settings):
        """Check an internal edit against a full vocabulary across layouts."""
        return LiveChain._frontier_api().arc(weight, layouts, answers, **settings)

    @staticmethod
    def trajectory(x, z, power, activation, endpoint, rate, send, **settings):
        """Compute a normalized path from recorded activation changes."""
        return LiveChain._frontier_api().trajectory(x, z, power, activation, endpoint,
                                                    rate, send, **settings)

    @staticmethod
    def implant(x, z, power, rate, read, initial, accepted, quiet, **settings):
        """Fit physical SiLU channels, leaving the host unchanged."""
        return LiveChain._frontier_api().implant(x, z, power, rate, read, initial,
                                                  accepted, quiet, **settings)

    @staticmethod
    def internal(states, weight, accepted, margin, *, transport, **settings):
        """Fit hidden rows through measured downstream sensitivities."""
        return LiveChain._frontier_api().internal(states, weight, accepted, margin,
                                                   transport=transport, **settings)

    @staticmethod
    def merge(layer, states, candidates, accepted, **options):
        """Search joint weight edits on calibration data only."""
        return LiveChain._frontier_api().merge(layer, states, candidates, accepted, **options)

    @staticmethod
    def strengths(layer, states, proposed, accepted, **options):
        """Find blend ranges preserving earlier successes. Replay shortlisted edits."""
        return LiveChain._frontier_api().strengths(layer, states, proposed, accepted, **options)

    @staticmethod
    def branches(layer, rows, *, stops, **options):
        """Capture greedy generation for a first-divergence forecast."""
        return LiveChain._frontier_api().branches(layer, rows, stops=stops, **options)

    @staticmethod
    def scheduled(observers, **options):
        """Verify the same candidate across repeated batches and orderings."""
        return LiveChain._frontier_api().scheduled(observers, **options)

    def journal(self, model, directory, *, identity, resume=False, **options):
        """Attach a sparse journal to an isolated model with the same observer.

        The journal runs the 207 checks on this observer and its references.
        The original events, repetition history and evidence folder are shared.
        """
        current = self._frontier_api()(
            self.observe, references=self.references, require_gain=self.require_gain,
            repeat_check=self.repeat_check
        )
        current.directory = self.directory
        current.events = self.events
        current.repetitions = self.repetitions
        return current.journal(model, directory, identity=identity, resume=resume, **options)

    def __init__(
        self,
        observe,
        *,
        references=(),
        directory=None,
        require_gain=True,
        repeat_check=True,
    ):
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
                nodes.append(
                    dict(
                        name=cid, parent=commit.parent_id, rows=rows, label=commit.label
                    )
                )
                if chain.repeat_check:
                    replays[cid] = chain.repetitions[-1]
    finally:
        tree.checkout(head)
    result = dict(head=head, checkpoints=nodes, replays=replays, trace=trace(nodes))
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
        results = []
        seen = set()
        for item in cases:
            if reset:
                reset(model)
            tokens = tokenizer(item["prompt"], return_tensors="pt")
            device = model.get_input_embeddings().weight.device
            batch = {
                k: v.to(device)
                for k, v in tokens.items()
                if k in ("input_ids", "attention_mask")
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
            if not getattr(model.config, "is_encoder_decoder", False):
                need(seq[: len(prompt)] == prompt, "changed input tokens")
                seq = seq[len(prompt) :]
            eos = getattr(model.generation_config, "eos_token_id", None)
            if eos is None:
                eos = tokenizer.eos_token_id
            stop = (
                "stop"
                if seq and seq[-1] in (eos if isinstance(eos, (list, tuple)) else [eos])
                else "length"
            )
            ans = tokenizer.decode(seq, skip_special_tokens=True).strip()
            mark = grade(item, ans) if stop == "stop" else None
            extra = {}
            if isinstance(mark, dict) and "checks" in mark:
                extra["checks"] = mark["checks"]
                mark = mark["ok"]
            elif (
                stop != "stop"
                and item.get("kind") == "function"
                and item.get("examples")
            ):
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
                r["pieces"] = [
                    str(piece) for piece in tokenizer.convert_ids_to_tokens(seq)
                ]
            if token_scores:
                scores = generated.scores
                need(0 < len(scores) <= len(seq), "no decision scores")
                if getattr(model.config, "is_encoder_decoder", False):
                    # Teacher start IDs precede actual generated decisions.
                    seq = seq[-len(scores) :]
                    r["ids"] = seq
                    if "pieces" in r:
                        r["pieces"] = r["pieces"][-len(seq) :]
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
                    digest([context, max_new_tokens, "greedy"]),
                    grade_id,
                )
            )
        return results

    return observe


def dispatch(model):
    """Intercept only the explicit --chain subcommand, before importing an HTTP launcher."""
    import sys

    if len(sys.argv) < 2 or sys.argv[1] != "--chain":
        return
    path = Path(__file__).resolve().parent
    from subprocess import run

    script = path / "lab190_live" / "run_live.py"
    need(script.is_file(), "live lab not installed")
    raise SystemExit(
        run(
            [
                sys.executable,
                "-B",
                str(script),
                *([model] if model else []),
                *sys.argv[2:],
            ],
            cwd=Path.cwd(),
        ).returncode
    )
