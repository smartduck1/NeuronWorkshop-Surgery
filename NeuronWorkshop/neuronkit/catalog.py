"""Find an operation, its public arguments, local test file and linked tools.

Uses the Python standard library to read the installed source without
running a model, importing optional dependencies or changing any files.
The offline viewer is built from the same index during packaging.
"""

from __future__ import annotations
import ast
from pathlib import Path
import re
import json

ROOT = Path(__file__).resolve().parent.parent
GROUPS = {
    "Run a first experiment": [
        "lesson demo experiment conflict_demo implant_demo gradual_demo feedback_demo connect_demo circuit_demo weave",
        "Start with a tiny CPU model. Save the receipt, compare individual results and inspect the weights before trying your own model.",
        "python workshop.py weave my-first-run",
    ],
    "Save, replay and roll back": [
        "graft ledger object_store campaign graph_watch run_window history_index storage_audit curve_store rollout_store gradient_archive cell_codec replay batch_replay reopen visits example_order stability audit group_keys branches transfer_chain",
        "Record the starting model, settings, input order and split. Verify the parent and reload a checkpoint in a clean process before using it again.",
        "python workshop.py stability batch-run",
    ],
    "Find the first change": [
        "repeat_outcomes boundary_sweep amplitude crosscut atlas cascade causal feedback causal_layout crosscheck counterpath contrasts interchange isolate margin_trace transcript token_shift motion_check hotspots forks reveal token_family meaning journey response pressure signal_errors switch_grid relay_audit relay_swap relay_demo request_grade request_pairs",
        "Follow the first changed token back through the measured activations. Swap one site in each direction and compare with an unchanged copy.",
        "python workshop.py relay path-run",
    ],
    "Plan individual weight edits": [
        "cellscan curve_cpu curves needle needle_index needle_window guarded_mix marginal_hull joint joint_factors outer_bound tailgrad grad_scaling tangent chord arc breakpoints scan strength blend_index blend_bound norm_path retention_curve",
        "Use measurements at the actual edit site. Treat derivatives as estimates until a stored candidate passes a full replay.",
        "python workshop.py implant scan-run --sweep 1024",
    ],
    "Combine edits": [
        "conflicts choice_graph floor_search scope_grid option_scope merge mixtures gain_surface mix_guide paired_gain angular_mix coalition support_cover support_cpu support_series paired_focus common_bands priority binding collisions",
        "Declare dependencies on the measured graph. Protect old answers first, check independently chosen mixtures and replay a finalist.",
        "python workshop.py merge merge-run",
    ],
    "Repair margins and geometry": [
        "anchor angular_guard bounds class_gate cooperate corridor cross_gram dual equalize feasible fixed_arc gate_repair headroom individual orbit paths principal_frame protect ranking readout refits repair retain rowmix sparse_rank subspace turn_repair active_rank wire_search margin steer",
        "Specify separate success, movement and confidence constraints. Recompute the margin in the actual storage precision.",
        "python workshop.py anchor fix-one",
    ],
    "Grow and connect a model": [
        "energy_guard attention channel_design channel_report checkpoint_density coexist crosswire directions dynamics gated geometry gqa gradual implant imprint insulation merged_cut reach receiver routes splitting synapse recurrent_gain tiles transmit value_path width relay receptive",
        "Count stored channels and live signals separately. Vary one connection at a time, then verify native behavior with all paths active.",
        "python workshop.py implant first-implant",
    ],
    "Learn when to activate": [
        "paired_veto deference committee coincidence conjunction contact_union cue_confidence event_index event_repair environments invariance phase_fit phase_intervals phase_surface polarity polarity_cpu prototypes refine regions selective self_guard synctime threshold inhibit",
        "Use event labels and controls. Check complete timelines on disjoint contexts and measure partial firings as well as switches.",
        "python workshop.py connect gated-run",
    ],
    "Connect across time": [
        "anticipate conduit continuity continuity_law echo history_wire inner_vision junction landmarks moments prefix prefix_bounds prefix_pool prefixes pulse_cache recall reentry retime stateflow sustain time_bank time_recall thought chronology",
        "Carry state only within a sequence. Test complete, chunked and reordered inputs before trusting a route that reuses a cache.",
        "python workshop.py feedback memory-run",
    ],
    "Vision and motion": [
        "bilateral contraction contrast_metric coupled crossed crossroads flux forecast future_wire gallery grounding imagination impulse_pair motion_book optic photorelay pursuit surround transport_bound travel",
        "Compare paired observations and predictions through the same projection. Check whether the earlier view is necessary when the last view is identical.",
        "python workshop.py imagine motion-run",
    ],
    "Arithmetic and requests": [
        "arithmetic cross_arithmetic ending expression extended_arithmetic fuse intent_cases intent_grid numbers radix request_audit step_replay vocabulary",
        "Generate through a real stop. Score the numerical value and the requested response form separately. Replay against requests for explanations.",
        "python workshop.py circuit arithmetic-run",
    ],
    "Evaluate and stress test": [
        "bands contestants continuation effects envelope fold frontier full_rivals holdout integrals navigation orthants pair_trials recall_panel rotation screen shutter_control shutters spatial_cases stress_bank time_curriculum time_decisions time_grid time_language trials turnbench waypoints window_cpu catalog",
        "Protect each earlier success across layouts. Keep a fresh test split and report individual gains, losses and unresolved cases.",
        "python workshop.py stability robustness-run",
    ],
    "Live Surgery": [
        "",
        "Follow the public methods and their source modules. Record a snapshot before an edit. Restore the original tensors and check the graph after a trial.",
        "python workshop.py surgery live-run",
    ],
    "Linear algebra and storage": [
        "systems",
        "Start with the smaller validated system. Confirm the task precision and compare with an independent direct solve.",
        "python workshop.py teach linear-run",
    ],
}
_GROUP = {n: k for k, rows in GROUPS.items() for n in rows[0].split()}
ALIASES = {
    "channel_report": "zero dead neuron weight activity silent new width erased preserve",
    "checkpoint_density": "safetensors checkpoint zero saved gate layer neuron weights density compare missing dormant count",
    "option_scope": "wake silent dead zero grow scale rounding activation",
    "event_repair": "when choose clock timeline direct edit class",
    "weave": "joint readout select columns grow surgery trial combine",
    "conflicts": "why impossible regression memory competing impossible recover diagnosis incompatible constraint conflicting direction",
    "floor_search": "worst guard priority catastrophic protect",
    "merge": "combine models variants interpolation prior risk",
    "implant": "graft neurons channels surgery transfer",
    "causal": "counterfactual prove mechanism",
    "time_recall": "memory past present future image prediction",
    "inner_vision": "visual imagination pictures",
    "anticipate": "predict motion sequence",
    "amplitude": "intensity magnitude switches cache regression tracing",
    "boundary_sweep": "paired recurrent residual layer attribution first changed token exchange cause restore decision causal transitions",
    "recurrent_gain": "preserve original older ability protect repeated sites same neuron attention signal gate leaks",
    "deference": "quiet native pathway veto incompatible response controller retain wins limit permission",
    "request_pairs": "new contrasts generate paired prompts test math formats scalar contract alternatives",
    "request_grade": "score alternate answer formats correct changed contract controls",
    "relay_demo": "measure causal path direct transfer experiment CPU bypass intervention",
    "relay_swap": "activation patching carry intervention split native causal swap reader",
    "relay_audit": "causal transfer signals interventions donor sham control swaps names projection losses",
    "switch_grid": "crossed sound image both audio visual reasoning direction instructions control independent",
    "signal_errors": "voice speech audio batch counterfactual loss stable changes",
    "margin_trace": "meaning rank answer changes alias token",
    "code_checks": "reasoning correctness verify code tests",
    "run_window": "pause resume stop deadline cleanup long session time limit teacher replay restart",
    "graph_watch": "hooks order identity changed execution rollback diagnosis",
    "campaign": "autonomous teacher checkpoint candidates",
    "ledger": "rollback restore checkpoints versions history",
    "wsp_live_surgery": "bridge integration host live surgery",
    "wsp_chaintrace": "difference tokens divergence first change",
    "token_family": "spelling equivalence correct alternatives",
    "arithmetic": "calculator math numbers fraction",
    "stateflow": "image motion pixel path",
    "gqa": "attention heads transplant grouped",
    "sustain": "repeat shift input state across generation",
    "scope_grid": "channel group graph compressed experiment plan choices",
    "angular_guard": "align matrix constraints",
    "contact_union": "time memory phase select recovery",
    "crosscut": "isolate causal diverge shared site",
    "bounds": "refit min radius weights earlier wins",
}


_TOPICS={
    "Workspace and examples":("cli server studio browser workspace lesson common readiness progress pocket", "Create a separate working folder. Try the sample project before opening your own model.", "first-run --help"),
    "Checkpoint formats":("model formats extra flax_io onnx_io onnx_proto onnx_quant openvino_io strata strata_codes gguf_grids gguf_io window components state_index torch_zip tfjs lite kquant packed exchange native tree","Inspect the storage type and orientation. Select the exact tensor name and retain the source hash.", "inspect --help"),
    "Reversible edits":("history edits streaming branch pending archive partition diagnostics density transmission path_sweep projection fold workbench proof chain manual", "Keep the base file unchanged. Store a revision first and compare decoded values after storage rounding.", "stage --help"),
    "Finalize and distribute":("carry delivery consensus freeze environment rescue trial","Bake to a new location. Reopen and verify the export before distributing it. Keep the history for recovery.","bake --help"),
    "Adapters and merging":("adapters absorb merge spectrum","Declare the effective forward scale, check names and orientation, then verify individual contributions.", "lora --help"),
    "Activation and donor wiring":("transplant signals paths wiring resize causal", "Collect aligned observations on independent inputs. Verify that selected paths pass both signal and task controls.", "wire --help"),
    "Combined networks":("graph weave crossfit","Start with disconnected streams. Check each source independently before enabling or fitting cross-stream weights.","combine --help"),
    "Live model access":("port bridge resident probe prefix","Select an immutable checkpoint. Keep temporary values local to one trial and discard stale caches.","preview --help"),
    "Runtime and grading":("evaluation parity rubric runners wasm_onnx text_model criteria media arithmetic","Specify the runner and an input-only contract. Use multiple batch sizes and repeats with a separate final test.","evaluate --help"),
    "Teachers and experiments":("campaign interventions teacher credit","Separate training examples, selection and final answers. Trace individual effects on validation before freezing a winner.","campaign --help"),
}
for _title,(_names,_how,_command)in _TOPICS.items():
    GROUPS[_title]=["",_how,"python workshop.py "+_command]
    for _name in _names.split():
        _GROUP["core."+_name]=_title
_LAB_GROUP={
    "acoustic":"Runtime and grading", "chain":"Find the first change",
    "core":"Checkpoint formats", "cross":"Evaluate and stress test", "device":"Runtime and grading",
    "evidence":"Evaluate and stress test", "flow":"Connect across time", "frontier":"Plan individual weight edits",
    "graft":"Grow and connect a model", "joint":"Combined networks", "live":"Live Surgery",
    "mind":"Vision and motion", "paths":"Activation and donor wiring","prism":"Vision and motion",
    "recovery":"Repair margins and geometry", "senses":"Combined networks", "speech":"Runtime and grading",
    "storage":"Finalize and distribute", "studio":"Combined networks", "sweep":"Evaluate and stress test",
    "synthesis":"Activation and donor wiring", "vision":"Vision and motion", "world":"Vision and motion",
}
_WSP_TOPICS={
    "Live Surgery":"backbones inkling_loop_graft wsp_live_surgery wsp_surgery wsp_inkling2_runtime wsp_attention_surgeon wsp_weight_lab wsp_qwen4_surgery_lab",
    "Live model access":"wsp_computer_use_loop wsp_continuous_runtime wsp_live_port wsp_rolling_scratchpad wsp_motherboard wsp_router wsp_schedules wsp_fastweights",
    "Arithmetic and requests":"wsp_automata wsp_calc wsp_bayes wsp_coding wsp_compiler wsp_linalg wsp_logic wsp_math_engine wsp_micro_sim wsp_numtheory",
    "Checkpoint formats":"mixed_quant_export weight_xray",
    "Runtime and grading":"wsp_native_ab wsp_precision wsp_score wsp_panels live_rubric live_results tolkio_pulse_audit",
    "Evaluate and stress test":"code_checks code_witness wsp_bench wsp_bench_hard wsp_behavior wsp_stress_bench_v2 wsp_frontier_eval wsp_count_plan_bench",
    "Teachers and experiments":"wsp_cloud_watchdogs wsp_watchdog wsp_recursive_thought_rewriter wsp_thinking_lessons wsp_lab wsp_dpo_bestofn_distill wsp_prompt_tuner wsp_whitematter_train wsp_qwen4_lora_train wsp_tool_lora_train wsp_joint_v3_train",
    "Adapters and merging":"pack_strata_implants wsp_factors wsp_surgery_toolkit wsp_surgery_doctor wsp_spectral",
    "Find the first change":"wsp_chaintrace wsp_signal_tracer wsp_wire_tracer wsp_causebook wsp_circuit_tracer wsp_live_interactions",
    "Reversible edits":"layer_doctor wsp wsp_fwsp wsp_weight_classifier tts_xray_opt",
    "Repair margins and geometry":"wsp_readout tolkio_alphaedit_joiner",
    "Vision and motion":"wsp_spatial3d wsp_vision_transplant",
    "Connect across time":"wsp_pulse_clock wsp_time_sense wsp_backward_goal wsp_metacog",
    "Combine edits":"wsp_combinations",
    "Combined networks":"wsp_frankenstining wsp_dual_brain_bridge",
    "Learn when to activate":"wsp_route_demo wsp_code_drag",
}
for _title,_names in _WSP_TOPICS.items():
    for _name in _names.split():
        _GROUP[_name]=_title

ALIASES.update({
    "core.interventions":"pinpoint shapley trace culprit interaction causal loss reversal retain wins alternatives",
    "core.history":"undo bake finalize export rollback checkpoint save standalone safe copy",
    "core.delivery":"patch byte reversible distribute java node cpp deploy binary weights",
    "core.weave":"combine graft frankenstein convolution deep bidirectional channels mix block",
    "core.crossfit":"connections off-diagonal train embed vision audio sensory",
    "core.signals":"record activation capture channels cross modality paired",
    "core.evaluation":"quality accept alternative correct repeated responses grading regressions",
    "core.media":"speech waveform volume asr ctc microphone image vision npy audio photograph",
    "core.prefix":"timing cache kv bpe partial prefill pre-read",
    "core.campaign":"autonomous bot search controls wins multiple teacher masks switches failure",
    "core.studio":"graphical interface browser desktop dashboard gui",
    "core.spectrum":"singular values layers rank gain adapter boost SVD",
    "core.fold":"static adapter transformation streaming dora loha lokr ia3 convolutions peft",
    "core.projection":"forecast quantization shared blocks before after erased strength weights materialize changes",
    "core.trial":"check model compatibility test own model scratch temporary bake and restore verify export",
    "core.rescue":"restore original file without history exact reversible bake recovery",
    "core.density":"layer density sparsity concentration atlas groups changed rows",
    "core.diagnostics":"density sparsity heatmap zero layers",
    "core.native":"foreign arbitrary unsupported custom checkpoint model codec",
    "core.exchange":"external csharp cpp node python runtime arbitrary custom format convert",
    "core.absorb":"PEFT plan DoRA LoRA IA3 LoHa LoKr rsLoRA convolution embedding adapter import digest",
    "core.rubric":"review grades scoring rules wording aliases alternate answers independent families incomplete hidden losses",
    "core.parity":"compare reports evidence same panel trial runtime regression migration device scores token activation drift",
    "core.browser":"wasm pyodide offline virtual drive web browser local upload download workspace",
    "core.workspace":"browser desktop migrate portable transfer reactivate restore private workspace zip import export",
    "core.adapters":"LoRA PEFT rsLoRA fold bake merge rank scale factors",
    "core.partition":"data leakage memorization prompt overlap sources holdout reserve",
    "core.pending":"test stored rounded precommit protection guards drift",
    "core.archive":"unknown format changed schema directory backup restore",
    "wsp_recursive_thought_rewriter":"autonomous teacher repeat lesson restart resume check answers",
    "wsp_frankenstining":"frankenstein frankenstining graft mix donor shared pathways",
})


def _doc(t):
    s = ast.get_docstring(t) or ""
    return re.sub(r"\s+", " ", s).strip()


def _function(node, key=""):
    signature = ast.unparse(node.args)
    name = key + node.name
    if signature.startswith(("self, ", "cls, ")):
        signature = signature.split(", ", 1)[1]
    if signature in ("self", "cls"):
        signature = ""
    return dict(name=name, call=name + "(" + signature + ")", summary=_doc(node))


def _api(tree):
    result = []
    for f in tree.body:
        if not isinstance(
            f, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)
        ) or f.name.startswith("_"):
            continue
        if isinstance(f, ast.ClassDef):
            constructor = next(
                (a for a in f.body if isinstance(a, ast.FunctionDef) and a.name == "__init__"), None
            )
            fields = [
                q.target.id
                for q in f.body
                if isinstance(q, ast.AnnAssign) and isinstance(q.target, ast.Name)
            ]
            call = f.name + "(" + ", ".join(fields) + ")"
            if constructor:
                call = _function(constructor)["call"].replace("__init__", f.name, 1)
            result.append(dict(name=f.name, call=call, summary=_doc(f)))
            for method in f.body:
                if isinstance(
                    method, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and not method.name.startswith("_"):
                    entry = _function(method, f.name + ".")
                    if any(
                        isinstance(x, ast.Name) and x.id == "property"
                        for x in method.decorator_list
                    ):
                        entry["call"] = entry["name"]
                    result.append(entry)
        else:
            result.append(_function(f))
    return result


def _imports(tree,package):
    from importlib.util import resolve_name
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            yield from (alias.name for alias in node.names)
        if isinstance(node,ast.ImportFrom):
            target=node.module or ""
            if node.level:
                try:target=resolve_name("."*node.level+target,package)
                except ImportError:continue
            yield target
            for alias in node.names:
                yield target+"."+alias.name


def _linked(tree,known,package=""):
    return {known[path]for path in _imports(tree,package)if path in known}


def _bridge(folder, known):
    tree=ast.parse((folder/"wsp_tools/wsp_live_surgery.py").read_bytes())
    methods={}
    for c in tree.body:
        if not isinstance(c,ast.ClassDef)or c.name!="LiveChain":continue
        for node in c.body:
            if isinstance(node,ast.FunctionDef)and not node.name.startswith("_"):
                for name in _linked(node,known,"wsp_tools"):
                    methods.setdefault(name,[]).append(_function(node,"LiveChain."))
    return methods


def _exports(tree):
    for n in tree.body:
        if isinstance(n,ast.Assign)and any(getattr(t,"id",None)=="__all__"for t in n.targets):
            try:return set(ast.literal_eval(n.value))
            except (SyntaxError,ValueError,TypeError):pass
    return None


def _short(module):
    root,_,rest=module.partition(".")
    return {"workshop_core":"core.","workshop_lab":"lab."}.get(root,"")+rest


def _reexports(node,known,package,definitions):
    declared=_exports(node)
    if declared is None:
        declared={item.name for stmt in node.body if isinstance(stmt,ast.ImportFrom) for item in stmt.names if item.asname==item.name}
    if not declared:return []
    result=[]
    for item in node.body:
        if isinstance(item,ast.Assign)and isinstance(item.value,ast.Name):
            for target in item.targets:
                key=getattr(target,"id",None)
                if key not in declared:continue
                for symbol in _api(node):
                    src=item.value.id
                    if symbol["name"].split(".")[0]!=src:continue
                    new=dict(symbol)
                    for k in ("name","call"):new[k]=key+new[k][len(src):]
                    new["alias"]=src
                    result.append(new)
        if not isinstance(item,ast.ImportFrom):continue
        module=next(_imports(item,package),"")
        if module not in known:continue
        for entry in item.names:
            key=entry.asname or entry.name
            if key not in declared:continue
            for symbol in definitions.get(module,[]):
                if symbol["name"].split(".")[0]!=entry.name:continue
                new=dict(symbol)
                for k in ("name","call"):new[k]=key+new[k][len(entry.name):]
                new["from"]=module
                result.append(new)
    return result


def entries(folder=ROOT):
    """Inventory four Python packages without importing model libraries or executing code."""
    folder=Path(folder)
    files={}
    for root in ("neuronkit","wsp_tools","workshop_core","workshop_lab"):
        for file in sorted((folder/root).rglob("*.py")):
            if file.name=="__init__.py"or file.is_symlink()or "__pycache__"in file.parts:continue
            path=file.relative_to(folder)
            module=".".join(path.with_suffix("").parts)
            files[module]=file
    known={path:_short(path)for path in files}
    if len(set(known.values()))!=len(files):raise ValueError("Ambiguous catalog names")
    tests={}
    support=folder/"workshop_data" if (folder/"workshop_data"/"SHA256SUMS").is_file() else folder
    for p in sorted((support/"tests").glob("test*.py")):
        if p.is_symlink():continue
        tree=ast.parse(p.read_bytes())
        for name in _linked(tree,known):
            tests.setdefault(name,[]).append(p.relative_to(support).as_posix())
    bridge=_bridge(folder,known)
    result=[]
    for module,p in files.items():
        tree=ast.parse(p.read_bytes())
        name=known[module]
        root=module.split(".")[0]
        package=module.rpartition(".")[0]
        group=_LAB_GROUP.get(module.split(".")[1])if root=="workshop_lab"else _GROUP.get(name)
        if group is None or group not in GROUPS:
            raise ValueError("Update the topic map for "+name)
        _,how,cmd=GROUPS[group]
        doc=_doc(tree)
        if not doc:raise ValueError("Missing purpose for "+name)
        declared=_exports(tree)
        api=[row for row in _api(tree)if declared is None or row["name"].split(".")[0] in declared]
        refs=tests.get(name,[])
        expected="tests/test_"+p.stem+".py"
        if expected in refs:refs=[expected]+[r for r in refs if r!=expected]
        dependencies=sorted({m.split(".")[0]for m in _imports(tree,package)if m})
        result.append(dict(name=name,module=module,group=group,source=p.relative_to(folder).as_posix(),
                         purpose=doc,aliases=ALIASES.get(name,"").lower(),usage=how,example=cmd,
                         related=sorted(_linked(tree,known,package)-{name}),tests=refs,
                         bridge=bridge.get(name,[]),api=api,imports=dependencies))
    definitions={r["module"]:list(r["api"])for r in result}
    for row in result:
        module=row["module"]
        if module.startswith(("workshop_core.","wsp_tools.","workshop_lab.")):
            tree=ast.parse(files[module].read_bytes())
            seen={sym["name"]for sym in row["api"]}
            for sym in _reexports(tree,known,module.rpartition(".")[0],definitions):
                if sym["name"]not in seen:
                    seen.add(sym["name"])
                    row["api"].append(sym)
        row["internal"]=not bool(row["api"])
    return result


def keywords(text):
    """Normalize common questions without changing executable names."""
    terms = []
    for word in re.findall("[a-z0-9]+", text.casefold()):
        if word in (
            "the",
            "a",
            "an",
            "for",
            "to",
            "in",
            "my",
            "how",
            "do",
            "i",
            "with",
            "and",
            "of",
            "are",
            "was",
            "is",
        ):
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "is")):
            word = word[:-1]
        word = {
            "neron": "neuron",
            "neruon": "neuron",
            "neural": "neuron",
            "wight": "weight",
            "whight": "weight",
            "wieght": "weight",
            "whieght": "weight",
            "regration": "regression",
            "frankenstein": "graft",
            "frankenstining": "graft",
            "pictures": "picture",
            "listen": "speech",
            "hearing": "audio",
            "audio": "audio",
        }.get(word, word)
        terms.append(word)
    return terms


def search(index, text):
    """Match every word and rank exact module names ahead of related tools."""
    words = keywords(text)
    found = []
    for row in index:
        direct = row["name"].casefold()
        api = " ".join(f["name"] for f in row["api"] + row["bridge"]).casefold()
        intent = (row["aliases"] + " " + row["group"] + " " + row["purpose"]).casefold()

        def weight(word):
            if word in direct:
                return 8
            if word in row["module"].casefold():
                return 2
            if word in api:
                return 4
            if word in row["aliases"]:
                return 3
            if word == row["module"].split(".")[0] or word in intent:
                return 1
            return 0

        marks = [weight(w) for w in words]
        if all(marks):
            key = text.casefold()
            total = (50 if key in (direct, row["module"].casefold()) else 0) + sum(marks)
            if key in [f["name"].casefold().split(".")[-1] for f in row["bridge"]]:
                total += 20
            found.append((-total, row["name"], row))
    return [f[2] for f in sorted(found)]


def show(words, *, top=12, details=False, as_json=False):
    """Print matching modules and optionally their public call signatures."""
    if not 1 <= top <= 1024:
        raise ValueError("choose --top between 1 and 1024")
    data = entries()
    rows = search(data, " ".join(words))
    selected = rows[:top]
    if as_json:
        print(json.dumps(selected, ensure_ascii=True))
        return
    print(len(rows), "matches in", len(data), "modules")
    for row in selected:
        print("\n" + row["module"] + "  /  " + row["group"])
        print(row["purpose"] if details else row["purpose"].partition(". ")[0].rstrip(".") + ".")
        if details:
            print("File", row["source"])
            print(row["usage"])
            print("Example",row["example"])
            if row["internal"]:print("Internal support module")
            for key in ("api", "bridge"):
                for entry in row[key]:
                    print("    " + entry["call"])
            if row["tests"]:
                print("Usage example", row["tests"][0])
            if row["related"]:
                print("Related", ", ".join(row["related"]))
    if not selected:
        print("Try fewer words, or open TOOLBOX.html for every topic.")
