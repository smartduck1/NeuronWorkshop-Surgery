"""Project-bound experiments for selected tensors and user-provided feature panels."""
from __future__ import annotations

from pathlib import Path
import hashlib
import math
import sys
import tempfile

import numpy as np
from workshop_core.common import canonical, keys, inside, load, require, as_int, number
from workshop_core.history import Project

RESEARCH = Path(__file__).resolve().parent.parent / "Research"
if not RESEARCH.is_dir():
    RESEARCH = Path(__file__).resolve().parent / "Research"
MODES = ("inspect", "compare", "edit", "cascade", "repair", "feedback", "precision",
         "stream", "split", "graft", "distill", "portfolio")
PROPOSALS = {"edit", "cascade", "repair", "feedback", "graft", "distill", "portfolio", "precision"}


def imports():
    for p in (RESEARCH, RESEARCH / "lab", RESEARCH / "stream"):
        if str(p) not in sys.path:
            sys.path.append(str(p))


def panel(value, assets, width, classes):
    if isinstance(value, str):
        require(value.lower().endswith(".json"), "Use a JSON panel under Inputs")
        value = load(inside(assets, value))
    cases = value["cases"] if isinstance(value, dict) else value
    require(type(cases) is list and 0 < len(cases) <= 50000, "Supply 1 to 50,000 cases")
    require(len(cases) * max(width, classes) <= 8000000, "Split this feature panel into smaller batches")
    ids, labels, rows = [], [], []
    for row in cases:
        require(isinstance(row, dict), "Each case must be an object")
        name = row["id"]
        require(isinstance(name, str) and name.strip() and len(name) <= 160, "Provide short nonempty case IDs")
        ids.append(name)
        features = row["input"]
        require(type(features) is list and len(features) == width, f"{name} needs {width} input features")
        rows.append([number(v) for v in features])
        accepted = row.get("accept")
        if accepted is not None:
            require(type(accepted) is list and accepted, "Accepted answers must be a nonempty list")
            accepted = sorted(set(as_int(v, "class", maximum=classes-1) for v in accepted))
        labels.append(accepted)
    require(len(set(ids)) == len(ids), "Duplicate case ID")
    x = np.asarray(rows, dtype=np.float64)
    require(np.isfinite(x).all(), "Nonfinite features")
    return x, ids, labels, cases


def disjoint(a, b):
    require(set(a[1]).isdisjoint(b[1]), "Practice and evaluation share case IDs")
    fingerprints = {tuple(row) for row in a[0]}
    require(all(tuple(row) not in fingerprints for row in b[0]), "Practice and evaluation share input rows")


def grade(old, new, test):
    require(np.isfinite(old).all() and np.isfinite(new).all(), "Nonfinite output")
    x, ids, labels, _ = test
    before, after = old.argmax(1), new.argmax(1)
    result = dict(n=len(x), graded=0, gains=0, losses=0, retained=0, changed=0, cases=[])
    for i, (name, answers) in enumerate(zip(ids, labels)):
        a, b = int(before[i]), int(after[i])
        tag = "ungraded"
        if answers is not None:
            result["graded"] += 1
            if a in answers and b in answers:
                tag = "retained"
            elif b in answers:
                tag = "gains"
            elif a in answers:
                tag = "losses"
            else:
                tag = "still incorrect"
            if tag in result:
                result[tag] += 1
        if a != b:
            result["changed"] += 1
            result["cases"].append(dict(id=name, before=a, after=b, outcome=tag))
    return result


def propose_fit(weight, bias, practice, steps, goal, rate):
    x, _, labels, rows = practice
    if goal == "feedback":
        import torch
        from zone import ActiveZone
        zone = ActiveZone(torch.tensor(weight, dtype=torch.float32), k=min(weight.shape[1], 12))
        previous = torch.tensor([row["previous"] for row in rows], dtype=torch.float32)
        chosen = torch.tensor([as_int(row["chosen"], "class", maximum=len(weight)-1) for row in rows])
        votes = torch.tensor([as_int(row["vote"], "vote", minimum=-1, maximum=1) for row in rows])
        stats = zone.update(previous, torch.tensor(x, dtype=torch.float32), chosen, votes)
        return weight + rate * (zone.weight-zone.base).numpy().astype(float), stats
    new = weight.copy()
    require(len(x)*weight.size*steps <= 350000000, "Use fewer steps or a smaller practice set")
    if goal == "distill":
        teacher = np.asarray([row["teacher"] for row in rows], dtype=float)
        require(teacher.shape == (len(x), len(weight)) and np.isfinite(teacher).all(),
                "Teacher logits must match the number of output rows")
        from scipy.special import softmax
        mean = max(1., np.linalg.norm(x, ord="fro") ** 2 / len(x))
        for _ in range(steps):
            difference = softmax(teacher, axis=1) - softmax(x @ new.T + bias, axis=1)
            new += rate * difference.T @ x / (mean * len(x))
        return new, dict(steps=steps, method="teacher logits")
    require(all(labels), "Repair needs accepted classes on every practice case")
    updates = 0
    for _ in range(steps):
        errors = 0
        for features, accepted in zip(x, labels):
            scores = new @ features + bias
            top = int(scores.argmax())
            if top in accepted:
                continue
            correct = max(accepted, key=lambda c: scores[c])
            scale = (scores[top] - scores[correct] + 0.05) / max(2*float(features @ features), 1e-12)
            delta = rate * scale * features
            new[correct] += delta
            new[top] -= delta
            errors += 1
        updates += errors
        if not errors:
            break
    return new, dict(updates=updates, method="pairwise margin correction")


def stream(weight, x, bias, calibration, keep):
    from branchflow import Pack, Stream, order_for
    width = weight.shape[1]
    group = 2 if width % 2 == 0 else 1
    order = (order_for(calibration.astype("f"), group) if calibration is not None
             else np.arange(width, dtype=np.int64))
    result = []
    with tempfile.TemporaryDirectory() as folder:
        pack = Pack.write(Path(folder)/"matrix", weight.T.astype("f"), order, group)
        with Stream(pack, min(keep, pack.pages)) as reader:
            for row in x.astype("f"):
                ids, rows = reader.gather(row)
                result.append(row[ids] @ rows + bias)
            stats = dict(reader.counters)
    return np.array(result), dict(stats, page_bytes=pack.page_bytes, pages=pack.pages,
                                  resident_limit=min(keep, pack.pages), calibrated=calibration is not None)


def rounded(project, name, source, wanted):
    slot = project.model.slot(name)
    require(wanted.shape == slot.shape and np.isfinite(wanted).all(), "Invalid proposed matrix")
    intermediate = wanted.astype(np.float64 if slot.kind == "F64" else np.float32)
    stored = slot.encode(intermediate, source)
    numeric = slot.decode(stored).astype(float)
    require(np.isfinite(numeric).all(), "Storage overflow")
    return numeric


def op(name, old, new):
    indexes = np.argwhere(new != old)
    require(0 < len(indexes) <= 100000, "Stage up to 100,000 changed coordinates at once")
    return dict(op="scatter", target=name, indices=indexes.tolist(), mode="set",
                value=new[tuple(indexes.T)].tolist())


def experiment(project, parent, plan, assets, *, receipt=None):
    """Review an isolated projection. Re-run it before staging, checking rounded weights."""
    require(isinstance(project, Project), "Open an editable tensor project")
    imports()
    keys(plan, ["mode", "target"], ["bias", "input_layer", "input_bias", "activation", "panel", "practice",
         "against", "edits", "strength", "steps", "bits", "cache", "donor", "donor_tensor", "transpose"])
    mode, name = plan["mode"], plan["target"]
    require(mode in MODES, "Unknown experiment")
    names = [name]
    if plan.get("input_layer"):
        require(mode in ("cascade", "split", "compare"), "Use a two-layer experiment")
        names.append(plan["input_layer"])
    require(len(set(names)) == len(names), "Choose two different tensors")
    require(mode not in ("cascade","split") or len(names)==2, "Choose the incoming weight matrix too")
    require(not plan.get("input_bias") or len(names)==2, "Input bias needs an incoming layer")
    transpose = plan.get("transpose", False)
    require(type(transpose) is bool, "Transpose must be true or false")
    def orient(m):
        return m.T if transpose else m
    overlay = project.overlay(parent)
    original, matrices = {}, {}
    for key in names:
        slot = project.model.slot(key)
        require(len(slot.shape)==2 and min(slot.shape)>0, "Choose a matrix")
        require(math.prod(slot.shape) <= 33554432, "Use the tiled Weights inspector for matrices over 32M entries")
        original[key] = overlay.resolve(key)
        matrices[key] = orient(slot.decode(original[key]).astype(float))
        require(np.isfinite(matrices[key]).all(), "Check matrix for nonfinite coefficients")
    W = matrices[name]
    first = names[1] if len(names)==2 else None
    V = matrices.get(first)
    require(first is None or W.shape[1]==V.shape[0], "Output width of first layer must equal input width of second")
    def bias(key, width, rev):
        if not plan.get(key):
            return np.zeros(width)
        item = plan[key]
        require(project.model.slot(item).shape == (width,), "Wrong bias size")
        return project.read(item,rev).astype(float)
    B = bias("bias",len(W),parent)
    A = bias("input_bias",len(V),parent) if first else None
    out = dict(mode=mode, target=name, parent=parent, shape=list(W.shape), storage=project.model.slot(name).kind)
    if mode == "inspect":
        require(receipt is None, "Inspection does not create revisions")
        norms = np.linalg.norm(W,axis=1)
        return dict(out, nonzero=int(np.count_nonzero(W)), density=float(np.count_nonzero(W)/W.size),
                    zero_rows=int(np.sum(norms==0)), peak_row=int(norms.argmax()), max_abs=float(np.abs(W).max()),
                    rms=float(np.sqrt(np.mean(W*W))), editable=bool(project.model.slot(name).editable))
    width = V.shape[1] if first else W.shape[1]
    require(len(W) >= 2, "Select a projection with two or more output classes")
    test = panel(plan["panel"],assets,width,len(W))
    x = test[0]
    require(len(x)*W.shape[1] <= 8000000, "Split this panel before evaluation")
    practice = None
    if mode in ("feedback","distill","repair") or (mode == "stream" and plan.get("practice")):
        practice = panel(plan["practice"],assets,width,len(W))
        disjoint(test, practice)
    if first:
        import torch
        act = plan.get("activation", "relu")
        require(act in ("relu", "gelu", "silu"), "Choose relu, gelu or silu")
        activation = getattr(torch.nn.functional, act)
        def hidden(v, a=A):
            return activation(torch.from_numpy(x @ v.T + a)).numpy()
    features = hidden(V) if first else x
    old = features @ W.T + B
    # A captured baseline token is an independent check for a misbound or stale panel.
    if parent=="base":
        for item,pred in zip(test[3],old.argmax(1)):
            if "baseline_top" in item:
                require(as_int(item["baseline_top"],"captured token")==int(pred),
                        "The selected projection does not reproduce the captured baseline. Check bias, orientation and checkpoint.")
    strength = number(plan.get("strength",1.))
    require(-4 <= strength <= 4, "Strength must be between -4 and 4")
    wanted = {k:m.copy() for k,m in matrices.items()}
    after = None
    if mode == "compare":
        ref = plan.get("against","base")
        if first:
            features0 = hidden(orient(project.read(first,ref).astype(float)),bias("input_bias",len(V),ref))
        else:
            features0 = x
        after = old
        old = features0 @ orient(project.read(name,ref).astype(float)).T + bias("bias",len(W),ref)
        out["against"] = ref
    elif mode in ("edit", "cascade", "portfolio"):
        edits = plan["edits"]
        require(isinstance(edits,list) and 1<=len(edits)<=4096,"Provide a list of coordinate changes")
        for e in edits:
            keys(e, ["row","column","delta"],["layer"])
            layer = e.get("layer","out")
            require(layer in ("in","out") and (first or layer=="out"), "Invalid layer")
            a = wanted[first if layer=="in" else name]
            i = as_int(e["row"],"row",maximum=len(a)-1)
            j = as_int(e["column"],"column",maximum=a.shape[1]-1)
            a[i,j] += number(e["delta"])*strength
    elif mode in ("feedback","distill","repair"):
        wanted[name],out["fit"] = propose_fit(W,B,practice,as_int(plan.get("steps",4),"steps",1,64),mode,strength)
    elif mode == "precision":
        import torch
        from precision import quantize
        bits = plan.get("bits",4)
        require(bits in (4,125), "Choose 4 or 125 for 1.25-bit simulation")
        block = torch.tensor(W,dtype=torch.float32)
        padding = -block.shape[1]%256
        q = quantize(torch.nn.functional.pad(block, (0,padding)).view(-1,256),bits)[0]
        wanted[name] = q.reshape(len(W),-1)[:,:W.shape[1]].numpy().astype(float)
        out["quantization"] = dict(bits=bits/100 if bits==125 else 4,padding=padding,stored_format="original")
    elif mode == "stream":
        after,out["stream"] = stream(W,x,B,None if practice is None else practice[0],as_int(plan.get("cache",8),"pages",0,4096))
    elif mode == "split":
        idx = np.argsort(-np.linalg.norm(W,axis=0),kind="stable")[:max(1,len(V)//4)]
        left = np.concatenate([V,V[idx]])
        right = np.concatenate([W,W[:,idx]*.375],axis=1)
        right[:,idx] *= .625
        after = hidden(left,np.r_[A,A[idx]]) @ right.T + B
        out["new_width"]=len(left)
    elif mode == "graft":
        from workshop_core import open_model
        donor = open_model(inside(assets,plan["donor"]),trusted=False)
        tensor = plan.get("donor_tensor",name)
        require(donor.slot(tensor).shape==orient(W).shape,"Donor shape mismatch")
        value = orient(donor.read(tensor).astype(float))
        wanted[name] = W + strength*(value-W)
        out["donor_tensor"] = tensor
    return finish(project,parent,plan,receipt,original,orient,matrices,wanted,first,old,after,B,A,
                  hidden if first else None,features,test,practice,out)



def finish(project,parent,plan,receipt,original,orient,matrices,wanted,first,old,after,B,A,hidden,features,test,practice,out):
    from edit_planner import tally
    name, mode = plan["target"],plan["mode"]
    x = test[0]
    W = matrices[name]
    if after is None:
        rounded_weights = {key: orient(rounded(project,key,original[key],orient(m)))
                           if not np.array_equal(m,matrices[key]) else m for key,m in wanted.items()}
        U = rounded_weights[name]
        if first:
            V, T = matrices[first], rounded_weights[first]
            f2 = hidden(T)
            left = f2 @ W.T + B
            right = features @ U.T + B
            after = f2 @ U.T + B
            out["isolated_in"] = grade(old,left,test)
            out["isolated_out"] = grade(old,right,test)
            out["interaction_max"] = float(np.max(np.abs(after - left - right + old)))
            out["interaction_only"] = [key for key,a,b,c,d in zip(test[1], old.argmax(1), left.argmax(1),
                right.argmax(1),after.argmax(1)) if a==b==c and d!=a]
            coords = {k:np.argwhere(m!=matrices[k]) for k,m in rounded_weights.items()}
            if sum(map(len,coords.values())) <= 8192:
                import torch
                from cascade_preview import Change, Cascade
                def layer(w,bias):
                    lin = torch.nn.Linear(w.shape[1],len(w),dtype=torch.float64,device="meta")
                    lin.weight = torch.nn.Parameter(torch.from_numpy(w),requires_grad=False)
                    lin.bias = torch.nn.Parameter(torch.from_numpy(bias),requires_grad=False)
                    return lin
                changes = [Change("in" if k==first else "out",int(i),int(j),
                                  float(rounded_weights[k][i,j]-matrices[k][i,j]))
                           for k,idx in coords.items() for i,j in idx]
                cascade = Cascade(torch.from_numpy(x),layer(V,A),layer(W,B),plan.get("activation","relu"))
                cached = cascade.preview(changes).numpy()
                out["cached_max_error"] = float(np.max(np.abs(cached-after)))
                out["cache_vote_mismatches"] = int(np.sum(cached.argmax(1)!=after.argmax(1)))
        else:
            after = x @ U.T + B
            if mode in ("edit","portfolio"):
                from preview import affine_preview
                import torch
                predicted = affine_preview(torch.from_numpy(x),torch.from_numpy(old),
                                           torch.from_numpy((U-W)[None]))[0].numpy()
                out["cached_max_error"] = float(np.max(np.abs(after-predicted)))
                out["cache_vote_mismatches"] = int(np.sum(predicted.argmax(1)!=after.argmax(1)))
        if mode == "portfolio":
            edits = plan["edits"]
            require(len(edits)<=8,"Use at most eight edits for the full interaction sweep")
            require((1<<len(edits))*W.size*len(x)<=300000000,"Use a smaller panel or fewer combinations")
            beliefs = [r.get("belief") for r in test[3]]
            require(all(isinstance(p,list) and len(p)==len(W) and all(0<=number(v)<=1 for v in p)
                        and abs(sum(p)-1)<1e-7 for p in beliefs),
                    "Supply independent class probabilities in 'belief' for each case")
            candidates=[]
            for mask in range(1<<len(edits)):
                M=W.copy()
                for i,e in enumerate(edits):
                    if mask & (1<<i):
                        M[e["row"],e["column"]] += e["delta"]*plan.get("strength",1.)
                R=orient(rounded(project,name,original[name],orient(M)))
                ids = (x @ R.T+B).argmax(1)
                candidates.append(dict(mask=mask,**tally(old.argmax(1).tolist(),ids.tolist(),beliefs)))
            out["estimated_combinations"]=sorted(candidates,key=lambda row:(-row["net"],row["loss"],row["mask"]))
        out["changed_coefficients"] = sum(int(np.count_nonzero(rounded_weights[k]!=a)) for k,a in matrices.items())
        out["rounding_max"] = max(float(np.max(np.abs(rounded_weights[k]-a)))for k,a in wanted.items())
    out["evaluation"] = grade(old,after,test)
    out["max_score_change"] = float(np.max(np.abs(after-old)))
    evaluation=out["evaluation"]
    if after is not None and mode in ("repair","distill","feedback","edit","graft","precision","portfolio","cascade"):
        before_rows=features
        new_rows=f2 if first else features
        for row in evaluation["cases"][:128]:
            i=test[1].index(row["id"])
            a,c=row["before"],row["after"]
            impact = new_rows[i]*(U[c]-U[a])-before_rows[i]*(W[c]-W[a])
            top=np.argsort(-np.abs(impact),kind="stable")[:5]
            row["contributions"]=[dict(channel=int(j),gap_delta=float(impact[j])) for j in top if impact[j]!=0]
    reasons=[]
    if mode not in PROPOSALS:
        reasons.append("This experiment is read-only.")
    if evaluation["graded"] < evaluation["n"]:
        reasons.append("Supply accepted classes for every evaluation row before staging.")
    if evaluation["losses"]:
        reasons.append("At least one previously correct decision regressed.")
    if out.get("cache_vote_mismatches",0):
        reasons.append("The cached forecast diverged from full projection replay.")
    if mode in PROPOSALS:
        count=out["changed_coefficients"]
        if not count:
            reasons.append("No weight change survives storage rounding.")
        if count>100000 or sum(int(np.count_nonzero(wanted[k]!=m)) for k,m in matrices.items())>100000:
            reasons.append("More than 100,000 coordinates changed. Use the native batch editor for large edits.")
        if mode in ("feedback","repair","distill") and not evaluation["gains"]:
            reasons.append("Learned edits need a gain on the separate evaluation panel.")
    out["reasons"]=reasons
    # Bind preview to all inputs and the decoded storage result, including unchanged answers.
    h=hashlib.sha256(canonical([project.base_id,parent,plan,test[3],practice[3] if practice else None]))
    if mode in PROPOSALS:
        for k in sorted(matrices):
            h.update(np.ascontiguousarray(rounded_weights[k],dtype="<f8").tobytes())
    out["receipt"]=h.hexdigest()
    if receipt is not None:
        require(receipt==out["receipt"],"The panel, model or plan changed. Preview again.")
        require(not reasons," ".join(reasons))
        changes = [op(k,orient(m),orient(wanted[k])) for k,m in matrices.items()
                   if not np.array_equal(m,wanted[k])]
        recipe=dict(label="Research "+mode, edits=changes)
        def approve(pending):
            return all(np.array_equal(orient(pending.read(k)),rounded_weights[k]) for k in matrices)
        out["revision"]=project.stage(recipe,parent=parent,validate=approve)
    return out

