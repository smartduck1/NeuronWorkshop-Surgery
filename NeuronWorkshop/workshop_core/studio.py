"""Local Workshop projects. All operations use the same storage and evidence APIs as the CLI."""
from __future__ import annotations

import json
from pathlib import Path
import re
import threading

from .common import (WorkshopError,as_int,check_digest,inside,is_link,json_new,
                     keys,load,loads,name_ok,pretty,publish_dir,relative,require)
from .history import Ledger,Project,undo,verify_bake
from .archive import ArchiveLog,ArchiveProject,undo_archive,verify_archive
from .runners import runner_from_config
from .evaluation import evaluate,check_evidence
from .consensus import ReplaySuite,fingerprint,index_reports
from .diagnostics import inspect_tensor


def _slug(name):
    require(type(name)is str and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_ -]{0,63}",name)
            and name==name.strip(),"Use up to 64 letters, digits, spaces, dashes or underscores")
    return relative(name)


def _sub(root,name,*,new=False):
    p=inside(root,_slug(name),file=False)
    if new:
        require(not p.exists(),"Choose a new output name")
    else:
        require(p.is_dir(),f"No such folder {name}")
    return p


def _dirs(root):
    return sorted((p.name for p in root.iterdir()if not p.name.startswith(".") and
                   p.is_dir() and not is_link(p)),key=str.casefold)


def _object(value):
    require(type(value)is dict,"Expected a JSON object")
    return value


def _role(model,selected):
    if isinstance(model,ArchiveProject):return "archive"
    return model.model.format


def _short(row):
    return {k:v for k,v in row.items() if k not in ("chain","cases")}


def _revision(model,ref):
    if ref!="base":
        check_digest(ref)
        model.ledger.path(ref)
    return ref


def _entry(root,name):
    if name==".":
        return root
    p=inside(root,name,file=False)
    require(p.is_file() or p.is_dir(),"Missing input file or folder")
    return p


def _compact(v,limit=512):
    t=v if isinstance(v,str)else json.dumps(v,ensure_ascii=False)
    return t if len(t)<=limit else t[:limit]+"…"


def _brief_case(row,original,final,case):
    diff=row["change"]
    return dict(id=row["id"],group=row["group"],input=_compact(case["input"]),
                original=_compact(original["answer"]),final=_compact(final["answer"]),
                before=row["before"],after=row["after"],loss=row["loss"],gain=row["gain"],
                review=row["review"],rewrite=row["rewrite"],subcases=row["subcase_losses"],
                first=diff.get("first"),first_loss=row.get("first_loss"),
                tokens="tokens"in original and "tokens"in final,quality=row.get("quality"),
                changes=row.get("activation_changes",[])[:32])


def _report(report):
    payload,score=check_evidence(report)
    left,right=({r["id"]:r for r in payload["runs"][k][0]["rows"]}
                for k in ("base",payload["revision"]))
    cases={item["id"]:item for item in payload["panel"]["cases"]}
    details=[_brief_case(r,left[r["id"]],right[r["id"]],cases[r["id"]])
             for r in score["cases"]]
    return dict(summary=_short(score),cases=details,revision=payload["revision"],
                panel=payload["panel"].get("name","Evaluation"),id=report["id"])


def _write_result(folder,report,runtime):
    with publish_dir(folder)as tmp:
        json_new(tmp/"evidence.json",report)
        json_new(tmp/"runtime.json",runtime)
        json_new(tmp/"index.json",dict(id=report["id"],summary=_short(report["summary"]),
                         revision=report["payload"]["revision"],split=report["payload"]["panel"].get("split","test")))


def _prepare_example(path):
    """Create a normal project with two evaluated branches, kept for further work."""
    from .lesson import _data
    sample=path/"sample"
    sample.mkdir()
    panel,runner=_data(sample)
    import numpy as np
    rng=np.random.default_rng(141451)
    for split,n in (("validation",64),("test",80),("train",32)):
        features=rng.normal(size=(n,5))
        labels=(features@np.array([1.,-.8,.65,.4,-.2])>0).astype(np.int64)
        examples=[dict(id=f"{split}-{i}",input=x.tolist(),accept=[int(y)],group=f"class-{y}")
                  for i,(x,y)in enumerate(zip(features,labels))]
        json_new(sample/f"{split}.json",dict(cases=examples,repeats=2,batches=[1,8],split=split))
    groups=[]
    for code in ("correction","negative-control"):
        groups.append(dict(name=code,edits=load(sample/(code+".json"))["edits"]))
    json_new(sample/"groups.json",dict(groups=groups))
    with np.load(sample/"repair.npz",allow_pickle=False)as repair:
        np.savez(sample/"features.npz",features=repair["x"],classes=repair["y"])
    runtime=load(sample/"runtime.json")
    model=Project(sample/"example.wsp.json",path/"history")
    stamps={}
    for code in ["negative-control","correction"]:
        rev=model.stage(sample/(code+".json"))
        report=evaluate(model,rev,panel,runner)
        _write_result(path/"reports"/code,report,runtime)
        stamps[code]=rev
    return stamps["correction"]


def _new_children(folder):
    for child in ("reports","exports","campaigns","restored","branches","training","transfers","signals"):
        (folder/child).mkdir()


def decode_forms(data):
    """Recover numeric types before dispatch, using the same strict loader as disk-based plans.

    Only data fields can arrive as JSON text. Command, scope, trust, process
    and revision are never sourced from a serialized form.
    """
    _object(data)
    if "json_fields" not in data:
        return data
    result = dict(data)
    texts = _object(result.pop("json_fields"))
    require(texts and texts.keys() <= {"panel", "inputs", "plan", "runtime", "settings", "design", "recipes"},
            "Unexpected JSON form field")
    for field, text in texts.items():
        require(field not in result and type(text) is str, "Duplicate or invalid JSON form field")
        parsed = _object(loads(text))
        if field == "recipes":
            keys(parsed, ["recipes"])
            require(type(parsed["recipes"]) is list, "Supply a recipes list")
            parsed = parsed["recipes"]
        result[field] = parsed
    return result


class Studio:
    """A local workspace. Only the launcher can register trusted external runtimes."""
    def __init__(self,folder,*,inputs=None,trusted=False,engines=None):
        from .runners import Process
        if engines is None:engines={}
        require(type(engines)is dict,"Register named processes on the host")
        self._engines={}
        for alias,process in engines.items():
            _slug(alias)
            require(type(process)is Process,"Use an explicit Process runtime")
            require(alias.casefold()not in (s.casefold()for s in self._engines),"Duplicate engine name")
            self._engines[alias]=process
        self.root=Path(folder).expanduser().absolute()
        require(not is_link(self.root),"Choose an unlinked work directory")
        self.root.mkdir(parents=True,exist_ok=True)
        self.root=self.root.resolve()
        self.inputs=Path(inputs).expanduser().absolute()if inputs else self.root/"Inputs"
        if not inputs: self.inputs.mkdir(exist_ok=True)
        require(self.inputs.is_dir()and not is_link(self.inputs),"Choose an existing unlinked inputs folder")
        self.inputs=self.inputs.resolve()
        self.projects=inside(self.root,"Projects",file=False)
        require(not self.projects.is_relative_to(self.inputs) and not self.inputs.is_relative_to(self.projects),
                "Keep project history separate from inputs")
        self.projects.mkdir(exist_ok=True)
        self.trusted=trusted
        self.lock=threading.Lock()
        self.active=""
        self.io_progress=None
        self._recent=None
        from .density import LayerAtlas
        self._atlas=LayerAtlas()
        self.pause=threading.Event()

    def _engine(self,settings,assets):
        """Resolve a recorded name and fingerprint. Never turn project data into a command."""
        settings=_object(settings)
        if settings.get("type")!="session":
            return runner_from_config(settings,trusted=self.trusted,assets=assets)
        keys(settings,["type","name","identity"])
        name=_slug(settings["name"])
        process=self._engines.get(name)
        require(process is not None,"Register the original session engine at startup for "+name)
        require(check_digest(settings["identity"])==process.identity,
                "Session engine changed. Use the original pinned program for replay.")
        process.verify()
        return process

    def _inventory(self):
        inputs=[]
        files=[]
        incomplete=False
        # A bounded picker, with manual relative paths for deeper model trees.
        def visit(p,depth):
            nonlocal incomplete
            if len(files)+len(inputs)>=2500:
                incomplete=True
                return
            for f in sorted(p.iterdir(),key=lambda x:x.name.casefold()):
                if f.name.startswith(".")or is_link(f):continue
                value=f.relative_to(self.inputs).as_posix()
                if len(files)+len(inputs)>=2500:
                    incomplete=True
                    return
                if f.is_dir():
                    inputs.append(dict(name=value,kind="folder"))
                    if depth<2:visit(f,depth+1)
                elif f.is_file():
                    if f.suffix.lower()in (".npz",".npy",".flax",".msgpack",".tflite",".safetensors",".gguf",".strata",".onnx",".xml",".keras",".h5",
                                      ".hdf5",".bin",".pt",".pth")or value.lower().endswith((".wsp.json",".wspack.json",".strata.json",".tfjs.json","weights_manifest.json")) or f.name=="model.json":
                        inputs.append(dict(name=value,kind="file"))
                    if f.suffix==".json" and f.stat().st_size<=(8<<20):
                        files.append(value)
        visit(self.inputs,0)
        projects=[]
        for k in _dirs(self.projects):
            try:
                f=_sub(self.projects,k)
                cfg=load(inside(f,"project.json"))
                sig=inside(f,"signals",file=False)
                projects.append(dict(name=k,model=cfg["model"],kind=cfg["kind"],
                                     signals=_dirs(sig)if sig.is_dir()else []))
            except (OSError,ValueError,KeyError):
                continue
        return dict(inputs=inputs,json=files,projects=projects,trusted=self.trusted,
                    folder=str(self.root),input_folder=str(self.inputs),truncated=incomplete,
                    engines=[dict(type="session",name=alias,identity=p.identity)
                             for alias,p in self._engines.items()])

    def _create(self,request):
        name=request["project"]
        dest=_sub(self.projects,name,new=True)
        kind=request["kind"]
        woven=kind=="weave"
        embedded=kind=="transfer"or woven
        require(kind in ("tensor","archive","example","transfer","weave","pocket"),"Invalid project kind")
        rev="base"
        opened=None
        with publish_dir(dest)as tmp:
            _new_children(tmp)
            if woven:
                from .weave import build
                incoming=tmp/"incoming"
                dest_model=incoming/"stack"
                if request.get("model"):
                    design=inside(self.inputs,request["model"])
                else:design=_object(request["design"])
                profile=build(design,dest_model,source_dir=self.inputs,trusted=self.trusted)
                Project(dest_model/profile["model"],incoming/"history")
                source="stack/"+profile["model"]
                kind="tensor"
            elif embedded:
                from .carry import resume
                origin=_entry(self.inputs,request["model"])
                info=resume(origin,tmp/"incoming",trusted=self.trusted)
                source=Path(info["model"]).relative_to(tmp/"incoming").as_posix()
                rev=info["revision"]
                kind="archive"if info["kind"]=="structural"else "tensor"
            elif kind=="example":
                rev=_prepare_example(tmp)
                source="example.wsp.json"
            else:
                source=request["model"]
                model=_entry(self.inputs,source)
                if kind=="pocket":
                    from .pocket import import_book
                    notebook=inside(self.inputs,request["notebook"])
                    require(notebook.suffix.lower()==".json","Select a saved .pocket.json file")
                    rev=import_book(model,notebook,tmp/"history")["revision"]
                    kind="tensor"
                elif kind=="tensor":
                    opened=Project(model,tmp/"history",trusted=self.trusted)
                else:
                    ArchiveProject(model,tmp/"history")
            config=dict(type="workshop.studio.v1",model=source,kind=kind)
            if embedded:config["embedded"]=True
            if woven:config["woven"]=True
            json_new(tmp/"project.json",config)
        if opened is not None and opened.model.direct:
            _,_,history=self._locate(name)
            log=Ledger(history)
            require(log.base_id==opened.base_id,"Project identity changed during opening")
            opened.ledger,opened.root=log,log.root
            self._remember(opened)
        return dict(project=name,revision=rev)

    def _locate(self,name):
        folder=_sub(self.projects,name)
        cfg=load(inside(folder,"project.json"))
        keys(cfg,["model","kind","type"],["embedded","woven"])
        require(type(cfg.get("embedded",False))is bool,"Invalid source location")
        require(cfg["type"]=="workshop.studio.v1" and cfg["kind"]in ("example","tensor","archive"),
                "Unrecognized project")
        return folder,cfg,inside(folder,"incoming/history" if cfg.get("embedded")else "history",file=False)

    def _remember(self,project):
        # Only one direct, data-only preview. Never retain an in-memory module.
        model=project.model
        if isinstance(project,Project) and model.direct:
            self._recent=project,self._tree(model)

    @staticmethod
    def _tree(model):
        if model.entry:return ()
        return tuple(sorted((str(p.relative_to(model.root)),is_link(p))for p in model.root.rglob("*")))

    def _open(self,name,*,preview=False):
        folder,cfg,history=self._locate(name)
        assets=inside(folder,"sample",file=False)if cfg["kind"]=="example"else self.inputs
        p=_entry(history.parent if cfg.get("embedded")else assets,cfg["model"])
        if cfg["kind"]=="archive":
            return folder,cfg,assets,ArchiveProject(p,history,create=False)
        if preview and self._recent is not None:
            from .resident import _stamp
            opened,tree=self._recent
            model=opened.model
            if (history==opened.root and p==model.path and self.trusted==opened.trusted and
                    not is_link(p) and tree==self._tree(model) and
                    all(inside(model.root,k)==f for k,f in model.files.items()) and
                    opened.source_stamp==_stamp(model)):
                log=Ledger(history)
                require(log.base_id==opened.base_id and log.root==opened.root,"Project identity changed")
                opened.ledger=log
                return folder,cfg,assets,opened
        ledger=Project(p,history,trusted=self.trusted,create=False)
        self._remember(ledger)
        return folder,cfg,assets,ledger

    def _info(self,folder,cfg,assets,model):
        if isinstance(model,ArchiveProject):
            info=dict(format="structural",tensors=None,editable=0,items=[],
                      bytes=sum(f.stat().st_size for f in model.model.files.values()),
                      files=len(model.model.files))
        else:
            info=model.model.inspect()
        layout=None
        runtime=load(assets/"runtime.json")if cfg["kind"]=="example"else None
        if cfg.get("woven"):
            from .weave import _layout
            layout=_layout(model,inside(folder,"incoming/stack/layout.json"))
            runtime=load(inside(folder,"incoming/stack/runtime.json"))
        return dict(self._index(folder,cfg,model.ledger),model=info,layout=layout,
                    runtime=runtime,
                    panel=load(assets/"cases.json")if cfg["kind"]=="example"else None,
                    selection=load(assets/"validation.json")if cfg["kind"]=="example"else None,
                    recipe=load(assets/"correction.json")if cfg["kind"]=="example"else None,
                    assets=str(assets))

    def _index(self,folder,cfg,ledger):
        results=[]
        for report in _dirs(_sub(folder,"reports")):
            index=inside(_sub(_sub(folder,"reports"),report),"index.json")
            results.append(dict(load(index),name=report))
        children={name:_dirs(_sub(folder,name))for name in ("exports","restored","branches","campaigns","training")}
        for name in ("transfers","signals","updates"):
            path=inside(folder,name,file=False)
            children[name]=_dirs(path) if path.is_dir()else []
        return dict(config=cfg,name=folder.name,base=ledger.base_id,history=ledger.list(),
                    results=index_reports(ledger,results),children=children,folder=str(folder))

    def _recover(self,d):
        folder,cfg,history=self._locate(d["project"])
        opaque=cfg["kind"]=="archive"
        log=ArchiveLog(history)if opaque else Ledger(history)
        action=d["action"]
        if action=="recovery":return self._index(folder,cfg,log)
        if action in ("evidence","chain","parity","repeat_setup","audit_grades"):
            report,settings=self._saved(folder,d["report"])
            require(report["payload"]["base"]==log.base_id,"Different model")
            if action=="audit_grades":
                from .rubric import audit_grades
                keys(d,["action","project","report","evidence_id"],["revision","settings","detail","draft"])
                require(report["id"]==d["evidence_id"],"The saved evaluation changed. Reopen the report.")
                if "revision"in d:
                    require(report["payload"]["revision"]==d["revision"],"Select the evaluated checkpoint first")
                settings=_object(d["settings"]) if "settings"in d else None
                value=audit_grades(report,settings,detail=d.get("detail",24),
                                   include_answers=True,include_panel=d.get("draft",False))
                if "validation_panel"in value:
                    value["panel_json"]=pretty(value.pop("validation_panel"))
                return value
            if action=="parity":
                from .parity import compare_reports
                trial,_=self._saved(folder,d["trial"])
                return compare_reports(report,trial,detail=d.get("detail",24))
            if action=="repeat_setup":
                payload,_=check_evidence(report)
                value=dict(revision=payload["revision"],panel_json=pretty(payload["panel"]))
                if type(settings)is dict and settings.get("type")in ("dense","onnx","onnx-web","transformers","tflite","openvino"):
                    engine=runner_from_config(settings,trusted=self.trusted)
                    require(engine.identity==payload["runtime"],"The saved runtime configuration changed")
                    value["runtime_json"]=pretty(settings)
                    if settings["type"]in ("onnx","onnx-web"):
                        copy={k:v for k,v in settings.items()if k in ("output","task","layers")}
                        copy["type"]="onnx-web"if settings["type"]=="onnx"else "onnx"
                        value["counterpart_json"]=pretty(copy)
                return value
            if action=="chain":
                from .chain import trace_report
                return trace_report(report,history=log,case=name_ok(d["case"]),include_answers=True)
            return _report(report)
        rev=d.get("revision","base")
        if rev!="base":log.path(check_digest(rev))
        if action=="branch":
            from .branch import export_branch
            out=_sub(_sub(folder,"branches"),d["name"],new=True)
            return dict(output=str(out),**export_branch(log,rev,out))
        selected=_sub(_sub(folder,"exports"),d["export"])
        if action=="verify":
            data=(verify_archive(selected)if opaque else verify_bake(selected,trusted=self.trusted))[0]
            require(data["base"]==log.base_id,"Different base")
            return dict(revision=data["revision"],model_id=data["model_id"],status=data["status"])
        require(action=="undo","Unexpected recovery request")
        dest=_sub(_sub(folder,"restored"),d["name"],new=True)
        result=(undo_archive(selected,history,dest,to=rev)if opaque else
                undo(selected,history,dest,to=rev,trusted=self.trusted))
        return dict(restored=rev,output=str(dest/"model"),exact_files=result.get("exact_files",True))

    def _apply(self,d,model,assets,ref):
        action=d["action"]
        if action in ("capture","grow","pack"):
            require(isinstance(model,ArchiveProject),"Use a structural archive for shape or graph changes")
            if action=="pack":
                from wsp_tools.mixed_quant_export import stage_mixed
                return stage_mixed(model,_object(d["plan"]),parent=ref,source_dir=assets)
            if action=="capture":
                rev=model.stage(_entry(assets,d["candidate"]),label=name_ok(d["label"]),parent=ref)
                return model.verify(rev)
            from .resize import stage_growth
            return stage_growth(model,_entry(assets,d["donor"]),_object(d["plan"]),
                                parent=ref,trusted=self.trusted,source_dir=assets)
        require(isinstance(model,Project),"Use a tensor project for this edit")
        if action=="stage_batch":
            require(type(d.get("recipes"))is list and d["recipes"],"Supply an array of recipes")
            ids=model.stage_many(d["recipes"],parent=ref,source_dir=assets)
            results=[]
            for revision in ids:
                record=model.ledger.read(revision)
                rows=[r["metrics"]for r in record["changes"]]
                results.append(dict(id=revision,label=record["label"],changed=sum(r["changed"]for r in rows),
                                    collateral=sum(r["collateral"]for r in rows),erased=sum(r["erased"]for r in rows),
                                    rounding=max(r["max_rounding"]for r in rows)))
            return dict(parent=ref,revisions=results,distinct=len(set(ids)))
        if action=="stage":
            rev=model.stage(_object(d["plan"]),parent=ref,source_dir=assets)
            return dict(revision=rev,record=model.ledger.read(rev))
        if action=="wire":
            from .wiring import propose
            return propose(model,_entry(assets,d["donor"]),_object(d["plan"]),
                           parent=ref,trusted=self.trusted,source_dir=assets)
        if action=="graft":
            from .transplant import stage_graft
            return stage_graft(model,_entry(assets,d["donor"]),_object(d["plan"]),
                               parent=ref,trusted=self.trusted,source_dir=assets)
        if action=="lora":
            from .adapters import stage_lora
            options=_object(d["plan"])
            keys(options,[],["strength","scale","targets","limits","preview","expect"])
            return stage_lora(model,_entry(assets,d["donor"]),parent=ref,**options)
        if action=="merge":
            from .merge import stage_merge
            return stage_merge(model,_object(d["plan"]),parent=ref,source_dir=assets,trusted=self.trusted)
        if action=="bias":
            from .merge import stage_bias
            options=_object(d["plan"])
            keys(options,["target","deltas"],["limits","label"])
            return stage_bias(model,parent=ref,**options)
        if action=="preference":
            from wsp_tools.wsp_dpo_bestofn_distill import stage_npz
            options=_object(d["plan"])
            keys(options,["target"],["bias","transpose","rank","ridge","max_drift","limits","label","min_gain",
                                     "max_worsened","beta","steps","step","max_norm"])
            return stage_npz(model,batch=inside(assets,d["donor"]),parent=ref,**options)
        if action=="projection":
            from wsp_tools.wsp_lab import stage_fit
            options=_object(d["plan"])
            keys(options,["target"],["transpose","rank","ridge","max_drift","limits","label","min_gain","max_worsened"])
            return stage_fit(model,batch=inside(assets,d["donor"]),parent=ref,**options)
        if action=="fit":
            import numpy as np
            from .teacher import stage_readout
            options=_object(d["plan"])
            keys(options,["target"],["bias","transpose","passes","step","margin","max_drift","limits","label","seed"])
            p=inside(assets,d["donor"])
            require(p.suffix.lower()==".npz","Select training arrays from an NPZ")
            with np.load(p,allow_pickle=False)as data:
                return stage_readout(model,features=data["features"],classes=data["classes"],parent=ref,
                                     anchors=data.get("anchors"),source_inputs=data.get("inputs"),**options)
        raise WorkshopError("Unknown edit type")

    def _saved(self,folder,name):
        directory=_sub(_sub(folder,"reports"),name)
        info=load(inside(directory,"index.json"))
        raw=load(inside(directory,"evidence.json"),limit=512<<20)
        runtime=load(inside(directory,"runtime.json"))
        require(info["id"]==raw["id"] and info["revision"]==raw["payload"]["revision"]and
                info.get("split","test")==raw["payload"]["panel"].get("split","test") and
                info["summary"]==_short(raw["summary"]),"Report index changed")
        return raw,runtime

    def _run(self,d):
        action=d["action"]
        if action.startswith("checkpoint_"):
            from .checkpoints import studio
            return studio(self,d)
        if action=="inventory":return self._inventory()
        if action=="catalog210":
            from portable_tools import search
            terms=d.get("query","")
            require(type(terms)is str and len(terms)<=160,"Use a short search")
            return search(terms.split(),60)
        if action in ("rescue_check","rescue"):
            from .rescue import verify,restore
            keys(d,["action","sha256"],["project","revision","folder","export","name"])
            require(("folder" in d)^("export" in d),"Choose one recovery source")
            if "folder" in d:
                src=_entry(self.inputs,d["folder"])
            else:
                root=_sub(self.projects,d["project"])
                src=_sub(_sub(root,"exports"),d["export"])
            if action=="rescue_check":return verify(src,sha256=d["sha256"])
            recovered=inside(self.root,"Recovered",file=False)
            require(not recovered.resolve().is_relative_to(self.inputs),
                    "Use an input folder separate from Recovered")
            recovered.mkdir(exist_ok=True)
            output=_sub(recovered,d["name"],new=True)
            return restore(src,output,sha256=d["sha256"])
        if action=="exercise":
            from .proof import exercise
            keys(d,["action","module"],["project","revision"])
            require(type(d["module"])is str,"Select one installed module")
            return exercise(d["module"])[0]
        if action=="challenge":
            from wsp_tools.wsp_bench import challenge
            options=_object(d["settings"])
            keys(options,["split"],["seed","difficulty","size","groups","repeats","batches"])
            return challenge(**options)
        if action=="create":return self._create(d)
        if action in ("recovery","verify","undo","branch","evidence","chain","parity","repeat_setup","audit_grades"):return self._recover(d)
        # Grading, publishing and verification always establish an independent identity.
        # Staging also checks every base file before it can commit.
        preview=action in ("open","preset","inspect","window","forecast","density","compatibility","stage","stage_batch")
        folder,cfg,assets,model=self._open(d["project"],preview=preview)
        if action=="open":return self._info(folder,cfg,assets,model)
        if action=="preset":
            filename=relative(d["file"])
            require(filename.lower().endswith(".json"),"Select local JSON")
            preset=load(inside(assets,filename),limit=8<<20)
            return pretty(preset) if d.get("as_text") is True else preset
        rev=_revision(model,d.get("revision","base"))
        if action=="research210":
            from experiments import experiment
            keys(d,["action","project","plan"],["revision","receipt"])
            return experiment(model,rev,_object(d["plan"]),assets,receipt=d.get("receipt"))
        if action=="transmission":
            from .transmission import analyze
            require(isinstance(model,Project),"Select a tensor project")
            plan=_object(d["plan"])
            earlier=d.get("against","base")
            _revision(model,earlier)
            a=analyze(model,earlier,plan)
            b=analyze(model,rev,plan) if earlier!=rev else a
            return dict(before=a,after=b)
        if action=="forecast":
            from .projection import forecast,stage as stage_prediction
            require(isinstance(model,Project),"Select a tensor project")
            keys(d,["action","project","plan"],["revision","index"])
            plan=_object(d["plan"])
            require(type(plan.get("scales"))is list and type(plan.get("direction"))is list
                    and len(plan["scales"])<=256 and len(plan["direction"])<=128,
                    "Use up to 128 coordinates and 256 strengths in Studio. Try forecast in the terminal for larger plans.")
            if "index" in d:
                return stage_prediction(model,plan,d["index"],parent=rev,detail=32768)
            return forecast(model,plan,revision=rev,detail=32768)
        if action=="screen_path":
            from .path_sweep import screen
            require(isinstance(model,Project),"Select a tensor project")
            plan=_object(d["plan"])
            panel=_object(d["panel"])
            require(isinstance(plan.get("scales"),list) and isinstance(panel.get("cases"),list)
                    and len(plan["scales"])*len(panel["cases"])<=300000,
                    "Use up to 300,000 combinations in the browser or run screen-path in the terminal")
            return screen(model,plan,panel,parent=rev,check_all=d.get("check_all",False),
                          stage=d.get("stage",False))
        if action in ("crossfit","connect","influence","matrix"):
            from .weave import connect,influence
            from .crossfit import fit,dataset
            require(cfg.get("woven")is True,"Choose a combined stack project")
            layout=inside(folder,"incoming/stack/layout.json")
            if action=="matrix":
                from .weave import audit
                return audit(model,layout,rev,start=d.get("start",0))
            if action=="influence":
                inputs=dataset(inside(assets,d["samples"]),inputs_only=True)
                return influence(model,layout,rev,inputs,against=_revision(model,d.get("against","base")))
            if action=="connect":
                return connect(model,layout,_object(d["plan"]),parent=rev,source_dir=assets)
            settings=_object(d["settings"])
            keys(settings,[],["enabled","epochs","step","batch","penalty","retain","margin","limit",
                              "loss_cost","seed","device"])
            training=dataset(inside(assets,d["samples"]))
            validation=dataset(inside(assets,d["validation"]))
            dest=_sub(_sub(folder,"training"),d["name"],new=True)
            plan,details=fit(model,layout,training,validation,parent=rev,**settings)
            with publish_dir(dest)as tmp:
                json_new(tmp/"links.json",plan)
                json_new(tmp/"learning.json",details)
                outcome=connect(model,layout,plan,parent=rev,source_dir=assets)
                json_new(tmp/"stage.json",outcome)
            return dict(**outcome,output=str(dest),validation=details["outcome"],
                        retained=details["retained_all"],positive=details["positive_on_every_stream"])
        if action=="pocket":
            from .pocket import export_book
            require(isinstance(model,Project),"Choose a tensor project")
            tips=[r["id"] for r in model.ledger.list()] if d.get("include_others") is True else []
            return export_book(model,rev,also=tips)
        if action=="seal":
            from .delivery import seal
            group=inside(folder,"updates",file=False)
            group.mkdir(exist_ok=True)
            dest=_sub(group,d["name"],new=True)
            selected=_sub(_sub(folder,"exports"),d["export"])
            result=seal(model,rev,selected,dest)
            rows=load(dest/"delivery.json")["files"]
            single=[r for r in rows if "patch"in r]
            result.update(output=str(dest))
            if len(single)==1:
                r=single[0]
                result["single"]=dict(name=r["path"],patch=r["patch"],sha256=r["sha256"])
            return result
        if action in ("signals","carry"):
            group="transfers"if action=="carry"else "signals"
            output=inside(folder,group,file=False)
            output.mkdir(exist_ok=True)
            dest=_sub(output,d["name"],new=True)
            if action=="carry":
                from .carry import carry
                chosen=_sub(_sub(folder,"exports"),d["export"])if d.get("export")else None
                return carry(model,rev,dest,baked=chosen)
            from .signals import capture
            checker=self._engine(_object(d["runtime"]),assets)
            return capture(model,rev,_object(d["plan"]),checker,dest)
        if action=="pair":
            import tempfile
            from .signals import pair
            from .wiring import propose
            donor,_,_,native=self._open(d["donor"])
            require(isinstance(model,Project)and isinstance(native,Project),"Use tensor projects to match channels")
            a=_sub(_sub(folder,"signals"),d["host_signal"])
            b=_sub(_sub(donor,"signals"),d["donor_signal"])
            with tempfile.TemporaryDirectory(prefix="workshop-pair-")as work:
                result=pair(a,b,_object(d["plan"]),Path(work)/"plan",different_inputs=d.get("different_inputs",False))
                return propose(model,native.model.path,result["plan"],parent=rev,trusted=self.trusted)
        if action in ("stage","stage_batch","graft","grow","lora","fit","capture","wire","pack","bias","merge","projection","preference"):
            return self._apply(d,model,assets,rev)
        if action=="window":
            require(isinstance(model,Project),"Archives store complete files")
            count=as_int(d.get("count",32),"number of weights",1,2048)
            return model.window(name_ok(d["tensor"]),d.get("index",0),count,
                        revision=rev,against=_revision(model,d.get("against","base")))
        if action=="compatibility":
            from . import trial
            require(isinstance(model,Project),"Use a tensor project for a storage family check")
            keys(d,["action","project"],["revision","run","inputs","runtime"])
            launch=d.get("run",False)
            require(type(launch)is bool,"Select a trial setting")
            if not launch:return trial.plan(model.model.path,trusted=self.trusted)
            engine=self._engine(_object(d["runtime"]),assets) if "runtime" in d else None
            return trial.run(model.model.path,scratch=self.root,expect=model.base_id,
                             trusted=self.trusted,runner=engine,inputs=d.get("inputs"))
        if action=="density":
            require(isinstance(model,Project),"Archives store complete files")
            against=_revision(model,d.get("against","base"))
            return self._atlas.scan(model,rev,against=against,match=d.get("match",""),
                                    groups=d.get("groups"))
        if action=="inspect":
            require(isinstance(model,Project),"Archives store complete files")
            against=d.get("against")
            if against is not None:_revision(model,against)
            return inspect_tensor(model,name_ok(d["tensor"]),rev,against=against,grid=32,top=12)
        if action=="diff":
            return model.compare(_revision(model,d["against"]),rev)
        if action=="preview":
            from .probe import preview
            engine=self._engine(_object(d["runtime"]),assets)
            return preview(model,rev,_object(d["inputs"]),engine,against=d.get("against","base"))
        if action=="grade":
            dest=_sub(_sub(folder,"reports"),d["name"],new=True)
            runtime=_object(d["runtime"])
            checker=self._engine(runtime,assets)
            result=evaluate(model,rev,_object(d["panel"]),checker)
            _write_result(dest,result,runtime)
            return _report(result)
        if action=="bake":
            dest=_sub(_sub(folder,"exports"),d["name"],new=True)
            recovery=d.get("with_recovery",False)
            require(type(recovery)is bool,"Choose a recovery setting")
            if d.get("weights_only")is True:
                require(not d.get("report"),"Do not attach a grade to an ungraded export")
                data=model.bake(rev,dest,weights_only=True,recovery=recovery)
            else:
                report,runtime=self._saved(folder,d["report"])
                def additional():
                    key=fingerprint(model.ledger,rev)
                    for name in _dirs(_sub(folder,"reports")):
                        if name==d["report"]:continue
                        other,settings=self._saved(folder,name)
                        body=other["payload"]
                        if body["panel"].get("split","test")!="test":continue
                        require(body["base"]==model.base_id,"Unrelated project report")
                        if fingerprint(model.ledger,body["revision"])==key:
                            yield other,self._engine(settings,assets)
                replay=ReplaySuite(model,rev,report,self._engine(runtime,assets),
                                   additional=additional())
                data=model.bake(rev,dest,evidence=report,replay=replay,recovery=recovery)
            from .rescue import info as recovery_info
            return dict(output=str(dest/"model"),receipt=str(dest/"receipt.json"),
                        recovery=recovery_info(dest) if recovery else None,
                        status=data["status"],model_id=data["model_id"],replayed=data["runtime_replay"],
                        tests=data.get("tests",{}).get("reports",[]))
        if action=="harvest":
            from .teacher import harvest,save_lessons
            dest=_sub(_sub(folder,"training"),d["name"],new=True)
            data=harvest(model,d["revisions"],_object(d["panel"]),
                         self._engine(_object(d["runtime"]),assets))
            return dict(output=str(dest),**save_lessons(data,dest))
        if action in ("campaign","freeze","confirm","progress","diagnose"):
            from .campaign import Campaign
            require(isinstance(model,Project),"Use a tensor project for grouped weight searches")
            name=d["name"]
            dest=inside(_sub(folder,"campaigns"),_slug(name),file=False)
            runtime=_object(d["runtime"])
            runner=self._engine(runtime,assets)
            if action=="campaign":
                study=Campaign(model,dest,_object(d["plan"]),_object(d["panel"]),runner,parent=rev,source_dir=assets)
                steps=as_int(d["steps"],"additional trials",0,4096)
                return dict(study.run(steps,on_trial=self._step,stop=self.pause.is_set,strategy=d.get("strategy","search")),cases=[
                  dict(id=c["id"],group=c.get("group","overall"),grade=c.get("grade","exact"))
                  for c in study.validation["cases"]])
            study=Campaign.reopen(model,dest,runner,source_dir=assets)
            if action=="diagnose":
                return study.diagnose(d["case"],focus=d.get("focus"),against=d.get("against"),
                                part=d.get("part"),metric=d.get("metric",False))
            if action=="freeze":return study.freeze()
            if action=="progress":
                return dict(study.run(0),effects=study.effects(),cases=[
                  dict(id=c["id"],group=c.get("group","overall"),grade=c.get("grade","exact"))
                  for c in study.validation["cases"]])
            report=study.confirm(_object(d["panel"]))
            target=_sub(_sub(folder,"reports"),d["report"],new=True)
            _write_result(target,report,runtime)
            return _report(report)
        raise WorkshopError("Unknown Workshop action")

    def _step(self,row):
        self.active=f"Measured {row['mask'][:64]}"

    def run(self,request):
        request=decode_forms(request)
        if request.get("action")=="format_json":return pretty(_object(request["plan"]))
        action=name_ok(request["action"])
        if action=="status":
            event=self.io_progress
            return dict(active=self.active,**({"transfer":event} if event is not None else {}))
        if action=="pause":
            self.pause.set()
            return dict(pausing=True)
        require(self.lock.acquire(blocking=False),"Another operation is running. Wait for it to finish.")
        try:
            self.active=action
            self.pause.clear()
            from .progress import observe
            with observe(lambda event:setattr(self,"io_progress",event)):
                return self._run(request)
        finally:
            self.io_progress=None
            self.active=""
            self.lock.release()
