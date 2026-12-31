"""Portable model commands shared by the source launcher and the installed CLI."""
from __future__ import annotations

import argparse
from pathlib import Path
import os

from .common import json_new,load,loads,pretty,require


def _model(p):
    p.add_argument("model",type=Path,help="checkpoint file, .wsp.json map or SafeTensors directory")
    _trust(p)


def _trust(p):
    p.add_argument("--trusted",action="store_true",help="allow a trusted .pt state dict or HDF5/Keras file")


def _history(p):
    _model(p)
    p.add_argument("history",type=Path,help="edit history directory")


def _revision(p):
    _history(p)
    p.add_argument("revision",help="full revision ID or a unique prefix of at least 8 characters")


def _runtime(p,required=True):
    g=p.add_mutually_exclusive_group(required=required)
    g.add_argument("--runner",type=Path,help="built-in runtime settings JSON")
    g.add_argument("--process",nargs=argparse.REMAINDER,help="trusted executable and its arguments, always last")
    p.add_argument("--timeout",type=float,default=300,help="seconds per external process call")


def add_commands(sub):
    def cmd(name,description):
        p=sub.add_parser(name,help=description,description=description,allow_abbrev=False)
        p.set_defaults(portable=True)
        return p
    from .workspace import commands as workspace_commands
    workspace_commands(cmd("workspace","save, check or open a private Studio workspace ZIP"))
    from .environment import commands as environment_commands
    environment_commands(cmd("kit","prepare, verify or install a host-specific offline environment"))
    from .chain import commands as chain_commands
    chain_commands(cmd("chain","replay Live Surgery across checkpoint, batch and repeat dimensions"))
    p=cmd("studio","open the local Workshop dashboard in your browser")
    p.add_argument("folder",nargs="?",type=Path,default=Path(os.environ.get("NEURON_WORKSHOP_WORKSPACE") or Path.home()/"NeuronWorkshop"/"Workspace"))
    p.add_argument("--inputs",type=Path,help="optional separate folder of model inputs")
    p.add_argument("--port",type=int,default=0,help="loopback port, default selects a free one")
    p.add_argument("--no-open",action="store_true",help="print a private local link without launching a browser")
    _trust(p)
    p.add_argument("--engine",help="session name for an explicitly trusted local inference program")
    p.add_argument("--timeout",type=float,default=300,help="seconds per external process call")
    p.add_argument("--process",nargs=argparse.REMAINDER,help="trusted engine command for --engine, always last")
    from .readiness import BACKENDS
    p=cmd("try-tool","replay a supplied library example in a temporary verified copy")
    p.add_argument("module",help="module name or alias from the Tool library")
    p.add_argument("--show",action="store_true",help="show the test source and exact target without running it")
    p.add_argument("--timeout",type=int,default=600,help="maximum replay seconds")
    p=cmd("review-plan","inspect a tool graph and requested inputs without executing it")
    p.add_argument("plan",type=Path)
    p=cmd("run-plan","run a trusted local library plan and prepare a model-bound recipe")
    _revision(p)
    p.add_argument("plan",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--assets",type=Path,help="base for relative files, defaults to plan folder")
    p.add_argument("--variables",type=Path,help="JSON overrides for declared parameter defaults")
    p.add_argument("--allow-tools",action="store_true",required=True,help="execute trusted plan code with your permissions")
    p.add_argument("--stage",action="store_true",help="also create a reversible revision from the numeric results")
    p=cmd("doctor","inventory runtimes and optionally test actual imports in a child process")
    p.add_argument("--probe",choices=tuple(BACKENDS),action="append",help="load a runtime, repeat to combine")
    p.add_argument("--audit",action="store_true",help="import all trusted Workshop modules and installed backends")
    p.add_argument("--timeout",type=float,default=300,help="seconds for the entire child process")
    first=cmd("first-run","train, trial, reject a bad edit, bake and undo on CPU")
    first.add_argument("output",type=Path,help="new experiment directory")
    p=cmd("check-model","plan or execute a disposable edit, native export and recovery check")
    _model(p)
    p.add_argument("--tensor",action="append",help="specific tensor, repeat for more. Default samples each storage family")
    p.add_argument("--run",action="store_true",help="enable writing to a temporary folder for the full check")
    p.add_argument("--scratch",type=Path,help="existing working directory outside the model")
    p.add_argument("--member-mib",type=int,default=256,help="read budget for one sampled virtual member")
    p.add_argument("--inputs",type=Path,help="optional ungraded runtime input JSON, use with --runner or --process")
    p.add_argument("--out",type=Path)
    _runtime(p,False)
    p=cmd("inspect","list exact weight names, shapes, storage types and restrictions")
    _model(p)
    p.add_argument("--match",default="",help="substring of a tensor name")
    p.add_argument("--hash",action="store_true",help="also read and identify the full model")
    p.add_argument("--out",type=Path)
    p=cmd("window","read a small interval from a tensor or compare two saved revisions")
    _model(p)
    p.add_argument("tensor")
    p.add_argument("--index",default="0",help="zero-based flat index or coordinate list in JSON")
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--history",type=Path)
    p.add_argument("--revision",default="base")
    p.add_argument("--against",default="base")
    p.add_argument("--read-mib",type=int,default=64)
    p=cmd("link-strata","copy a drafter and its matched vector codebook into a new folder")
    p.add_argument("drafter",type=Path)
    p.add_argument("base",type=Path,help="matched base .strata with the vector table")
    p.add_argument("output",type=Path)
    p=cmd("init","pin a model and its sidecars in a new history")
    _history(p)
    p=cmd("mirror","read an external model into an editable project or rebuild a native checkpoint")
    p.add_argument("model",type=Path,help="native file or dedicated model folder")
    p.add_argument("folder",type=Path,help="two linked histories, array and native")
    p.add_argument("--name",required=True,help="name and version of the external format contract")
    p.add_argument("--revision",help="rebuild a native candidate from this tensor revision")
    p.add_argument("--scratch",type=Path)
    p.add_argument("--timeout",type=float,default=300)
    p.add_argument("--codec",required=True,nargs=argparse.REMAINDER,help="trusted reader/writer command, always last")
    p=cmd("signature","select a small set of cases that distinguishes checkpoint grades")
    _history(p)
    p.add_argument("output",type=Path)
    p.add_argument("reports",nargs="+",type=Path,help="reports on the same training or validation panel")
    p.add_argument("--include",action="append",help="only include these revisions, one per --include")
    p.add_argument("--errors",type=int,default=0)
    p.add_argument("--erasures",type=int,default=0)
    p.add_argument("--nodes",type=int,default=100000)
    p.add_argument("--scratch",type=Path)
    _runtime(p,required=False)
    p=cmd("identify","replay a verified behavioral signature on a checkpoint or enter graded bits")
    p.add_argument("signature",type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--bits",help="observed 0, 1 and ? in signature ID order")
    g.add_argument("--model",type=Path,help="a file or dedicated model directory")
    p.add_argument("--archive",action="store_true",help="preserve arbitrary complete artifact using a temporary archive")
    p.add_argument("--scratch",type=Path)
    _trust(p)
    _runtime(p,required=False)
    p=cmd("pin-media","verify media under one folder and add content hashes to a case panel")
    p.add_argument("assets",type=Path)
    p.add_argument("panel",type=Path)
    p.add_argument("output",type=Path)
    p=cmd("reserve","fingerprint training or validation inputs for an edit")
    p.add_argument("panel",type=Path)
    p.add_argument("output",type=Path)
    p=cmd("capture","record structural edits from another runtime or training tool")
    _history(p)
    p.add_argument("candidate",type=Path,help="edited file or a dedicated model directory")
    p.add_argument("--parent",default="base")
    p.add_argument("--label",default="structural edit")
    p.add_argument("--reserve",type=Path,help="input fingerprints from the reserve command")
    p=cmd("stage-batch","stage a JSON list of independent recipes against one parent")
    _history(p)
    p.add_argument("plans",type=Path)
    p.add_argument("--parent",default="base")
    p=cmd("stage","record an edit recipe, leaving the base unchanged")
    _history(p)
    p.add_argument("recipe",type=Path)
    p.add_argument("--parent",default="base")
    p=cmd("compact-onnx","compare compact graph candidates with exact constant reconstruction")
    _history(p)
    p.add_argument("plan",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--parent",default="base")
    p.add_argument("--scratch",type=Path)
    p=cmd("pack-onnx","plan and stage a mixed precision graph inside a structural archive")
    _history(p)
    p.add_argument("plan",type=Path,help="selected constants and storage bounds")
    p.add_argument("--out",type=Path,help="new report file including every evaluated choice")
    p.add_argument("--parent",default="base")
    p.add_argument("--scratch",type=Path)
    p=cmd("grow","append donor channels and update a SafeTensors architecture in a structural archive")
    _history(p)
    p.add_argument("donor",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("--parent",default="base")
    p.add_argument("--scratch",type=Path,help="space for temporarily rebuilt model weights")
    p=cmd("signals","capture stable layer observations on independent fit and check events")
    _revision(p)
    p.add_argument("plan",type=Path,help="JSON with cases, layers and optional repeat settings")
    p.add_argument("output",type=Path,help="new recording directory")
    p.add_argument("--scratch",type=Path)
    _runtime(p)
    p=cmd("pair-signals","align recorded signals by event and generate a wiring plan")
    p.add_argument("host",type=Path)
    p.add_argument("donor",type=Path)
    p.add_argument("plan",type=Path,help="named paired layer and weight roles")
    p.add_argument("output",type=Path)
    p.add_argument("--different-inputs",action="store_true",help="allow different representations of a matched event")
    p=cmd("combine","build a single native stack with several original weight blocks at each depth")
    p.add_argument("plan",type=Path,help="JSON with streams and layers")
    p.add_argument("output",type=Path)
    _trust(p)
    p=cmd("crossfit","train only cross-stream entries on separate fitting and validation sets")
    _revision(p)
    p.add_argument("layout",type=Path)
    p.add_argument("training",type=Path)
    p.add_argument("validation",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--settings",type=Path,help="JSON keyword settings for fit()")
    p=cmd("influence","measure pairwise responses after changing one input stream at a time")
    _revision(p)
    p.add_argument("layout",type=Path)
    p.add_argument("examples",type=Path,help="NPZ with input.NAME arrays")
    p.add_argument("--against",default="base")
    p.add_argument("--shift",type=int,action="append")
    p.add_argument("--epsilon",type=float,default=1e-6)
    p=cmd("crosslink","stage cross-block weights or prepare a group search for a woven model")
    _history(p)
    p.add_argument("layout",type=Path)
    p.add_argument("links",type=Path)
    p.add_argument("--parent",default="base")
    p.add_argument("--groups",type=Path,help="only write a Campaign plan to a new file")
    p=cmd("spectrum","prepare or stage singular bands on named weights and gate offsets")
    _history(p)
    p.add_argument("settings",type=Path,help="gate and band definitions in JSON")
    p.add_argument("--parent",default="base")
    p.add_argument("--prepare",type=Path,help="write recipe and switch plan without staging")
    p.add_argument("--max-elements",type=int,default=1<<25)
    p=cmd("wire","find channel matches on separate paired activations and create a group plan")
    _history(p)
    p.add_argument("donor",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("output",type=Path,help="new directory for wiring and group JSON")
    p.add_argument("--parent",default="base")
    p=cmd("graft","stage connected donor channels with named weights, cross-width maps and guards")
    _history(p)
    p.add_argument("donor",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("--parent",default="base")
    p.add_argument("--out",type=Path,help="optional new JSON report filename")
    p=cmd("lora","preview or stage static PEFT adapters and Workshop factors")
    _history(p)
    p.add_argument("adapter",type=Path)
    p.add_argument("--map",type=Path,help="JSON target map")
    p.add_argument("--parent",default="base")
    p.add_argument("--strength",type=float,default=1.)
    p.add_argument("--preview",action="store_true",help="check factor assignment without staging a revision")
    p.add_argument("--expect",help="require an exact match to a preview plan_sha256")
    p.add_argument("--scale",type=float,help="for a standalone file without any scaling metadata")
    p=cmd("seal","prepare byte patches from the matching Workshop bake")
    _revision(p)
    p.add_argument("baked",type=Path)
    p.add_argument("output",type=Path)
    p=cmd("delivery","reconstruct or reverse a verified set of model files")
    p.add_argument("source",type=Path,help="input folder or one source file")
    p.add_argument("folder",type=Path,help="sealed update with delivery.json")
    p.add_argument("output",type=Path,help="new folder")
    p.add_argument("--sha256",required=True,help="SHA-256 of delivery.json")
    p.add_argument("--reverse",action="store_true")
    p=cmd("make-delta","create one reversible binary transformation without grading")
    p.add_argument("original",type=Path)
    p.add_argument("final",type=Path)
    p.add_argument("output",type=Path,help="new .nwd file")
    p=cmd("apply-delta","apply or reverse one verified .nwd file")
    p.add_argument("source",type=Path)
    p.add_argument("patch",type=Path)
    p.add_argument("output",type=Path,help="new file")
    p.add_argument("--sha256",required=True,help="SHA-256 of the patch")
    p.add_argument("--reverse",action="store_true")
    p=cmd("from-pocket","replay a Pocket notebook against the original file into a new history")
    p.add_argument("model",type=Path,help="original SafeTensors, NPY or binary map file")
    p.add_argument("notebook",type=Path)
    p.add_argument("history",type=Path,help="new history directory")
    p=cmd("forecast","preview distinct stored outcomes for a sparse direction on a model")
    _revision(p)
    p.add_argument("plan",type=Path,help="direction and strengths as a JSON document")
    p.add_argument("--detail",type=int,default=4096,help="maximum number of per-coordinate result cells")
    p.add_argument("--stage-index",type=int,help="stage one verified outcome by its zero-based index")
    p.add_argument("--out",type=Path,help="new report JSON")
    p=cmd("screen-path","share activation computations across edited candidates in a declared dense path")
    _revision(p)
    p.add_argument("plan",type=Path)
    p.add_argument("validation",type=Path)
    p.add_argument("--stage",action="store_true",help="save only the selected and replayed revision")
    p.add_argument("--check-all",action="store_true",help="audit predictions with direct dense passes")
    p.add_argument("--out",type=Path,help="new report JSON")
    p=cmd("transmission","trace complete linear paths and measure adjacent connections separately")
    _revision(p)
    p.add_argument("plan",type=Path,help="maps and ordered route lists")
    p.add_argument("--out",type=Path,help="new report JSON")
    p=cmd("to-pocket","export sparse checkpoints for the offline single-file browser editor")
    _revision(p)
    p.add_argument("output",type=Path,help="new .pocket.json file")
    p.add_argument("--also",action="append",default=[],help="additional branch tip, repeat as needed")
    p=cmd("carry","package one branch with the base or a completed bake for transfer")
    _revision(p)
    p.add_argument("output",type=Path)
    p.add_argument("--baked",type=Path,help="include a finished model and exact original recovery data")
    p.add_argument("--scratch",type=Path)
    p=cmd("check-transfer","verify transferred weights and history")
    p.add_argument("folder",type=Path)
    _trust(p)
    p=cmd("resume","restore the exact base and history from a transfer to a fresh folder")
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--scratch",type=Path)
    _trust(p)
    p=cmd("branch","copy the selected revision and its ancestry without the base or sibling trials")
    p.add_argument("history",type=Path)
    p.add_argument("revision")
    p.add_argument("output",type=Path)
    p=cmd("history","list the edit tree and optionally check compressed payloads")
    p.add_argument("history",type=Path)
    p.add_argument("--deep",action="store_true")
    p=cmd("layer-map","compare exact stored activity, concentration and row changes by layer")
    _revision(p)
    p.add_argument("--against",default="base",help="original weights or a sibling checkpoint")
    p.add_argument("--also",action="append",default=[],help="additional revision to compare with the same reference")
    p.add_argument("--match",default="",help="literal substring in tensor names")
    p.add_argument("--groups",type=Path,help="JSON mapping exact tensor names to layer labels")
    p.add_argument("--out",type=Path)
    p=cmd("survey","measure stored weight density, active rows, changed coordinates and new zeros")
    _revision(p)
    p.add_argument("--against",help="another checkpoint or base")
    p.add_argument("--match",default="",help="substring of weight names")
    p.add_argument("--top",type=int,default=8)
    p.add_argument("--out",type=Path)
    p=cmd("diff","compare any two revisions, including siblings")
    _history(p)
    p.add_argument("before")
    p.add_argument("after")
    p=cmd("review-answers","resume independently restarted answer revisions on training prompts")
    _revision(p)
    p.add_argument("panel",type=Path)
    p.add_argument("folder",type=Path,help="resumable private journal")
    p.add_argument("--output",type=Path,help="export lessons once all restarts are complete")
    p.add_argument("--steps",type=int,default=128)
    p.add_argument("--seconds",type=float)
    p.add_argument("--attempts",type=int,default=3)
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--minimum",type=int,default=2)
    p.add_argument("--blind",action="store_true",help="provide earlier answers without grade feedback")
    p.add_argument("--scratch",type=Path)
    _runtime(p)
    p=cmd("harvest","collect confirmed answer alternatives and preference pairs on training inputs")
    _history(p)
    p.add_argument("panel",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("revisions",nargs="+",help="base or one or more checkpoint IDs")
    p.add_argument("--minimum",type=int,default=2)
    p.add_argument("--scratch",type=Path)
    _runtime(p)
    p=cmd("bias","shift a vector by explicit index and verify each stored movement")
    _history(p)
    p.add_argument("target")
    p.add_argument("deltas",help="comma-separated index:delta list")
    p.add_argument("--parent",default="base")
    p=cmd("merge-models","combine mapped task directions from multiple donor models")
    _history(p)
    p.add_argument("plan",type=Path)
    p.add_argument("--parent",default="base")
    p.add_argument("--scratch",type=Path)
    p=cmd("preference","fit one-step categorical preference pairs and verify protected choices")
    _history(p)
    p.add_argument("target",help="readout tensor")
    p.add_argument("samples",type=Path,help="NPZ with features, chosen, rejected and matching _val fields")
    p.add_argument("--parent",default="base")
    p.add_argument("--bias")
    p.add_argument("--transpose",action="store_true")
    p.add_argument("--rank",type=int)
    p.add_argument("--beta",type=float,default=.1)
    p.add_argument("--steps",type=int,default=64)
    p.add_argument("--max-norm",type=float,default=1.)
    p.add_argument("--max-drift",type=float,default=1.e-5)
    p=cmd("fit","fit a protected low-rank correction and validate after storage rounding")
    _history(p)
    p.add_argument("target",help="linear projection tensor")
    p.add_argument("samples",type=Path,help="NPZ or SafeTensors with X, Y_delta, X_val, Y_val and protect")
    p.add_argument("--parent",default="base")
    p.add_argument("--transpose",action="store_true")
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--ridge",type=float,default=.01)
    p.add_argument("--max-drift",type=float,default=1.e-5)
    p.add_argument("--min-gain",type=float,default=0.)
    p.add_argument("--max-worsened",type=int,default=0)
    p=cmd("repair-votes","recover readout gains and protect decisions across multiple group layouts")
    _history(p)
    p.add_argument("plan",type=Path)
    p.add_argument("--parent",default="base")
    p=cmd("repair-head","fit a recorded linear head with protected states and independent checks")
    _history(p)
    p.add_argument("recording",type=Path)
    p.add_argument("settings",type=Path,help="JSON target, layer, labels, protect, optional projection settings")
    p.add_argument("--parent",default="base")
    p=cmd("fit-head","fit and stage a protected linear readout from a training NPZ")
    _history(p)
    p.add_argument("target",help="tensor name")
    p.add_argument("samples",type=Path,help="NPZ with features and classes and optional anchors")
    p.add_argument("--parent",default="base")
    p.add_argument("--transpose",action="store_true")
    p.add_argument("--bias",help="tensor name of the fixed bias")
    p.add_argument("--margin",type=float,default=.25)
    p.add_argument("--passes",type=int,default=40)
    p.add_argument("--max-drift",type=float,default=1.e-5)
    p=cmd("campaign","try and resume grouped edits on a validation panel")
    _history(p)
    p.add_argument("plan",type=Path)
    p.add_argument("validation",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--parent",default="base")
    p.add_argument("--steps",type=int,default=1,help="maximum additional trials")
    p.add_argument("--strategy",choices=["search","credit"],default="search",
                   help="search for higher quality or reduce joint binary-credit uncertainty")
    p.add_argument("--seconds",type=float,help="soft time limit between completed trials")
    p.add_argument("--freeze",action="store_true",help="lock one eligible measured winner")
    p.add_argument("--effects",action="store_true",help="include paired switch comparisons")
    p.add_argument("--scratch",type=Path)
    _runtime(p)
    p=cmd("diagnose","trace one validation question through measured switch combinations")
    _history(p)
    p.add_argument("folder",type=Path)
    p.add_argument("case",help="validation case ID")
    p.add_argument("--focus",help="measured switch mask, default most recent stable trial")
    p.add_argument("--against",help="comparison mask, default all off")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--part",type=int,help="zero-based function test or item index")
    g.add_argument("--metric",action="store_true",help="compare negative worst observed error")
    p.add_argument("--limit",type=int,default=20)
    p.add_argument("--source-dir",type=Path,help="original recipe directory for relative edit inputs")
    _runtime(p)
    p=cmd("confirm","open a disjoint final test panel for an already frozen search")
    _history(p)
    p.add_argument("folder",type=Path)
    p.add_argument("panel",type=Path)
    p.add_argument("--source-dir",type=Path,help="original recipe directory for relative edit inputs")
    p.add_argument("--scratch",type=Path)
    _runtime(p)
    p=cmd("prefix-probe","compare real decoder cache reuse with full prompt processing")
    _revision(p)
    p.add_argument("cases",type=Path,help="JSON array of id, draft and final prompt records")
    p.add_argument("output",type=Path,help="new JSON timing report")
    p.add_argument("--max-tokens",type=int,default=8)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--reserve",type=int,default=1)
    p.add_argument("--tolerance",type=float,default=1.e-5)
    p.add_argument("--device",default="cpu")
    p.add_argument("--scratch",type=Path)
    p=cmd("challenge","create a repeatable code, math, planning and memory panel")
    variant=p.add_mutually_exclusive_group()
    variant.add_argument("--stress",action="store_true",help="include long retrieval, multi-step and item checks")
    variant.add_argument("--fixed",action="store_true",help="40 fixed exercises, validation only. Supports --batch, --repeats, --group")
    p.add_argument("output",type=Path)
    p.add_argument("--split",choices=["train","validation","test"],default="validation")
    p.add_argument("--seed",type=int,default=8741)
    p.add_argument("--difficulty",type=int,default=2)
    p.add_argument("--size",type=int,default=6,help="examples per non-code task")
    p.add_argument("--group",action="append",help="only include this group, repeat as needed")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--batch",type=int,action="append",help="batch size, repeat as needed")
    p=cmd("ab","compare any two model files or dedicated directories on the same questions")
    p.add_argument("left",type=Path)
    p.add_argument("right",type=Path)
    p.add_argument("panel",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--left-runner",required=True,type=Path)
    p.add_argument("--right-runner",type=Path,help="defaults to the left runtime")
    p.add_argument("--scratch",type=Path)
    _trust(p)
    p=cmd("intervene","test hidden states on two revisions with readback and self-copy controls")
    _revision(p)
    p.add_argument("plan",type=Path)
    p.add_argument("--runner",type=Path,required=True,help="dense, ONNX or local causal transformer settings")
    p.add_argument("--against",default="base")
    p.add_argument("--out",type=Path)
    p.add_argument("--scratch",type=Path)
    p=cmd("preview","compare inputs on two checkpoints without grades or a bake")
    _revision(p)
    p.add_argument("inputs",type=Path,help="JSON object with inputs, batch_size and repeats")
    p.add_argument("--against",default="base")
    p.add_argument("--scratch",type=Path)
    _runtime(p)
    p=cmd("evaluate","compare a branch to every ancestor with repeated runs")
    _revision(p)
    p.add_argument("panel",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--scratch",type=Path,help="parent directory with space for a temporary model")
    _runtime(p)
    p=cmd("parity","compare the same evaluation across runtimes, devices or repeated trials")
    p.add_argument("reference",type=Path,help="earlier complete evidence JSON")
    p.add_argument("trial",type=Path,help="second complete evidence JSON")
    p.add_argument("--detail",type=int,default=24,help="maximum number of first-difference examples")
    p.add_argument("--out",type=Path,help="unused path for the comparison JSON")
    p=cmd("audit-grades","review hidden losses, incomplete answers and related cases without rerunning inference")
    p.add_argument("evidence",type=Path,help="complete evaluation JSON")
    p.add_argument("--policy",type=Path,help="JSON wording forms, groups or alternatives. Omit for suggested English forms")
    p.add_argument("--detail",type=int,default=24,help="maximum number of case examples")
    p.add_argument("--show-answers",action="store_true",help="include matched answer excerpts in this private review")
    p.add_argument("--out",type=Path,help="new file for the diagnostic JSON")
    p.add_argument("--panel-out",type=Path,help="new private validation-only panel with added alternatives")
    p=cmd("regrade","recompute a recorded grade and show failures without running a model")
    p.add_argument("evidence",type=Path)
    p=cmd("bake","write a standalone model into a fresh directory and verify it")
    _revision(p)
    p.add_argument("output",type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--evidence",type=Path,help="passing test report. Supply the same runner for fresh replay.")
    g.add_argument("--weights-only",action="store_true",help="explicitly export an ungraded research checkpoint")
    p.add_argument("--guard",action="append",type=Path,default=[],metavar="REPORT",
       help="also verify and replay this other test of the same weights and runtime. Repeat as needed.")
    _runtime(p,False)
    p.add_argument("--with-recovery",action="store_true",
      help="include private, reversible patches to recreate every original file without history")
    for name,description in (("verify-recovery","check reverse patches against a pinned receipt"),
                             ("restore-original","recover original files from a self-contained bake")):
        p=cmd(name,description)
        p.add_argument("baked",type=Path)
        if name=="restore-original":p.add_argument("output",type=Path)
        p.add_argument("--sha256",required=True,help="recovery index pin saved when the model was baked")
    p=cmd("verify-bake","reopen exported files and confirm their identity")
    p.add_argument("baked",type=Path)
    _trust(p)
    p=cmd("undo","recover original tensors into a new directory from a bake and its history")
    p.add_argument("baked",type=Path)
    p.add_argument("--to",default="base",help="ancestor to restore from the current branch")
    p.add_argument("history",type=Path)
    p.add_argument("output",type=Path)
    _trust(p)


def _resolve(project,selector):
    if selector=="base":
        return selector
    require(len(selector)>=8 and all(k in "0123456789abcdef"for k in selector),
            "Expected base or an unambiguous revision ID of at least 8 hex characters")
    ids=[p.name for p in (project.root/"revisions").iterdir()if p.name.startswith(selector)]
    require(len(ids)==1,"Revision missing or ambiguous")
    return ids[0]


def runner(args):
    from .runners import Process,runner_from_config
    if args.process:
        return Process(args.process,timeout=args.timeout)
    require(args.runner is not None,"Pass --runner settings.json or --process executable ...")
    return runner_from_config(load(args.runner),trusted=args.trusted,assets=args.runner.resolve().parent)


def doctor(*,check=(),audit=False,timeout=300):
    from .readiness import inventory,probe
    result=inventory()
    if check or audit:
        selected=list(check)
        if audit:
            selected+= [k for k,v in result["distributions"].items() if v and k not in selected]
        result["imports"]=probe(selected,workshop=audit,timeout=timeout)
    return result


def _brief(report):
    return {key:val for key,val in report.items() if key not in ("cases","chain")}


def execute(args):
    op=args.action
    if op in ("verify-recovery","restore-original"):
        from .rescue import verify,restore
        if op=="verify-recovery":
            return verify(args.baked,sha256=args.sha256)
        return restore(args.baked,args.output,sha256=args.sha256)
    if op=="check-model":
        from . import trial
        options=dict(names=args.tensor,trusted=args.trusted,max_bytes=args.member_mib<<20)
        if args.run:
            rt=runner(args) if args.runner is not None or args.process is not None else None
            data=trial.run(args.model,runner=rt,inputs=load(args.inputs) if args.inputs else None,
                           scratch=args.scratch,**options)
        else:
            require(not any((args.process is not None,args.runner,args.scratch,args.inputs)),
                    "Use --run to check a runtime or select scratch")
            data=trial.plan(args.model,**options)
        if args.out:
            json_new(args.out,data)
            return dict(saved=str(args.out),executed=data["executed"],passed=data["passed"])
        return data
    if op=="workspace":
        from .workspace import execute as exchange_workspace
        return exchange_workspace(args)
    if op=="kit":
        from .environment import execute as setup
        return setup(args)
    if op=="chain":
        from .chain import execute as chain
        return chain(args)
    if op=="studio":
        from .server import serve
        from .runners import Process
        require((args.engine is None)==(args.process is None),"Use --engine NAME with --process PROGRAM and its arguments")
        engines={args.engine:Process(args.process,timeout=args.timeout)} if args.process is not None else {}
        return serve(args.folder,inputs=args.inputs,trusted=args.trusted,port=args.port,launch=not args.no_open,engines=engines)
    if op=="try-tool":
        from .proof import describe,exercise
        result=describe(args.module) if args.show else exercise(args.module,timeout=args.timeout)[0]
        if not args.show and result["status"]!="passed":
            raise ValueError(result["status"]+" for "+result["test"]+". "+result["message"])
        return result
    if op=="review-plan":
        from .workbench import review
        return review(args.plan)
    if op=="make-delta":
        from .delivery import build_delta
        return build_delta(args.original,args.final,args.output)
    if op=="apply-delta":
        from .delivery import apply_delta
        return apply_delta(args.source,args.patch,args.output,sha256=args.sha256,reverse=args.reverse)
    if op=="delivery":
        from .delivery import install
        return install(args.source,args.folder,args.output,sha256=args.sha256,reverse=args.reverse)
    if op=="combine":
        from .weave import build
        return build(args.plan,args.output,trusted=args.trusted)
    if op=="pin-media":
        from .media import pin_panel
        from .partition import clusters
        spec=pin_panel(args.assets,load(args.panel))
        json_new(args.output,spec)
        return dict(output=str(args.output),questions=len(spec["cases"]),sources=len(clusters(spec)))
    if op=="reserve":
        from .partition import from_panel
        result=from_panel(args.panel)
        json_new(args.output,result)
        return dict(output=str(args.output),counts={k:len(v)for k,v in result.items()})
    if op=="challenge":
        from wsp_tools.wsp_bench import challenge
        from wsp_tools.wsp_stress_bench_v2 import stress
        if args.fixed:
            from wsp_tools.wsp_bench_hard import fixed_panel
            require((args.split,args.seed,args.size,args.difficulty)==("validation",8741,6,2),
                    "Fixed exercises cannot be randomized, resized or used as a fresh test")
            data=fixed_panel(groups=args.group,repeats=args.repeats,batches=args.batch or [1,4])
        else:
            data=(stress if args.stress else challenge)(split=args.split,seed=args.seed,size=args.size,difficulty=args.difficulty,
                       groups=args.group,repeats=args.repeats,batches=args.batch or [1,4])
        json_new(args.output,data)
        return dict(output=str(args.output),questions=len(data["cases"]),split=args.split)
    if op=="ab":
        from wsp_tools.wsp_native_ab import compare
        from .runners import runner_from_config
        require(not args.out.exists(),"Choose a new report file")
        left=runner_from_config(load(args.left_runner),trusted=args.trusted,assets=args.left_runner.resolve().parent)
        right=runner_from_config(load(args.right_runner),trusted=args.trusted,assets=args.right_runner.resolve().parent)if args.right_runner else left
        report=compare(args.left,args.right,args.panel,left,right,scratch=args.scratch)
        json_new(args.out,report)
        summary=_brief(report["summary"])
        if summary["losses"]or summary["review"]:
            print(pretty(summary),end="")
            raise SystemExit(2)
        return summary
    if op=="mirror":
        from .exchange import mirror
        flow=mirror(args.model,args.folder,args.name,args.codec,timeout=args.timeout,
                    scratch=args.scratch,create=args.revision is None)
        out=dict(workspace=str(flow.root),model=str(flow.tensors.model.path),
                 history=str(flow.tensors.root),native_history=str(flow.native.root),
                 weights=len(flow.tensors.model.slots),id=flow.id)
        if args.revision is not None:
            rev=_resolve(flow.tensors,args.revision)
            out.update(tensor_revision=rev,native_revision=flow.link(rev))
        return out
    if op=="pair-signals":
        from .signals import pair
        return pair(args.host,args.donor,args.plan,args.output,different_inputs=args.different_inputs)
    if op=="identify":
        import tempfile
        from workshop_lab.storage.fingerprint import diagnose,identify
        from .history import Project as Model
        from .archive import ArchiveProject as Structural
        info=load(args.signature,limit=512<<20)
        if args.bits is not None:
            require(not args.process and not args.runner and not args.archive,"Use a model for runtime identification")
            return diagnose(info,args.bits)
        with tempfile.TemporaryDirectory(dir=args.scratch,prefix="nw-identify-")as t:
            path=Path(t)/"history"
            if args.archive:j=Structural(args.model,path)
            else:j=Model(args.model,path,trusted=args.trusted)
            return identify(j,info,runner(args),scratch=args.scratch)
    if op=="from-pocket":
        from .pocket import import_book
        return import_book(args.model,args.notebook,args.history)
    if op=="doctor":
        return doctor(check=args.probe or (),audit=args.audit,timeout=args.timeout)
    if op=="first-run":
        from .lesson import first_run
        return first_run(args.output)
    from .history import Project,Ledger,undo,verify_bake
    if op=="window":
        from .window import sample
        from .formats import open_model
        source=Project(args.model,args.history,trusted=args.trusted,create=False)if args.history else open_model(args.model,trusted=args.trusted)
        pick=lambda k:_resolve(source,k)if args.history else k
        return sample(source,args.tensor,loads(args.index),args.count,revision=pick(args.revision),
                      against=pick(args.against),max_bytes=args.read_mib<<20)
    if op=="link-strata":
        from .strata import pair_codebook
        return pair_codebook(args.drafter,args.base,args.output)
    if op=="inspect":
        from .formats import open_model
        model=open_model(args.model,trusted=args.trusted)
        data=model.inspect()
        data["items"]=[r for r in data["items"] if args.match.lower() in r["name"].lower()]
        if args.hash:
            data["snapshot"]=model.snapshot()
        if args.out:
            json_new(args.out,data)
            return dict(saved=str(args.out),shown=len(data["items"]))
        return data
    from .archive import ArchiveLog,ArchiveProject,verify_archive,undo_archive,TYPE
    archive=hasattr(args,"history") and (args.history/"archive.json").is_file()
    if op=="check-transfer":
        from .carry import check
        checked=check(args.folder,trusted=args.trusted)
        return dict(checked,contents=len(checked["contents"]))
    if op=="resume":
        from .carry import resume
        return resume(args.folder,args.output,trusted=args.trusted,scratch=args.scratch)
    if op=="branch":
        from .branch import export_branch
        ledger=ArchiveLog(args.history)if archive else Ledger(args.history)
        return export_branch(ledger,_resolve(ledger,args.revision),args.output)
    if op=="history":
        l=ArchiveLog(args.history) if archive else Ledger(args.history)
        return dict(base=l.base_id,branches=l.list(deep=args.deep))
    if op=="parity":
        from .parity import compare_reports
        report=compare_reports(args.reference,args.trial,detail=args.detail)
        if args.out is not None:json_new(args.out,report)
        return report
    if op=="audit-grades":
        from .rubric import audit_grades
        policy=load(args.policy) if args.policy is not None else None
        if args.policy is not None:require(type(policy)is dict,"Supply a JSON object for the wording rules")
        targets=[p.resolve()for p in (args.out,args.panel_out)if p is not None]
        require(len(targets)==len(set(targets)) and not any(p.exists()for p in targets),
                "Supply distinct unused paths for the diagnostic and panel")
        value=audit_grades(args.evidence,policy,detail=args.detail,
                           include_answers=args.show_answers,include_panel=args.panel_out is not None)
        if args.panel_out is not None:json_new(args.panel_out,value.pop("validation_panel"))
        if args.out is not None:json_new(args.out,value)
        return value
    if op=="regrade":
        from .evaluation import check_evidence
        return _brief(check_evidence(args.evidence)[1])
    if op=="verify-bake":
        if load(args.baked/"receipt.json",limit=512<<20).get("type")==TYPE:
            return verify_archive(args.baked)[0]
        return verify_bake(args.baked,trusted=args.trusted)[0]
    if op=="undo":
        if archive:
            return undo_archive(args.baked,args.history,args.output,to=_resolve(ArchiveLog(args.history),args.to))
        return undo(args.baked,args.history,args.output,trusted=args.trusted,
                    to=_resolve(Ledger(args.history),args.to))
    if op=="compact-onnx":
        from workshop_lab.device.lossless import stage_compact
        require(args.out is None or not args.out.exists(),"Choose a new report filename")
        j=ArchiveProject(args.model,args.history)
        info=stage_compact(j,args.plan,parent=_resolve(j,args.parent),scratch=args.scratch)
        if args.out:json_new(args.out,info)
        if info["revision"]is None:
            print(pretty(info),end="")
            raise SystemExit(2)
        return info
    if op=="pack-onnx":
        from wsp_tools.mixed_quant_export import stage_mixed
        require(args.out is None or not args.out.exists(),"Choose a new report filename")
        j=ArchiveProject(args.model,args.history)
        data=stage_mixed(j,args.plan,parent=_resolve(j,args.parent),scratch=args.scratch)
        if args.out:json_new(args.out,data)
        return dict(revision=data["revision"],report=_brief({k:v for k,v in data["report"].items()if k!="options"}))
    if op=="grow":
        from .resize import stage_growth
        j=ArchiveProject(args.model,args.history)
        return stage_growth(j,args.donor,args.plan,parent=_resolve(j,args.parent),
                            temp_dir=args.scratch,trusted=args.trusted)
    if op=="capture":
        j=ArchiveProject(args.model,args.history)
        reserved=load(args.reserve)if args.reserve is not None else {}
        require(type(reserved)is dict and set(reserved)<={"exclude","validation"},"Pass input fingerprints")
        rev=j.stage(args.candidate,parent=_resolve(j,args.parent),label=args.label,**reserved)
        return j.verify(rev)
    if archive:
        require(op not in ("run-plan","lora","init","stage","graft","wire","crosslink","crossfit","influence","spectrum","campaign","diagnose","confirm","bias","merge-models","preference","fit","repair-votes","repair-head","fit-head","survey","layer-map","intervene"),"Choose a separate history for tensor edits")
        j=ArchiveProject(args.model,args.history,create=False)
    else:
        j=Project(args.model,args.history,trusted=args.trusted,create=op in ("stage","lora","init","run-plan","graft","wire","crosslink","crossfit","influence","spectrum","campaign","bias","merge-models","preference","fit","repair-votes","repair-head","fit-head"))
    if op=="run-plan":
        from .workbench import Workbench
        return Workbench(j,_resolve(j,args.revision)).run(args.plan,args.output,allow_tools=args.allow_tools,
                  variables=load(args.variables) if args.variables else None,assets=args.assets,stage=args.stage)
    if op=="signature":
        from workshop_lab.storage.replay import EvidenceTable
        require(not args.output.exists(),"Choose a new signature filename")
        keys=[_resolve(j,r)for r in args.include]if args.include else None
        report=EvidenceTable(j,args.reports).signature(errors=args.errors,erasures=args.erasures,
                    nodes=args.nodes,revisions=keys,scratch=args.scratch,
                    runner=runner(args)if args.process is not None or args.runner else None)
        json_new(args.output,report)
        return {k:v for k,v in report.items()if k!="panel"}
    if op=="init":
        return dict(base=j.base_id,tensors=len(j.model.slots))
    if op=="stage-batch":
        parent=_resolve(j,args.parent)
        ids=j.stage_many(args.plans,parent=parent)
        return dict(parent=parent,revisions=ids,distinct=len(set(ids)))
    if op=="stage":
        rev=j.stage(args.recipe,parent=_resolve(j,args.parent))
        return dict(revision=rev,record=j.ledger.read(rev))
    if op=="forecast":
        from .projection import forecast,stage
        require(not archive,"Forecast needs a tensor project")
        require(args.out is None or not args.out.exists(),"Choose a new report file")
        parent=_resolve(j,args.revision)
        plan=load(args.plan)
        if args.stage_index is None:
            result=forecast(j,plan,revision=parent,detail=args.detail)
        else:
            result=stage(j,plan,args.stage_index,parent=parent,detail=args.detail)
        if args.out is not None:json_new(args.out,result)
        return result
    if op=="screen-path":
        from .path_sweep import screen
        require(args.out is None or not args.out.exists(),"Choose a new report file")
        result=screen(j,load(args.plan),args.validation,parent=_resolve(j,args.revision),
                      stage=args.stage,check_all=args.check_all)
        if args.out is not None:json_new(args.out,result)
        return result
    if op=="transmission":
        from .transmission import analyze
        result=analyze(j,_resolve(j,args.revision),load(args.plan))
        if args.out is not None:json_new(args.out,result)
        return result
    if op=="to-pocket":
        from .pocket import export_book
        pocket=export_book(j,_resolve(j,args.revision),args.output,also=[_resolve(j,r)for r in args.also])
        return dict(head=pocket["head"],source=pocket["source"],nodes=len(pocket["nodes"]),
                    digest=pocket["digest"],output=str(args.output))
    if op=="seal":
        from .delivery import seal
        return seal(j,_resolve(j,args.revision),args.baked,args.output)
    if op=="carry":
        from .carry import carry
        return carry(j,_resolve(j,args.revision),args.output,baked=args.baked,scratch=args.scratch)
    if op=="prefix-probe":
        from .prefix import probe
        result=probe(j,_resolve(j,args.revision),load(args.cases),device=args.device,scratch=args.scratch,
                     max_tokens=args.max_tokens,repeats=args.repeats,reserve=args.reserve,tolerance=args.tolerance)
        json_new(args.output,result)
        info={k:v for k,v in result.items()if k!="measurements"}
        if not result["verified"]:
            print(pretty(info),end="")
            raise SystemExit(2)
        return info
    if op=="signals":
        from .signals import capture
        return capture(j,_resolve(j,args.revision),args.plan,runner(args),args.output,scratch=args.scratch)
    if op=="crossfit":
        from .crossfit import fit,dataset
        from .common import publish_dir
        settings=load(args.settings)if args.settings else {}
        require(type(settings)is dict and "parent"not in settings,"Choose the revision as an argument")
        plan,results=fit(j,args.layout,dataset(args.training),dataset(args.validation),
                    parent=_resolve(j,args.revision),**settings)
        with publish_dir(args.output)as folder:
            json_new(folder/"links.json",plan)
            json_new(folder/"learning.json",results)
        return dict(output=str(args.output),plan=results["plan"],validation=results["outcome"],
                    retained_all=results["retained_all"],positive=results["positive_on_every_stream"])
    if op=="influence":
        from .weave import influence
        from .crossfit import dataset
        return influence(j,args.layout,_resolve(j,args.revision),dataset(args.examples,inputs_only=True),
                         against=_resolve(j,args.against),shifts=args.shift or [1,-1],epsilon=args.epsilon)
    if op=="crosslink":
        from .weave import groups,connect
        if args.groups is not None:
            require(args.parent=="base","Give the desired parent when starting the campaign")
            plan=groups(j,args.layout,args.links)
            json_new(args.groups,plan)
            return dict(output=str(args.groups),groups=len(plan["groups"]))
        return connect(j,args.layout,args.links,parent=_resolve(j,args.parent))
    if op=="spectrum":
        from .spectrum import prepare,stage
        options=dict(parent=_resolve(j,args.parent),max_elements=args.max_elements)
        if args.prepare is not None:
            return prepare(j,args.settings,args.prepare,**options)
        return stage(j,args.settings,**options)
    if op=="wire":
        from .wiring import propose
        from .common import publish_dir
        info=propose(j,args.donor,args.plan,parent=_resolve(j,args.parent),trusted=args.trusted)
        with publish_dir(args.output) as tmp:
            json_new(tmp/"wiring.json",info)
            if info["has_proposals"]:json_new(tmp/"groups.json",info["campaign"])
        return dict(output=str(args.output),id=info["id"],sites=info["sites"],
                    groups=len(info["campaign"]["groups"]))
    if op=="graft":
        from .transplant import stage_graft
        require(args.out is None or not args.out.exists(),"Choose a new report filename")
        info=stage_graft(j,args.donor,args.plan,parent=_resolve(j,args.parent),trusted=args.trusted)
        if args.out:
            json_new(args.out,info)
        return info
    if op=="lora":
        from .adapters import stage_lora
        return stage_lora(j,args.adapter,parent=_resolve(j,args.parent),strength=args.strength,
                          scale=args.scale,preview=args.preview,expect=args.expect,targets=load(args.map) if args.map else None)
    if op=="review-answers":
        from wsp_tools.wsp_thinking_lessons import teach
        return teach(j,_resolve(j,args.revision),args.panel,runner(args),args.folder,steps=args.steps,
            rounds=args.rounds,seconds=args.seconds,attempts=args.attempts,minimum=args.minimum,
            output=args.output,feedback=not args.blind,scratch=args.scratch)
    if op=="harvest":
        from .teacher import harvest,save_lessons
        revs=[_resolve(j,v) for v in args.revisions]
        return save_lessons(harvest(j,revs,args.panel,runner(args),
                            minimum=args.minimum,temp_dir=args.scratch),args.output)
    if op=="bias":
        from .merge import stage_bias
        return stage_bias(j,args.target,args.deltas,parent=_resolve(j,args.parent))
    if op=="merge-models":
        from .merge import stage_merge
        return stage_merge(j,args.plan,parent=_resolve(j,args.parent),temp_dir=args.scratch,trusted=args.trusted)
    if op=="preference":
        from wsp_tools.wsp_dpo_bestofn_distill import stage_npz
        return stage_npz(j,args.target,args.samples,parent=_resolve(j,args.parent),transpose=args.transpose,
            rank=args.rank,beta=args.beta,steps=args.steps,max_norm=args.max_norm,bias=args.bias,max_drift=args.max_drift)
    if op=="fit":
        from wsp_tools.wsp_lab import stage_fit
        return stage_fit(j,args.target,args.samples,parent=_resolve(j,args.parent),transpose=args.transpose,
            rank=args.rank,ridge=args.ridge,max_drift=args.max_drift,min_gain=args.min_gain,
            max_worsened=args.max_worsened)
    if op=="repair-votes":
        from workshop_lab.chain.vote_guard import from_plan
        return from_plan(j,args.plan,parent=_resolve(j,args.parent))
    if op=="repair-head":
        from wsp_tools.tolkio_alphaedit_joiner import patch_joiner_onnx_weight
        settings=load(args.settings)
        require(type(settings)is dict and not set(settings).intersection(["project","recording","parent"]),
                "Choose model and parent on the command line")
        return patch_joiner_onnx_weight(j,args.recording,parent=_resolve(j,args.parent),**settings)
    if op=="fit-head":
        import numpy as np
        from .teacher import stage_readout
        with np.load(args.samples,allow_pickle=False)as samples:
            require({"features","classes"}<=set(samples.files),"Need features and classes arrays")
            return stage_readout(j,args.target,samples["features"],samples["classes"],
                        parent=_resolve(j,args.parent),transpose=args.transpose,bias=args.bias,
                        anchors=samples.get("anchors"),source_inputs=samples.get("inputs"),max_drift=args.max_drift,
                        margin=args.margin,passes=args.passes)
    if op=="campaign":
        from .campaign import Campaign
        study=Campaign(j,args.folder,args.plan,args.validation,runner(args),parent=_resolve(j,args.parent))
        info=study.run(args.steps,seconds=args.seconds,temp_dir=args.scratch,strategy=args.strategy)
        if args.effects:
            info["effects"]=study.effects()
        if args.freeze:
            info["selection"]=study.freeze()
        return info
    if op=="diagnose":
        from .campaign import Campaign
        study=Campaign.reopen(j,args.folder,runner(args),source_dir=args.source_dir)
        return study.diagnose(args.case,focus=args.focus,against=args.against,part=args.part,
                                metric=args.metric,limit=args.limit)
    if op=="confirm":
        from .campaign import Campaign
        study=Campaign.reopen(j,args.folder,runner(args),source_dir=args.source_dir)
        report=study.confirm(args.panel,temp_dir=args.scratch)
        info=dict(_brief(report["summary"]),revision=report["payload"]["revision"],
                  report=str(args.folder/"test"/"evidence.json"),id=report["id"])
        if not info["eligible"]:
            print(pretty(info),end="")
            raise SystemExit(2)
        return info
    if op=="layer-map":
        from .density import LayerAtlas
        entries=LayerAtlas().series(j,[_resolve(j,r) for r in (args.revision,*args.also)],
                          against=_resolve(j,args.against),match=args.match,
                          groups=load(args.groups) if args.groups else None)
        data=entries[0] if not args.also else entries
        if args.out:
            json_new(args.out,data)
            return dict(saved=str(args.out),checkpoints=len(entries),
                        invalid=sum(len(x["invalid"]) for x in entries))
        return data
    if op=="survey":
        from .diagnostics import survey
        data=survey(j,_resolve(j,args.revision),
                    against=_resolve(j,args.against) if args.against else None,match=args.match,top=args.top)
        if args.out:
            json_new(args.out,data)
            return dict(saved=str(args.out),tensors=len(data["weights"]),changed=data["changed"])
        return data
    if op=="diff":
        return j.compare(_resolve(j,args.before),_resolve(j,args.after))
    rev=_resolve(j,args.revision)
    if op=="intervene":
        from .causal import compare_sites
        require(args.out is None or not args.out.exists(),"Choose a new report path")
        info=compare_sites(j,rev,load(args.runner),load(args.plan),against=_resolve(j,args.against),scratch=args.scratch)
        if args.out:json_new(args.out,info)
        return info
    if op=="preview":
        from .probe import preview
        return preview(j,rev,load(args.inputs),runner(args),against=_resolve(j,args.against),scratch=args.scratch)
    if op=="evaluate":
        from .evaluation import evaluate
        require(not args.out.exists(),"Choose a new report filename")
        report=evaluate(j,rev,args.panel,runner(args),temp_dir=args.scratch)
        json_new(args.out,report)
        brief=dict(**_brief(report["summary"]),report=str(args.out),id=report["id"])
        if not brief["passed"]:
            print(pretty(brief),end="")
            raise SystemExit(2)
        return brief
    if op=="bake":
        replay=None
        if args.evidence is not None:
            from .consensus import ReplaySuite
            engine=runner(args)
            replay=ReplaySuite(j,rev,args.evidence,engine,additional=[(item,engine)for item in args.guard])
        else:
            require(args.runner is None and args.process is None and not args.guard,"Use evaluation before runtime verification")
        result=j.bake(rev,args.output,weights_only=args.weights_only,evidence=args.evidence,replay=replay,
                      recovery=args.with_recovery)
        if args.with_recovery:
            from .rescue import info
            return dict(**result,recovery=info(args.output))
        return result
    raise ValueError("Unknown command")


def dispatch(args):
    try:
        from .progress import terminal
        with terminal():
            data=execute(args)
        if data is not None:
            print(pretty(data),end="")
            if args.action=="doctor" and data.get("imports",{}).get("ok") is False:
                raise SystemExit(1)
    except (ValueError,KeyError,OSError,ImportError,TypeError,ArithmeticError,RuntimeError)as e:
        raise SystemExit(str(e))from None
