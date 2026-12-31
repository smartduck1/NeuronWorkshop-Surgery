"""HOHASHA Studios · Neuron Workshop 210.1. Local model surgery tools."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent


def inventory():
    return json.loads((HERE/"catalog210.json").read_text("utf8"))


def search(words,limit=80):
    return [item for item in inventory()["files"] if all(word.casefold() in
            (item["path"]+" "+item["summary"]).casefold() for word in words)][:limit]


def run_file(path,args):
    sys.path.insert(0,str(path.parent))
    sys.argv=[str(path),*args]
    runpy.run_path(str(path),run_name="__main__")


def lab(args):
    from workshop_core import Project
    from workshop_core.common import load,json_new
    from experiments import experiment
    p=argparse.ArgumentParser(prog="workshop lab",description="Evaluate a plan on a local model or stage a reviewed proposal.")
    p.add_argument("model",type=Path)
    p.add_argument("history",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("--parent",default="base")
    p.add_argument("--inputs",type=Path)
    p.add_argument("--stage",metavar="PREVIEW_RECEIPT")
    p.add_argument("--output",type=Path)
    opts=p.parse_args(args)
    if opts.output and opts.output.exists():raise ValueError("Choose a new report path")
    m=Project(opts.model,opts.history)
    r=experiment(m,opts.parent,load(opts.plan),opts.inputs or opts.plan.resolve().parent,receipt=opts.stage)
    if opts.output:json_new(opts.output,r)
    print(json.dumps(r,indent=2,allow_nan=False))


def dispatch(args):
    if not args:return False
    k,*rest=args
    if k=="lab":lab(rest)
    elif k=="find":
        rows=search(rest,10000)
        for item in rows:
            print(item["path"],"-",item["summary"][:130])
        print(len(rows),"matches")
    elif k=="self-test":
        run_file(HERE/"test_portable210.py",rest)
    elif k=="capture":
        from capture210 import main
        main(rest)
    elif k=="--version":print("Neuron Workshop 210.1 | HOHASHA Studios | Live Surgery (208 core)")
    else:return False
    return True

