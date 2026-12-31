"""Run python examples/native_roundtrip.py NEW_FOLDER to exercise your own read/write callbacks."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

if __name__=="__main__":sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workshop_core.native import Codec,NativeFlow
from workshop_core.consensus import ReplaySuite
from workshop_core.archive import undo_archive
from workshop_core.runners import response


def read(path):
    data=json.loads(path.read_bytes())
    return {"layer":{key:np.asarray(data[key],dtype="<f4")for key in ["kernel","bias"]}}


def write(path,weights):
    data=json.loads(path.read_bytes())
    data.update({key:x.tolist()for key,x in weights["layer"].items()})
    path.write_text(json.dumps(data),encoding="utf8")


class CustomRuntime:
    """An independent runtime that reads the native JSON. It receives no grade labels."""
    identity="tutorial-native-linear-v1"
    def __call__(self,path,request):
        data=json.loads(path.read_bytes())
        answers=[]
        for row in request["items"]:
            values=[bias+sum(x*y for x,y in zip(row["input"],w,strict=True))
                    for bias,w in zip(data["bias"],data["kernel"],strict=True)]
            answers.append(dict(id=row["id"],stop="stop",answer=int(np.argmax(values))))
        return response(request,answers)


def exercise(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    source=folder/"original.custom"
    source.write_text(json.dumps(dict(kernel=[[1,0],[0,.5]],bias=[0,0],title="My model"),indent=2),
                      encoding="utf8")
    codec=Codec("tutorial-v1",read,write)
    flow=NativeFlow(source,folder/"work",codec)
    change=dict(edits=[dict(op="add",target="layer/kernel",slice=[1,1],value=1.)])
    revision=flow.tensors.stage(change)
    runner=CustomRuntime()
    test=dict(split="test",repeats=3,batches=[1,2],cases=[
        dict(id="a",input=[1,1],accept=[1]),dict(id="b",input=[1,0],accept=[0]),
        dict(id="c",input=[0,1],accept=[1])])
    report=flow.evaluate(revision,test,runner)
    (folder/"report.json").write_text(json.dumps(report),encoding="utf8")
    # Simulate a later session with a fresh instance. The native branch has its own ID.
    again=NativeFlow(source,folder/"work",codec,create=False)
    native_id=again.link(revision)
    replay=ReplaySuite(again.native,native_id,report,runner)
    receipt=again.bake(revision,folder/"finished",evidence=report,replay=replay)
    undo_archive(folder/"finished",folder/"work"/"native",folder/"recovered")
    restored=folder/"recovered"/"model"/source.name
    if restored.read_bytes()!=source.read_bytes():raise RuntimeError("Native rollback mismatch")
    return dict(weights=revision,native=native_id,status=receipt["status"],
                model=str(folder/"finished"/"model"/source.name),original_recovered=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    print(json.dumps(exercise(parser.parse_args().folder),indent=2))
