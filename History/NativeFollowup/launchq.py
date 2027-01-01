"""Local lab runner. Run two weight settings with a clean adapter state and a fresh token cache."""
from pathlib import Path
import os,json,sys,hashlib,time
import q_native as q
import native_q4_base as engine
# All grading happens separately once the raw generations are sealed.
engine.assess=lambda *a:{}
base=Path(sys.argv[1])
suite=base/'questions.json'
dest=base/sys.argv[2]
with q.QSession(dest) as runner:
    until=time.monotonic()+400
    while not suite.exists() and time.monotonic()<until:time.sleep(.5)
    data=json.loads(suite.read_text())
    variants=[("C7",q.packed(runner.weights.old)),("five",q.packed(runner.weights.new))]
    print("inputs",hashlib.sha256(suite.read_bytes()).hexdigest(),"variants",[(tag,h)for tag,(h,_) in variants],flush=True)
    for rep in range(2):
        for i,item in enumerate(data if not rep else reversed(data)):
            for name,weights in variants[::(-1 if (i+rep)%2 else 1)]:
                row,_=runner.run(dict(item,kind="external"),weights,f"{name}.{rep}",limit=48)
                print(rep,item["id"],name,len(row["ids"]),row["stop"],flush=True)
