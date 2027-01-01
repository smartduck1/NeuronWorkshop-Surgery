"""Prove the packaged routes run on the final weights and exercise the live loop without opening local devices."""

from load198 import *
from demo198 import demo
from evaluate198 import panel, time_eval
from dissect198 import collection
from test_numbers198 import battery
from guard198 import guard
from map198 import extra
from ears196 import mono
import time


def check(m, dest):
    dest.mkdir()
    report = guard()
    exp = read(FLOW / "DoryFlowPlus/experiment.json")
    need(
        m.digest == exp["model"]
        and report["weights"] == exp["flow_branches"]["chronology"],
        "wrong build",
    )
    route = m.model.layers[34].chronology
    frozen = load_file(FLOW / "resolved/weights.safetensors")
    need(
        all(torch.equal(v.cpu(), frozen[k]) for k, v in route.state_dict().items()),
        "branch drift",
    )
    with torch.no_grad():
        data = load_file(FLOW / "inspected.safetensors", device="cuda")
        count = 0
        for name in ["extra", "separate"]:
            rows = (
                read(FLOW / "resolved/extra.json")
                if name == "extra"
                else read(FLOW / "resolved/separate/panel-results.json")["rows"]
            )
            for r in rows:
                if r["task"] != 1:
                    continue
                result = m.answer_event(
                    r["prompt"], data["independent" if name == "extra" else "separate"]
                )
                need(result == r["current"], "packed output changed")
                count += len(result)
        for name in ("pose", "replication"):
            case = read(FLOW / "resolved" / f"{name}.json")
            h, _, truth = collection(m, 1, case["seed"], case["start"])
            for row in case["rows"]:
                need(
                    row["truth"] == truth
                    and row["current"] == m.answer_event(row["prompt"], h),
                    "packed confirmation failed",
                )
                count += len(truth)
        log("rechecked visual responses", count)
        time_eval(m, dest)
        results = battery(m.model.layers[19].number, 512)
        need(not any(q["errors"] for q in results.values()), "numeric error")
        write(
            dest / "transfer.json",
            dict(model=m.digest, revalidated=count, numbers=results, feedback=report),
        )
        torch.cuda.empty_cache()
    demo(m, dest / "session")
    r = read(dest / "session/report.json")
    need(not r["errors"] and r["interrupted"] and r["overlap"] > 0, "failed overlap")
    need(
        any(
            e["turn"] == 4 and e["event"] == "answer" and e["text"] == "42"
            for e in r["transcript"]
        ),
        "interrupted arithmetic failure",
    )
    write(
        dest / "complete.json",
        dict(
            model=m.digest,
            revalidated=count,
            trace=sha(dest / "session/events.json"),
            peak_allocated=torch.cuda.max_memory_allocated(),
            passed=report["passed"],
        ),
    )


if __name__ == "__main__":
    check(load_flow(FLOW / "DoryFlowPlus"), Path(sys.argv[1]))
