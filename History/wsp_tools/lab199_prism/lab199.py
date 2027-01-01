"""Run ablations separately or in one session on the identical loaded network."""

from load199 import *
import gc, time, importlib, traceback

STAGES = ["replay", "colors", "art", "conversation"]


def run(folder, names):
    need(
        names
        and set(names).issubset(STAGES + ["refine"])
        and len(set(names)) == len(names),
        "unknown stage",
    )
    folder.mkdir()
    model = load_prism()
    log("loaded", model.digest)
    results = []
    for stage in names:
        then = time.monotonic()
        try:
            mod = importlib.import_module(stage + "199")
            mod.run(model, folder / stage)
            results.append(
                dict(
                    stage=stage,
                    finished=True,
                    source=sha(mod.__file__),
                    seconds=time.monotonic() - then,
                )
            )
        except Exception as e:
            traceback.print_exc()
            results.append(dict(stage=stage, finished=False, error=str(e)))
        gc.collect()
        torch.cuda.empty_cache()
        log(results[-1])
    write(folder / "summary.json", dict(weights=model.digest, results=results))
    need(all(k["finished"] for k in results), "incomplete session")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:] or STAGES)
