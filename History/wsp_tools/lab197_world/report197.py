"""Build a self-contained viewer out of recorded evidence. Never runs a planner or predictor."""

from base197 import *
from games197 import Game, stickers, step_independent
import base64, mimetypes


def media(p):
    code = {".png": "image/png", ".mp4": "video/mp4", ".wav": "audio/wav"}[p.suffix]
    return "data:" + code + ";base64," + base64.b64encode(p.read_bytes()).decode()


def unfold(state):
    out = [-1] * 48
    for val, (pos, k) in zip(state, stickers()):
        x, y, z = pos
        face = k * 2 + int(pos[k] < 0)
        c, r, dx, dy = [
            (-z, -y, 4, 2),
            (z, -y, 0, 2),
            (x, z, 2, 0),
            (x, -z, 2, 4),
            (x, -y, 2, 2),
            (-x, -y, 6, 2),
        ][face]
        i = 8 * (dy + (r + 1) // 2) + dx + (c + 1) // 2
        need(out[i] == -1, "invalid face map")
        out[i] = val
    return out


def extract(dest):
    dest.mkdir(parents=True)
    rows = read(WORLD / "scores/cube.json")["rows"]
    solved = read(WORLD / "scores/deeper.json")["details"]
    boards = []
    for q in solved:
        if q["method"] != "beam":
            continue
        r = rows[q["index"]]
        state = r["board"]
        trace = [unfold(state)]
        for step in q["path"]:
            state = step_independent("cube", state, step)
            trace.append(unfold(state))
        need(state == Game("cube").goal.tolist(), "unsolved demo")
        boards.append(
            dict(
                states=trace,
                moves=q["path"],
                depth=r["depth"],
                again=q["retried"],
                id=q["index"],
                nodes=q["extra"] + r["results"]["beam"]["expanded"],
            )
        )
    examples = []
    for row in read(WORLD / "revised/examples.json"):
        cat = row["group"]
        rec = WORLD / "revised" / cat
        t = ["12", "15", "18"]
        basic = media(rec / "frame10.png")
        obs = [media(rec / f"frame{k}.png") for k in t]
        imgs = {
            sub: [media(WORLD / sub / cat / f"imagine{k}.png") for k in t]
            for sub in ["corrected", "frames", "forecast_rgb"]
        }
        sounds = [
            media(rec / "anticipated.wav"),
            media(rec / "observed.wav"),
            media(WORLD / "anticipated" / cat / "anticipated.wav"),
        ]
        examples.append(
            dict(
                input=basic,
                actual=obs,
                views=imgs,
                audio=sounds,
                name=cat,
                id=row["index"],
                source=row["source"],
            )
        )
        for f in ["anticipated.wav", "observed.wav"]:
            clone(rec / f, dest / (cat + "-" + f))
    clone(WORLD / "online/overlay.mp4", dest / "Traffic.mp4")
    js = dict(
        trace=read(WORLD / "shield/trace.json"),
        drops=examples,
        boards=boards,
        traffic=media(dest / "Traffic.mp4"),
        poster=media(WORLD / "online/start.png"),
    )
    shell = Path(__file__).with_name("viewer197.html").read_text(encoding="utf8")
    with (dest / "World.html").open("x", encoding="utf8") as f:
        f.write(shell.replace("@@DATA@@", json.dumps(js, separators=(",", ":"))))


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
