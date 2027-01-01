"""Run one user-selected recording or puzzle against the complete revised local checkpoint."""

from load197 import *
from games197 import step_independent
from test_fall197 import dump
from PIL import Image
import av


def run_drop(src, dest):
    need(
        src.is_file() and not dest.exists(),
        "use a local recording and new output directory",
    )
    with av.open(str(src.resolve())) as reader:
        rate = float(reader.streams.video[0].average_rate)
        need(abs(rate - 30) < 0.3, "requires near 30 fps")
        images = []
        for f in reader.decode(video=0):
            images.append(f.reformat(128, 72, format="rgb24").to_ndarray())
            if len(images) == 11:
                break
    need(len(images) == 11, "too few frames")
    x = np.stack(images)[None]
    m = load_world()
    dest.mkdir()
    Image.fromarray(images[-1]).save(dest / "observed.png")
    for name in ["future", "transport", "revision"]:
        future = m.imagine_drop(x, name)[0]
        for t, p in zip([12, 15, 18], future):
            z = (p.cpu().numpy() * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(z).save(dest / f"{name}-{t}.png")
    result = m.anticipate(x)
    dump(dest, "predicted.wav", result["wave"][0])
    q = result["peak_distribution"][0].cpu()
    write(
        dest / "output.json",
        dict(
            checkpoint=m.digest,
            input_sha=sha(src),
            fps=rate,
            observations=11,
            forecast_frames=[12, 15, 18],
            audio_ms=[400, 800],
            peak_probabilities=q.tolist(),
            median_peak_ms=410 + 20 * int((q.cumsum(0) < 0.5).sum()),
        ),
    )
    log("forecast", dest)


def run_game(kind, board, dest):
    need(not dest.exists(), "new output file required")
    g = Game(kind)
    if board.startswith("moves="):
        state = g.goal.tolist()
        for action in board[6:].split(","):
            need(action in g.moves, "invalid move")
            state = step_independent(kind, state, action)
    else:
        state = [int(k) for k in board.split(",")]
    model = load_world()
    result = model.solve_board(kind, state)
    write(dest, dict(checkpoint=model.digest, kind=kind, start=state, **result))
    log("result", result["path"], result["expanded"])


if __name__ == "__main__":
    if sys.argv[1] == "drop":
        run_drop(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        run_game(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
