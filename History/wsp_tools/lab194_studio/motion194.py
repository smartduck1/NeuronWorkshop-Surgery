"""Count closed ring interiors on paired, decoded films at several brightness thresholds."""

from base194 import *
from scipy.ndimage import binary_fill_holes
import imageio_ffmpeg, numpy as np, math, subprocess


def scan(folder):
    path = LAB / folder
    rec = read(path / "receipt.json")
    rings = [a for a in rec["scene"]["items"] if a.get("shape") == "ring"]
    vid = imageio_ffmpeg.read_frames(str(path / "movie.mp4"), pix_fmt="rgb24")
    meta = next(vid)
    thresholds = [85, 105, 125]
    hits = np.zeros(3)
    n = 0
    for i, b in enumerate(vid):
        x = np.frombuffer(b, dtype=np.uint8).reshape(576, 1024, 3)
        theta = 2 * math.pi * i / 144
        for a in rings:
            xx, yy = a["at"]
            u, v = a.get("orbit", [0, 0])
            t = a.get("phase", 0.0)
            cx = round(xx + u * (math.cos(t + theta) - math.cos(t)))
            cy = round(yy + v * (math.sin(t + theta) - math.sin(t)))
            r = int(a["size"] * 0.5)
            box = x[max(0, cy - r) : cy + r, max(0, cx - r) : cx + r].max(-1)
            if box.shape != (2 * r, 2 * r):
                continue
            n += 1
            for j, level in enumerate(thresholds):
                mask = box > level
                holes = binary_fill_holes(mask) & ~mask
                hits[j] += bool(
                    holes[r - 1 : r + 2, r - 1 : r + 2].any() and holes.sum() >= 7
                )
    raw = subprocess.check_output(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(path / "movie.mp4"),
            "-map",
            "0:a:0",
            "-f",
            "f32le",
            "-",
        ]
    )
    audio = np.frombuffer(raw, dtype="<f4")
    need(
        i + 1 == 144 and len(audio) >= 192000 and np.isfinite(audio).all(),
        "media problem",
    )
    return dict(
        frames=i + 1,
        assessed=n,
        closed=hits.astype(int).tolist(),
        levels=thresholds,
        clipped=int((abs(audio) >= 1).sum()),
        audio=sha(path / "music.wav"),
        source=sha(path / "movie.mp4"),
    )


if __name__ == "__main__":
    q = {p: scan(p) for p in ["responsive", "finalmotion"]}
    need(q["responsive"]["audio"] == q["finalmotion"]["audio"], "different soundtrack")
    log(q)
    write("ring-test.json", q)
