"""Verify the audio/video bitstream, tie outputs to model traces, and test acoustic readback."""

from base196 import *
from scipy.io import wavfile
import subprocess, numpy as np, imageio_ffmpeg as ff


def sound(sr, w):
    x = w.astype("float64") / 32768
    return dict(
        rate=sr,
        seconds=len(w) / sr,
        peak=float(np.abs(x).max()),
        rms=float(np.mean(x * x) ** 0.5),
        clipped=int((np.abs(x) >= 0.9999).sum()),
    )


def validate(folder, live, dest):
    video = folder / "spin.mp4"
    guide = read(folder / "spin.json")
    need(guide["video"] == sha(video), "video changed")
    stream = ff.read_frames(str(video), pix_fmt="rgb24")
    info = next(stream)
    frames = 0
    motion = []
    last = None
    for blob in stream:
        x = (
            np.frombuffer(blob, dtype=np.uint8)
            .reshape(1080, 1080, 3)[::12, ::12]
            .astype("float32")
        )
        if last is not None:
            motion.append(float(np.mean(np.abs(x - last))))
        last = x
        frames += 1
    need(
        frames == 240 and int(info["fps"]) == 30 and min(motion) > 0.01,
        "dropped or repeated frame",
    )
    raw = subprocess.check_output(
        [
            ff.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(video),
            "-map",
            "0:a:0",
            "-ar",
            "32000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "-",
        ],
        creationflags=0x08000000,
    )
    soundtrack = sound(32000, np.frombuffer(raw, dtype="<i2"))
    need(
        abs(soundtrack["seconds"] - 8) < 0.05 and soundtrack["rms"] > 0.002, "bad audio"
    )
    files = {
        str(p.relative_to(folder)): sound(*wavfile.read(str(p)))
        for p in folder.glob("*.wav")
    }
    files.update(
        {
            str(p.relative_to(live)): sound(*wavfile.read(str(p)))
            for p in live.rglob("*.wav")
        }
    )
    need(all(v["rms"] > 0.0001 for v in files.values()), "silent recording")
    write(
        dest,
        dict(
            model=guide["model"],
            frames=frames,
            size=info["size"],
            fps=info["fps"],
            soundtrack=soundtrack,
            sound=files,
            min_change=min(motion),
            max_change=max(motion),
        ),
    )
    log("decoded", frames, info["size"], soundtrack, len(files))


if __name__ == "__main__":
    validate(*map(Path, sys.argv[1:]))
