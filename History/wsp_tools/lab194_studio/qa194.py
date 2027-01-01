"""Independent video decode and Windows OCR checks using the saved visual frames."""

from base194 import *
import imageio_ffmpeg, subprocess
import numpy as np
from PIL import Image
import re


def ocr(p):
    text = (LAB / "ocr194.ps1").read_text("utf8")
    # The script only reads the fixed output paths selected below.
    text = text.replace(
        "param([Parameter(Mandatory=$true)][string]$ImagePath)",
        "$ImagePath = '" + str(p.resolve()).replace("'", "''") + "'",
    )
    cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", text]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    need(not r.stderr, "OCR failed")
    need(r.stdout.strip(), "empty OCR response")
    return r.stdout.decode("utf8", errors="replace").strip().splitlines()


def check(out):
    out.mkdir()
    f = imageio_ffmpeg.get_ffmpeg_exe()
    src = LAB / "show"
    path = out / "Orbit-194.mp4"
    subprocess.run(
        [
            f,
            "-v",
            "error",
            "-n",
            "-i",
            str(src / "movie.mp4"),
            "-i",
            str(src / "music.wav"),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-af",
            "afade=t=in:d=0.04,afade=t=out:st=5.55:d=0.45",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(path),
        ],
        check=True,
    )
    decoder = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    meta = next(decoder)
    need(meta["size"] == (1024, 576) and meta["fps"] == 24, "unexpected stream")
    text = []
    motion = []
    readings = []
    for i, buf in enumerate(decoder):
        x = np.frombuffer(buf, dtype=np.uint8).reshape(576, 1024, 3)
        if i == 0:
            start = x.astype("float32")
            prev = start
        text.append(float(abs(x[233:330, 160:860] - start[233:330, 160:860]).mean()))
        motion.append(float(abs(x.astype("float32") - prev).mean()))
        prev = x.astype("float32")
        if i in [0, 24, 48, 72, 96, 120, 143]:
            p = out / f"sample-{i}.png"
            Image.fromarray(x).save(p)
            lines = ocr(p)
            readings.append(
                dict(
                    index=i,
                    recognition=lines,
                    match="ORBIT194" in re.sub("[^A-Z0-9]", "", "".join(lines).upper()),
                )
            )
    audio = np.frombuffer(
        subprocess.check_output(
            [
                f,
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-ar",
                "32000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "-",
            ]
        ),
        dtype="<f4",
    )
    need(
        len(motion) == 144
        and abs(len(audio) / 32000 - 6) < 0.05
        and np.isfinite(audio).all()
        and np.std(audio) > 0,
        "bad movie",
    )
    q = dict(
        video=sha(path),
        frames=len(motion),
        fps=meta["fps"],
        title_peak_mae=max(text),
        step_mae=float(np.mean(motion[1:])),
        max_step=max(motion),
        seconds=len(audio) / 32000,
        peak=float(np.abs(audio).max()),
        clipped=int((np.abs(audio) >= 1).sum()),
        ocr=readings,
        lines=ocr(src / "words.png"),
    )
    write(out / "checks.json", q)
    log(q)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
