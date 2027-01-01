"""Decode the predicted 3D trajectory. No ground-truth transforms or image warps are used here."""

from load196 import *
from music194 import soundfile
from paint193 import save_image
import subprocess


@torch.no_grad()
def produce(m, dest):
    path = Path(__import__("imageio_ffmpeg").get_ffmpeg_exe())
    block = m.model.layers[19]
    dev = "cuda"
    length = 240
    t = torch.arange(length, device=dev) / length
    # Tilt then travel through two half-turns. Generate each orientation from a learned operator.
    tilt = block.turn(block.mlp, t.new_tensor([[0.119, 0.0, -0.044]]))
    axis = t.new_tensor([[0.13, 1.0, 0.085]])
    axis = F.normalize(axis)
    unit = block.turn(block.mlp, axis)
    first = block.turn(block.mlp, axis * (t * 2 % 1)[:, None])
    spin = torch.where((t < 0.5)[:, None, None], first, first @ unit)
    poses = tilt @ spin
    surfaces = (torch.arange(length, device=dev) // 80).long()
    atlas = block.material.atlas(512)
    indices = torch.arange(0, length, 20, device=dev)
    hits = block.impact(
        block.mlp,
        poses[indices],
        axis.expand(len(indices), 3) * 0.46,
        t.new_tensor([1.0, 0.52, 0.64, 0.52] * 3),
    )
    audio = torch.zeros(8 * 32000, device=dev)
    for j, w in zip(indices.tolist(), hits):
        at = round(j * 32000 / 30)
        audio[at : at + len(w)] += w
    soundfile(dest / "impacts.wav", audio)
    log("impact waveform", len(audio))
    ff = [
        str(path),
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1080x1080",
        "-r",
        "30",
        "-i",
        "-",
        "-i",
        str(dest / "jazz.wav"),
        "-i",
        str(dest / "impacts.wav"),
        "-filter_complex",
        "[1:a]volume=0.61[m];[2:a]volume=0.28[s];[m][s]amix=inputs=2:normalize=0:duration=shortest[a]",
        "-map",
        "0:v",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-crf",
        "15",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(dest / "spin.mp4"),
    ]
    p = subprocess.Popen(ff, stdin=subprocess.PIPE, creationflags=0x08000000)
    try:
        for i in range(length):
            # Strip-wise sized one-frame batches keep the high-resolution ray intersection bounded.
            img = paint(poses[i : i + 1], atlas, surfaces[i : i + 1], 1080)[0]
            if i in (0, 24, 61, 95, 126, 146, 178, 212, 239):
                save_image(img, dest / f"frame{i}.png")
            p.stdin.write(
                (img.permute(1, 2, 0) * 255).round().byte().cpu().numpy().tobytes()
            )
            if i % 40 == 0:
                log("frame", i)
    finally:
        p.stdin.close()
        rc = p.wait()
    need(rc == 0 and (dest / "spin.mp4").stat().st_size > 10000, "no video")
    write(
        dest / "spin.json",
        dict(
            model=m.digest,
            frames=length,
            fps=30,
            trajectory=poses.tolist(),
            style=surfaces.tolist(),
            video=sha(dest / "spin.mp4"),
            impact=sha(dest / "impacts.wav"),
        ),
    )
    log("movie done")


if __name__ == "__main__":
    produce(load_sense(), Path(sys.argv[1]))
