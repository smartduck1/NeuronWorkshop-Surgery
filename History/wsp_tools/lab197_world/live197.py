"""Predict future visual activity and place a label before seeing the future. No shape models or motion equations."""

from base197 import *
from links196 import *
import av
from PIL import Image, ImageDraw, ImageFont
from collections import deque


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(5, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 24, 3, 1, 1),
            nn.SiLU(),
        )
        self.write = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(24 * 6 * 8, 128),
            nn.SiLU(),
            nn.Linear(128, 2560),
        )
        self.back = nn.Linear(2560, 6 * 12 * 16)
        self.local = nn.Sequential(
            nn.Conv2d(30, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 1, 3, padding=1)
        )

    def forward(self, block, x, mute=False):
        local = self.encode(x)
        ctx = self.back(Inner.cross(block, self.write(local))).view(-1, 6, 12, 16)
        return self.local(torch.cat([local, ctx * 0 if mute else ctx], 1)).flatten(1)


def video(file):
    with av.open(str(file)) as src:
        need(
            abs(float(src.streams.video[0].average_rate) - 15) < 0.05,
            "different video rate",
        )
        for f in src.decode(video=0):
            yield f.reformat(320, 240, format="rgb24").to_ndarray()


def small(x):
    # Luminance and local absolute differences, with no road or vehicle knowledge.
    return x.astype(np.float32).mean(-1).reshape(48, 5, 64, 5).mean((1, 3)) / 255.0


def change(first, last):
    d = np.abs(last - first)
    return d.reshape(12, 4, 16, 4).mean((1, 3)).flatten()


def inputs(seq):
    d = np.stack(seq)[::2]
    return np.concatenate([d[-1:] * 0.5, np.diff(d, axis=0) * 6])


def collect(files):
    clips = []
    targets = []
    bases = []
    for f in files:
        x = list(map(small, video(f)))
        for i in range(8, len(x) - 8, 2):
            clips.append(inputs(x[i - 8 : i + 1]))
            targets.append(change(x[i + 6], x[i + 8]))
            bases.append(change(x[i - 2], x[i]))
    return tuple(
        torch.tensor(np.stack(z), device="cuda") for z in [clips, targets, bases]
    )


def regions(mean):
    # Select six nonoverlapping frequently occupied label locations on training video only.
    score = mean.reshape(12, 16).clone()
    picks = []
    for i in range(6):
        dims = F.avg_pool2d(score[None, None], (2, 3), stride=1)[0, 0]
        y, x = divmod(int(dims.argmax()), 14)
        picks.append([int((y + j) * 16 + x + k) for j in range(2) for k in range(3)])
        score[y : y + 2, x : x + 3] = -1.0
    return picks


def learn(folder, steps):
    folder.mkdir()
    torch.manual_seed(84171)
    block = layer196()
    files = sorted((WORLD / "traffic").glob("*.ts"))[:12]
    need(len(files) == 12, "missing stream")
    write(
        folder / "protocol.json",
        dict(
            training={f.name: sha(f) for f in files},
            parent=read(SENSE / "experiment.json")["model"],
            seed=84171,
            steps=steps,
            code=sha(__file__),
        ),
    )
    x, y, bases = collect(files)
    y = (y + 0.00005) / (y + 0.00005).sum(-1, keepdim=True)
    average = y.mean(0)
    model = Motion().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)
    for i in range(steps):
        ix = torch.randint(len(x), (32,), device="cuda")
        pred = model(block, x[ix])
        loss = F.kl_div(pred.log_softmax(1), y[ix], reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if (i + 1) % 200 == 0:
            log(i + 1, float(loss.detach()))
    save_file(model.cpu().state_dict(), folder / "weights.safetensors")
    write(
        folder / "lock.json",
        dict(
            weights=sha(folder / "weights.safetensors"),
            regions=regions(average),
            average=average.tolist(),
            n=len(x),
        ),
    )


def drawer(im, pred, regions, chosen):
    pic = Image.fromarray(im).resize((640, 480), Image.Resampling.BILINEAR)
    d = ImageDraw.Draw(pic, "RGBA")
    y, x = divmod(int(pred.argmax()), 16)
    d.rectangle((x * 40, y * 40, x * 40 + 39, y * 40 + 39), outline="#ffae55", width=3)
    y, x = divmod(regions[chosen][0], 16)
    d.rounded_rectangle(
        (x * 40 + 3, y * 40 + 14, x * 40 + 117, y * 40 + 66),
        6,
        fill=(8, 33, 51, 218),
        outline="#67f2ce",
        width=2,
    )
    d.text(
        (x * 40 + 12, y * 40 + 26),
        "DORY  +0.5s",
        fill="#abffec",
        font=ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 16),
    )
    return pic


@torch.no_grad()
def stream(block, model, files, folder, control):
    # The first prediction is committed before frame +1 is decoded. Every forecast is evaluated once frame +8 arrives.
    folder.mkdir()
    picks = control["regions"]
    mean = np.array(control["average"])
    rows = []
    frames = []
    for file in files:
        past = deque(maxlen=9)
        waiting = {}
        for i, image in enumerate(video(file)):
            past.append(small(image))
            if i in waiting:
                entry = waiting.pop(i)
                future = change(past[-3], past[-1])
                obs = (future + 0.00005) / (future + 0.00005).sum()
                area = obs[picks].sum(1)
                result = dict(
                    segment=file.name,
                    observed=i - 8,
                    target=i,
                    oracle=float(area.min()),
                )
                for name, z in entry.items():
                    chosen = int(z[picks].sum(1).argmin())
                    result[name] = dict(
                        top=int(obs.argmax() == z.argmax()),
                        kl=float((obs * np.log(obs / z.clip(1e-10, None))).sum()),
                        covered=float(area[chosen]),
                        placed=chosen,
                        focus=int(z.argmax()),
                    )
                rows.append(result)
            if len(past) < 9 or i % 2:
                continue
            x = torch.tensor(inputs(past)[None], device="cuda")
            pred = model(block, x).softmax(1)[0].cpu().numpy()
            muted = model(block, x, True).softmax(1)[0].cpu().numpy()
            prev = change(past[-3], past[-1]) + 0.00005
            waiting[i + 8] = dict(
                dory=pred, muted=muted, static=mean, last=prev / prev.sum()
            )
            if len(frames) < 100:
                frames.append(
                    drawer(image, pred, picks, int(pred[picks].sum(1).argmin()))
                )
    need(rows, "no forecasts")
    scores = {
        key: {
            name: float(np.mean([r[key][name] for r in rows]))
            for name in ["top", "kl", "covered"]
        }
        for key in ["dory", "muted", "static", "last"]
    }
    frames[0].save(folder / "start.png")
    # Only a small, annotated demonstration, no full raw feed in reports.
    import subprocess

    ff = Path(__import__("imageio_ffmpeg").get_ffmpeg_exe())
    subprocess.run(
        [
            str(ff),
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-s",
            "640x480",
            "-r",
            "7.5",
            "-i",
            "-",
            "-an",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-movflags",
            "faststart",
            str(folder / "overlay.mp4"),
        ],
        input=b"".join(x.tobytes() for x in frames),
        check=True,
        creationflags=0x08000000,
    )
    log("forecasts", len(rows), scores)
    write(
        folder / "evaluation.json",
        dict(
            n=len(rows), files={x.name: sha(x) for x in files}, scores=scores, rows=rows
        ),
    )


if __name__ == "__main__":
    learn(Path(sys.argv[1]), int(sys.argv[2]))
