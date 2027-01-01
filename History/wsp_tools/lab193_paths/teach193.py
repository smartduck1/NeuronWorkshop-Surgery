"""Synthetic icon teacher for training only. Twenty-four shape/color combinations reserved before fitting."""

from paint193 import *
from scipy.ndimage import distance_transform_edt, gaussian_filter
from PIL import ImageDraw, ImageFont
from safetensors import safe_open
from capture193 import SHAPES, COLORS

CODES = ["ff4747", "ff8a25", "ffda35", "63de58", "22dec7", "388cff", "954bff", "ff53a3"]


def silhouette(shape):
    m = Image.new("L", (512, 512))
    d = ImageDraw.Draw(m)

    def circle(x, y, r, f=255):
        d.ellipse(((x - r) * 4, (y - r) * 4, (x + r) * 4, (y + r) * 4), fill=f)

    def poly(p, f=255):
        d.polygon([(x * 4, y * 4) for x, y in p], fill=f)

    def spikes(x, y, n, a, b):
        poly(
            [
                (x + r * np.sin(t), y - r * np.cos(t))
                for i, t in enumerate(np.arange(2 * n) * np.pi / n)
                for r in [a if i % 2 == 0 else b]
            ]
        )

    if shape == "star":
        spikes(64, 66, 5, 51, 25)
    elif shape == "heart":
        poly(
            [
                (
                    64 + 43 * np.sin(t) ** 3,
                    60
                    - 2.65
                    * (
                        13 * np.cos(t)
                        - 5 * np.cos(2 * t)
                        - 2 * np.cos(3 * t)
                        - np.cos(4 * t)
                    ),
                )
                for t in np.linspace(0, np.pi * 2, 500)
            ]
        )
    elif shape == "moon":
        circle(62, 63, 44)
        circle(81, 48, 38, 0)
    elif shape == "cloud":
        for xy in [(37, 70, 23), (60, 55, 29), (88, 70, 23)]:
            circle(*xy)
        poly([(37, 62), (88, 62), (88, 93), (37, 93)])
    elif shape == "bolt":
        poly([(62, 16), (96, 16), (71, 52), (99, 52), (43, 114), (53, 71), (29, 71)])
    elif shape == "ring":
        circle(64, 63, 43)
        circle(64, 63, 22, 0)
    elif shape == "diamond":
        poly([(17, 52), (39, 24), (89, 24), (111, 52), (64, 108)])
    elif shape == "flower":
        for t in np.arange(7) * np.pi * 2 / 7:
            circle(64 + 29 * np.sin(t), 64 - 29 * np.cos(t), 16)
        circle(64, 64, 20)
        circle(64, 64, 8, 0)
    elif shape == "drop":
        circle(64, 76, 33)
        poly([(64, 13), (35, 61), (93, 61)])
    elif shape == "tree":
        poly(
            [
                (64, 13),
                (96, 56),
                (82, 56),
                (104, 87),
                (73, 87),
                (73, 108),
                (55, 108),
                (55, 87),
                (24, 87),
                (46, 56),
                (32, 56),
            ]
        )
    elif shape == "apple":
        circle(51, 68, 32)
        circle(77, 68, 32)
        circle(52, 82, 22)
        circle(76, 82, 22)
        poly([(61, 33), (67, 20), (88, 15), (82, 28)])
    elif shape == "fish":
        d.ellipse((4 * 33, 4 * 35, 4 * 110, 4 * 91), fill=255)
        poly([(18, 36), (50, 63), (18, 90)])
        circle(87, 58, 5, 0)
    else:
        raise ValueError(shape)
    return np.asarray(m) > 0


def teacher(shape):
    m = silhouette(shape)
    r = gaussian_filter(distance_transform_edt(m), 3.0)
    y, x = np.mgrid[:512, :512] / 512.0
    h = gaussian_filter(np.sqrt(1 - np.exp(-r / 37)) * 68, 3.2)
    dy, dx = np.gradient(h)
    nz = (1 + dx**2 + dy**2) ** (-0.5)
    key = np.clip((dx * 0.37 + dy * 0.68 + 0.63) * nz, 0, 1)
    spec = np.clip((dx * 0.22 + dy * 0.42 + 0.88) * nz, 0, 1) ** 48
    rim = np.exp(-r / 6) * 0.28
    rgb = np.array([list(bytes.fromhex(c)) for c in CODES]) / 255.0
    bg = (
        np.array([0.038, 0.062, 0.126])
        + (np.exp(-((x - 0.5) ** 2 + (y - 0.45) ** 2) * 6) * 0.13)[..., None]
    )
    shadow = gaussian_filter(np.roll(m.astype(float), 24, 0), 17)
    bg *= 1 - 0.67 * shadow[..., None]
    shade = 0.56 + 0.61 * key + 0.21 * (0.5 - y)
    shine = 0.52 * spec + 0.39 * rim + 0.11 * key**4
    frames = []
    for color in rgb:
        t = color * shade[..., None] + shine[..., None]
        t = np.where(m[..., None], t, bg)
        frames.append(t.reshape(128, 4, 128, 4, 3).mean((1, 3)).clip(0, 1))
    return torch.tensor(np.array(frames), dtype=torch.float32).permute(0, 3, 1, 2)


def color_vector(y):
    a = y.flatten(2)
    chroma = a.amax(1) - a.amin(1)
    inds = chroma.topk(900, dim=-1).indices
    return a.gather(2, inds[:, None].expand(-1, 3, -1)).mean(-1)


def outline(y):
    return torch.sigmoid(26 * (y.amax(1) - 0.435)).flatten(1)


def fit(teacher_images, s, c, hs, hc, z):
    # The 3D color space is derived exclusively from training images.
    color = torch.stack(
        [color_vector(teacher_images[c == j]).mean(0) for j in range(8)]
    )
    V = (color - color.mean(0)) / color.std(0)
    # Orthogonalize host shape directions without using teacher targets.
    us, ds, vs = torch.linalg.svd(hs.double(), full_matrices=False)
    S = vs.T / ds
    C = torch.linalg.pinv(hc.double()) @ V.double()
    F = hs.double() @ S
    G = hc.double() @ C
    w = dict(S=S.float().contiguous(), C=C.float().contiguous())
    for mix, k in [(False, "plain"), (True, "blend")]:
        a = basis(F[s], G[c], mix)
        gram = a.T @ a
        gram.diagonal().add_(0.00025)
        w[k] = (
            torch.linalg.solve(gram, a.T @ z.flatten(1).double()).float().contiguous()
        )
    return w


@torch.no_grad()
def train(host, dest, device="cpu"):
    dest.mkdir()
    with safe_open(host, framework="pt") as f:
        parent = f.metadata()["host"]
        hs = f.get_tensor("text_shape").to(device)
        hc = f.get_tensor("text_color").to(device)
    pairs = torch.cartesian_prod(torch.arange(12), torch.arange(8))
    i, j = pairs.T
    reserve = (j - 3 * i - 1) % 4 == 0
    s, c = pairs[~reserve].T
    t, u = pairs[reserve].T
    images = torch.cat([teacher(a) for a in SHAPES])
    train = images[~reserve].to(device)
    enc = encoder()
    dec = decoder()
    meta = {
        "parent": parent,
        "colors": json.dumps(COLORS),
        "shapes": json.dumps(SHAPES),
        "version": "193",
    }
    for net, name in [(enc, "encoder"), (dec, "decoder")]:
        p = VIS / f"vae_approx/taesd_{name}.safetensors"
        net.load_state_dict(load_file(p))
        net.to(device).eval()
        meta[name] = sha(p)
    z = torch.cat([enc(b) for b in train.split(6)])
    w = fit(train, s, c, hs, hc, z)
    w.update({"dec." + k: v for k, v in dec.state_dict().items()})
    w.update(text_shape=hs, text_color=hc)
    file = dest / "paint.safetensors"
    save_file(w, file, metadata=meta)
    del w, enc, dec
    w = load_file(file, device=device)
    dec = load_decoder(w)
    # Only here are reserved targets read. No training images or output stencils at inference.
    actual = images[reserve].to(device)
    colors = torch.stack([color_vector(train[c == j]).mean(0) for j in range(8)])
    shapes = torch.stack([outline(train[s == j]).mean(0) for j in range(12)])
    trials = {}
    for k, A, B, mix in [
        ("additive", t, u, False),
        ("swap_color", t, (u + 1) % 8, True),
        ("swap_shape", (t + 1) % 12, u, True),
        ("product", t, u, True),
    ]:
        out = render(w, hs[A], hc[B], dec, mix)
        cc = torch.cdist(color_vector(out), colors).argmin(-1).cpu()
        ss = torch.cdist(outline(out), shapes).argmin(-1).cpu()
        mse = ((out - actual) ** 2).mean((1, 2, 3))
        trials[k] = dict(
            shape=int((ss == t).sum()),
            color=int((cc == u).sum()),
            both=int(((ss == t) & (cc == u)).sum()),
            mean_psnr=float((-10 * mse.log10()).mean()),
            mse=float(mse.mean()),
            items=[
                dict(
                    shape=SHAPES[int(a)],
                    color=COLORS[int(b)],
                    read_shape=SHAPES[int(x)],
                    read_color=COLORS[int(y)],
                    mse=float(d),
                )
                for a, b, x, y, d in zip(t, u, ss, cc, mse)
            ],
        )
        log(k, {a: b for a, b in trials[k].items() if a != "items"})
        if k in ("additive", "product"):
            grid = (
                out.reshape(4, 6, 3, 128, 128)
                .permute(2, 0, 3, 1, 4)
                .reshape(3, 512, 768)
            )
            save_image(grid, dest / (k + ".png"))
    write(
        dest / "evidence.json",
        dict(
            weights=sha(file),
            meta=meta,
            training=pairs[~reserve].tolist(),
            reserved=pairs[reserve].tolist(),
            trials=trials,
        ),
    )


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
