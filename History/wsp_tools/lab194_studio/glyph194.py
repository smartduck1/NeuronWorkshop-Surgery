"""Training only. Teach 36 glyphs as color-conditioned latent fields with the host letter states."""

from base194 import *
from paint193 import *
from PIL import ImageDraw, ImageFont
from safetensors import safe_open


def glyphs(out):
    from scipy.ndimage import gaussian_filter, distance_transform_edt

    out.mkdir()
    torch.set_num_threads(6)
    w = load_file(PRE / "paint/paint.safetensors")
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    with safe_open("concepts.safetensors", framework="pt") as f:
        need(json.loads(f.metadata()["names"])[:36] == list(chars), "bad concept order")
        letter = f.get_tensor("states")[:36].double()
    enc = encoder()
    enc.load_state_dict(load_file(VIS / "vae_approx/taesd_encoder.safetensors"))
    enc.eval().requires_grad_(False)
    fontpath = Path("C:/Windows/Fonts/DejaVuSans-Bold.ttf")
    font = ImageFont.truetype(str(fontpath), 340)
    palette = (
        torch.tensor(
            [
                list(bytes.fromhex(s))
                for s in [
                    "ff4747",
                    "ff8a25",
                    "ffda35",
                    "63de58",
                    "22dec7",
                    "388cff",
                    "954bff",
                    "ff53a3",
                ]
            ]
        )
        / 255.0
    )
    u, d, v = torch.linalg.svd(letter, full_matrices=False)
    S = v.T / d
    shape = (letter @ S).float()
    color = w["text_color"] @ w["C"]
    X = []
    Y = []
    reserved = []
    for i, ch in enumerate(chars):
        im = Image.new("L", (384, 384))
        dr = ImageDraw.Draw(im)
        a, b, c, e = dr.textbbox((0, 0), ch, font=font)
        dr.text((192 - (a + c) / 2, 192 - (b + e) / 2), ch, font=font, fill=255)
        mask = np.array(im) > 127
        h = gaussian_filter(np.sqrt(distance_transform_edt(mask).clip(0, 20)) * 5, 1.8)
        dy, dx = np.gradient(h)
        shine = np.clip(
            (1 + 0.48 * dy + 0.35 * dx) / np.sqrt(1 + dx * dx + dy * dy), 0.1, 1.2
        )
        fg = palette[:, :, None, None] * (
            0.75 + torch.tensor(shine).float() * 0.34
        ) + 0.13 * (torch.tensor(shine).float() ** 5)
        bg = torch.tensor([0.06, 0.10, 0.175])[:, None, None]
        frames = torch.where(torch.from_numpy(mask), fg, bg).clamp(0, 1)
        frames = nn.functional.avg_pool2d(frames, 4)
        emb = enc(frames)
        train = [j for j in range(8) if (i * 3 + j) % 8 != 1]
        X.append(basis(shape[i].expand(len(train), -1), color[train], True))
        Y.append(emb[train].flatten(1))
        reserved.append((i, (1 - 3 * i) % 8))
    x = torch.cat(X).double()
    y = torch.cat(Y).double()
    weight = torch.linalg.solve(x.T @ x + torch.eye(x.shape[1]) * 0.0001, x.T @ y)
    base = enc(torch.tensor([0.06, 0.10, 0.175]).view(1, 3, 1, 1).expand(1, 3, 96, 96))[
        0, :, 5, 5
    ]
    save_file(
        {
            "letters": S.float().contiguous(),
            "field": weight.float().contiguous(),
            "background": base.contiguous(),
        },
        out / "glyph.safetensors",
        metadata={"alphabet": chars, "host": read(MODEL / "experiment.json")["model"]},
    )
    write(
        out / "fit.json",
        dict(
            font=sha(fontpath),
            pairs=len(x),
            heldout=reserved,
            weights=sha(out / "glyph.safetensors"),
        ),
    )


if __name__ == "__main__":
    glyphs(Path(sys.argv[1]))
