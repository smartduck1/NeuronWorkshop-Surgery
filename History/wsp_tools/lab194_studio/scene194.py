"""Structured scene inference. Place learned latent fields on a common canvas and decode it once."""

from base194 import *
from paint193 import *
from safetensors import safe_open
import math
from torch.nn import functional as F

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
SHAPE = "star heart moon cloud bolt ring diamond flower drop tree apple fish".split()
COLOR = "red orange yellow green teal blue purple pink".split()


class Canvas:
    def __init__(self, art, chars, states):
        self.art = art
        self.g = chars
        self.s = states
        self.net = load_decoder(art)
        self.device = art["S"].device

    @staticmethod
    def cached(device):
        return Canvas(
            load_file(PRE / "paint/paint.safetensors", device=device),
            load_file(LAB / "alphabet/glyph.safetensors", device=device),
            load_file(LAB / "concepts.safetensors", device=device),
        )

    def field(self, kind, k, col):
        b = self.s["color"][[COLOR.index(col)]]
        if kind == "shape":
            return latents(self.art, self.s["shape"][[SHAPE.index(k)]], b)
        a = self.s["states"][[LETTERS.index(k)]] @ self.g["letters"]
        return (basis(a, b @ self.art["C"], True) @ self.g["field"]).reshape(
            1, 4, 12, 12
        )

    def plan(self, d):
        W, H = d["canvas"]
        need(
            all(type(n) == int and 128 <= n <= 1536 and n % 8 == 0 for n in [W, H]),
            "invalid dimensions",
        )
        need(0 < len(d["items"]) <= 80, "invalid scene")
        layers = []
        for item in d["items"]:
            x, y = item["at"]
            size = item["size"]
            color = item["color"]
            need(
                0 <= x < W and 0 <= y < H and 16 <= size <= 512 and color in COLOR,
                "invalid placement",
            )
            need(("text" in item) ^ ("shape" in item), "one field type")
            if "text" in item:
                line = item["text"]
                need(
                    0 < len(line) <= 32 and set(line) <= set(LETTERS + " "),
                    "unsupported glyph",
                )
                spacing = size * item.get("tracking", 0.74)
                for j, char in enumerate(line):
                    if char == " ":
                        continue
                    layers.append(
                        (
                            "text",
                            char,
                            x + (j - (len(line) - 1) / 2) * spacing,
                            y,
                            size,
                            color,
                            item,
                        )
                    )
            else:
                layers.append(("shape", item["shape"], x, y, size, color, item))
        need(len(layers) <= 150, "too many fields")
        return layers

    def latent(self, d, phase):
        W, H = d["canvas"]
        scale = d.get("supersample", 1)
        need(
            type(scale) is int
            and scale in [1, 2]
            and (scale == 1 or W * H <= 720 * 1280),
            "unsupported supersampling",
        )
        h = H * scale // 8
        w = W * scale // 8
        y, x = torch.meshgrid(
            torch.arange(h, device=self.device),
            torch.arange(w, device=self.device),
            indexing="ij",
        )
        x = (x.float() * 8 + 4) / scale
        y = (y.float() * 8 + 4) / scale
        bg = self.g["background"].reshape(1, 4, 1, 1)
        field = bg.expand(1, 4, h, w).clone()
        for kind, label, X, Y, size, color, item in self.plan(d):
            theta = phase * 2 * math.pi
            if kind == "shape":
                a, b = item.get("orbit", [0, 0])
                t = theta + item.get("phase", 0.0)
                X += a * (math.cos(t) - math.cos(item.get("phase", 0.0)))
                Y += b * (math.sin(t) - math.sin(item.get("phase", 0.0)))
                size *= 1 + item.get("pulse", 0) * math.sin(theta * 4)
            t = math.radians(
                item.get("angle", 0) + item.get("turn", 0) * math.sin(theta)
            )
            dx = (x - X) * 2 / size
            dy = (y - Y) * 2 / size
            grid = torch.stack(
                (
                    dx * math.cos(t) + dy * math.sin(t),
                    -dx * math.sin(t) + dy * math.cos(t),
                ),
                -1,
            )[None]
            patch = self.field(kind, label, color)
            sample = F.grid_sample(
                patch, grid, align_corners=False, padding_mode="border", mode="bicubic"
            )
            # Window only the outside margins of the learned fields. No letter masks or source pixels.
            r = grid.abs().amax(-1, keepdim=True).permute(0, 3, 1, 2)
            alpha = ((0.98 - r) / (0.23 if kind == "text" else 0.18)).clamp(0, 1)
            if kind == "text":
                alpha = (
                    alpha * ((0.86 - grid[..., 0].abs()) / 0.12).clamp(0, 1)[:, None]
                )
            field = field + (sample - field) * alpha
        return field

    @torch.no_grad()
    def image(self, d, phase=0.0):
        if d.get("adaptive", False):
            # Give small features extra latent resolution while keeping the text and full-size subjects at native pitch.
            detail = [
                i
                for i in d["items"]
                if "shape" in i and i.get("detail", i["size"] <= 80)
            ]
            if detail:
                base = self.image(dict(d, adaptive=False, supersample=1), phase)
                fine = self.image(dict(d, adaptive=False, supersample=2), phase)
                H, W = base.shape[1:]
                y, x = torch.meshgrid(
                    torch.arange(H, device=self.device),
                    torch.arange(W, device=self.device),
                    indexing="ij",
                )
                blend = torch.zeros_like(x, dtype=base.dtype)
                for item in detail:
                    X, Y = item["at"]
                    a, b = item.get("orbit", [0, 0])
                    t0 = item.get("phase", 0.0)
                    t = phase * 2 * math.pi + t0
                    X += a * (math.cos(t) - math.cos(t0))
                    Y += b * (math.sin(t) - math.sin(t0))
                    dist = ((x - X) ** 2 + (y - Y) ** 2).sqrt() / item["size"]
                    blend = torch.maximum(blend, ((0.73 - dist) * 5.0).clamp(0, 1))
                return torch.lerp(base, fine, blend[None])
        z = self.latent(d, phase)
        if d.get("supersample", 1) == 2:
            # Striped decode with overlap to bound peak memory on the 16 GB card.
            blocks = []
            for i in range(0, z.shape[2], 48):
                lo = max(i - 18, 0)
                hi = min(i + 48 + 18, z.shape[2])
                tile = self.net(z[:, :, lo:hi]).clamp(0, 1)
                blocks.append(
                    F.avg_pool2d(tile[:, :, 8 * (i - lo) : 8 * (i + 48 - lo)], 2)
                )
            y = torch.cat(blocks, 2)
        else:
            y = self.net(z).clamp(0, 1)
        need(torch.isfinite(y).all(), "non-finite image")
        return y[0]


if __name__ == "__main__":
    c = Canvas.cached(sys.argv[3] if len(sys.argv) > 3 else "cpu")
    save_image(c.image(read(sys.argv[1])), sys.argv[2])
