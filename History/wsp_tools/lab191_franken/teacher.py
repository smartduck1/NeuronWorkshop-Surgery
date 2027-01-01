"""Image and audio feature extractors for synthetic digit tasks."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageFont, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.signal import stft


def glyph(d, face="arial", angle=0, x=0, y=0, scale=1):
    font = ImageFont.truetype(str(Path("C:/Windows/Fonts") / (face + ".ttf")), 96)
    canvas = Image.new("L", (136, 136))
    p = ImageDraw.Draw(canvas)
    l, t, r, b = p.textbbox((0, 0), str(d), font=font)
    p.text(((136 - r - l) / 2, (136 - t - b) / 2), str(d), font=font, fill=255)
    box = canvas.getbbox()
    crop = canvas.crop(box)
    ratio = 79 * scale / crop.height
    w, h = round(crop.width * ratio), round(crop.height * ratio)
    temp = Image.new("L", (96, 96))
    temp.paste(crop.resize((w, h)), ((96 - w) // 2 + x, (96 - h) // 2 + y))
    return (
        np.asarray(
            temp.rotate(float(angle), Image.Resampling.BILINEAR).resize(
                (16, 16), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        )
        / 255
    )


def features(wave):
    _, _, z = stft(wave, 8000, nperseg=320, noverlap=240, nfft=320)
    a = np.log1p(300 * np.abs(z.T))
    # Re-sample the active region to 14 time bins. Ignore padding.
    ix = np.where(np.abs(wave) > 0.012)[0]
    if len(ix) < 12:
        raise ValueError("need audible samples")
    edges = np.linspace(max(0, ix[0] // 80 - 1), min(len(a), ix[-1] // 80 + 2), 15)
    return np.stack(
        [a[int(i) : max(int(i) + 1, int(j))].mean(0) for i, j in zip(edges, edges[1:])]
    )
