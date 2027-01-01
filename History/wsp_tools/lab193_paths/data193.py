"""Stratified non-overlapping CIFAR-10 benchmark. No test rows used by the optimizer."""

from base193 import *
import numpy as np
from PIL import Image
import io
import pyarrow.parquet as pq


def prepare(root, dest):
    need(not dest.exists(), "use a new panel")
    X = []
    Y = []
    S = []
    index = []
    for key, counts in [("train", [160, 16, 16]), ("test", [60])]:
        path = root / (key + ".parquet")
        d = pq.read_table(str(path), columns=["img", "label"])
        y = d["label"].to_numpy()
        photos = d["img"].combine_chunks().field("bytes")
        rng = np.random.default_rng(193)
        for c in range(10):
            ids = rng.permutation(np.flatnonzero(y == c))
            j = 0
            for s, n in enumerate(counts):
                for i in ids[j : j + n]:
                    im = Image.open(io.BytesIO(photos[int(i)].as_py())).convert("RGB")
                    need(im.size == (32, 32), "shape")
                    X.append(np.array(im))
                    Y.append(c)
                    S.append(s if key == "train" else 3)
                    index.append(int(i))
                j += n
    image = np.asarray(X)
    keys = [hashlib.sha256(memoryview(x)).hexdigest() for x in image]
    split = np.asarray(S)
    need(len(set(keys)) == len(keys), "duplicate pictures in panel")
    with dest.open("xb") as f:
        np.savez(f, image=image, label=np.array(Y), split=split, index=np.array(index))
    write(
        dest.with_suffix(".json"),
        dict(
            source="https://huggingface.co/datasets/uoft-cs/cifar10/tree/main/plain_text",
            files={key: sha(root / (key + ".parquet")) for key in ["train", "test"]},
            panel=sha(dest),
            classes=LABELS,
            counts=np.bincount(split).tolist(),
        ),
    )
    log(image.shape, np.bincount(split))


if __name__ == "__main__":
    prepare(*(Path(x) for x in sys.argv[1:]))
