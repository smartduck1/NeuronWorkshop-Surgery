from base194 import *
from data193 import *


def reserve(file):
    need(not file.exists(), "new panel required")
    d = np.load(PRE / "photos.npz")
    known = set(d["index"][d["split"] == 3])
    hashed = {hashlib.sha256(memoryview(x)).digest() for x in d["image"]}
    for sub in ["prospect", "replica"]:
        a = np.load(PRE / sub / "replica.npz")
        known.update(a["index"])
        hashed.update(hashlib.sha256(memoryview(x)).digest() for x in a["image"])
    need(len(known) == 3200, "old panels overlap")
    path = PRE / "test.parquet"
    need(sha(path) == read(PRE / "photos.json")["files"]["test"], "test source changed")
    data = pq.read_table(str(path), columns=["img", "label"])
    y = data["label"].to_numpy()
    photos = data["img"].combine_chunks().field("bytes")
    rng = np.random.default_rng(194001)
    ids = []
    images = []
    for k in range(10):
        n = 0
        for i in rng.permutation(np.flatnonzero(y == k)):
            if i in known:
                continue
            im = np.array(Image.open(io.BytesIO(photos[int(i)].as_py())).convert("RGB"))
            key = hashlib.sha256(memoryview(im)).digest()
            if key in hashed:
                continue
            hashed.add(key)
            ids.append(i)
            images.append(im)
            n += 1
            if n == 300:
                break
        need(n == 300, "missing rows")
    perm = rng.permutation(len(ids))
    with file.open("xb") as f:
        np.savez(
            f,
            image=np.array(images)[perm],
            index=np.array(ids)[perm],
            label=y[ids][perm],
        )
    write(
        file.with_suffix(".json"),
        dict(sha=sha(file), seed=194001, old=3200, count=len(ids), source=sha(path)),
    )


if __name__ == "__main__":
    reserve(Path("reserved.npz"))
