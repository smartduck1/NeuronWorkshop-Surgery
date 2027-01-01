"""Second photo replication, with new test rows excluded from the discovery, controls and original test."""

from data193 import *


def build(out, third=False):
    out.mkdir()
    d = np.load(ROOT / "photos.npz")
    seen = set(d["index"][d["split"] == 3])
    hashes = {hashlib.sha256(memoryview(x)).hexdigest() for x in d["image"]}
    seed = 19320 if third else 19319
    count = 200 if third else 60
    if third:
        old = np.load(ROOT / "replica/replica.npz")
        seen.update(old["index"])
        hashes.update(hashlib.sha256(memoryview(x)).hexdigest() for x in old["image"])
    path = ROOT / "test.parquet"
    need(sha(path) == read(ROOT / "photos.json")["files"]["test"], "corpus changed")
    table = pq.read_table(str(path), columns=["img", "label"])
    y = table["label"].to_numpy()
    photos = table["img"].combine_chunks().field("bytes")
    rng = np.random.default_rng(seed)
    rows = []
    images = []
    for c in range(10):
        n = 0
        for j in rng.permutation(np.flatnonzero(y == c)):
            if j in seen:
                continue
            im = np.asarray(
                Image.open(io.BytesIO(photos[int(j)].as_py())).convert("RGB")
            )
            key = hashlib.sha256(memoryview(im)).hexdigest()
            if key in hashes:
                continue
            hashes.add(key)
            rows.append(j)
            images.append(im)
            n += 1
            if n == count:
                break
        need(n == count, "incomplete panel")
    np.savez(
        out / "replica.npz",
        image=np.asarray(images),
        label=y[rows],
        index=np.asarray(rows),
    )
    write(
        out / "replica.json",
        dict(
            file=sha(out / "replica.npz"),
            excludes=sha(ROOT / "photos.npz"),
            source=sha(path),
            n=len(rows),
            seed=seed,
            extra_exclusion=sha(ROOT / "replica/replica.npz") if third else None,
        ),
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]), "--third" in sys.argv)
