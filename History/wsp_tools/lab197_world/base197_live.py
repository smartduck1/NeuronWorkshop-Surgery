"""Bounded fetcher for an official public traffic video stream. No local camera access."""

import time, json, subprocess, sys, datetime, hashlib, re
from pathlib import Path
from urllib.parse import urljoin, urlparse

BASE = "https://wzmedia.dot.ca.gov/D3/5_Pocket_Rd_OC_SAC5_SB.stream/playlist.m3u8"


def request(url):
    u = urlparse(url)
    if u.hostname != "wzmedia.dot.ca.gov" or u.scheme != "https":
        raise ValueError("unexpected stream host")
    return subprocess.check_output(
        ["curl.exe", "-sfS", "--max-time", "18", "--max-filesize", "5500000", url],
        creationflags=0x08000000,
    )


def collect(folder, n):
    folder.mkdir()
    records = []
    seen = set()
    start = time.monotonic()
    while len(records) < n and time.monotonic() - start < n * 15 + 25:
        try:
            main = request(BASE).decode().splitlines()
            child = urljoin(BASE, next(k for k in main if k.endswith("m3u8")))
            chunks = request(child).decode().splitlines()
            for f in chunks:
                if not f.endswith(".ts"):
                    continue
                match = re.search(r"_(\d+)\.ts$", f)
                if not match:
                    continue
                index = int(match[1])
                if index in seen or len(records) >= n:
                    continue
                data = request(urljoin(child, f))
                if len(data) < 4096 or data[0] != 71:
                    continue
                dest = folder / (str(index) + ".ts")
                with dest.open("xb") as g:
                    g.write(data)
                entry = dict(
                    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    index=index,
                    sha=hashlib.sha256(data).hexdigest(),
                    source=BASE,
                )
                records.append(entry)
                seen.add(index)
                print(index, len(data), flush=True)
                with (folder / "journal.jsonl").open("a") as h:
                    h.write(json.dumps(entry) + "\n")
        except (
            subprocess.CalledProcessError,
            StopIteration,
            UnicodeDecodeError,
        ) as err:
            print("stream unavailable", type(err).__name__, flush=True)
        if len(records) < n:
            time.sleep(7)
    if len(records) < 3:
        raise ValueError("insufficient consecutive segments")


if __name__ == "__main__":
    collect(Path(sys.argv[1]), int(sys.argv[2]))
