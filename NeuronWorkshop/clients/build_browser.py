"""Build the standalone offline Workshop document from a checked source release.

Use Python 3.10+. The build verifies all Workshop source hashes, the pinned
Pyodide distribution and every wheel against its bundled lock. With no
--download, supply pyodide.tgz and the requested wheels in the vendor folder.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

SOURCE = Path(__file__).resolve().parents[1]
CLIENTS = SOURCE / "clients"
UI = SOURCE / "workshop_core" / "ui"
VERSION = "314.0.8"
NPM = "https://registry.npmjs.org/pyodide/-/pyodide-" + VERSION + ".tgz"
SRI = "74Wq1kXOC+CCEzAfxuRAO701nAcCMLjf8NrwvWpu8S41dVMXwXmLQ05dYB+F4e46AdnGo0oq7YHSVUpHsoarLQ=="
MODULES = ["numpy", "safetensors", "zstandard", "msgpack", "pillow", "protobuf"]
RUNTIME = [
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "pyodide-lock.json",
    "python_stdlib.zip",
]


def require(value, message):
    if not value:
        raise ValueError(message)


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def assets(vendor, download=False):
    """Get only pinned, unmodified upstream files. All downloads are build-time only."""

    def get(name, url, algorithm, expected):
        require(Path(name).name == name and ".." not in name, "Invalid local asset")
        dest = vendor / name
        if dest.is_file():
            raw = dest.read_bytes()
        else:
            require(
                download,
                "Missing pinned vendor asset "
                + name
                + ". Use --download during a connected build.",
            )
            with urlopen(url, timeout=120) as response:
                raw = response.read()
        require(
            hashlib.new(algorithm, raw).digest() == expected,
            "Checksum mismatch for " + name,
        )
        if not dest.exists():
            vendor.mkdir(exist_ok=True, parents=True)
            with dest.open("xb") as f:
                f.write(raw)
        return raw

    raw = get("pyodide.tgz", NPM, "sha512", base64.b64decode(SRI))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as bundle:
        files = {key: bundle.extractfile("package/" + key).read() for key in RUNTIME}
    lock = json.loads(files["pyodide-lock.json"])
    require(lock["info"]["python"] == "3.14.2", "Unknown WASM interpreter build")
    seen = set()
    notices = [
        (CLIENTS / "Browser-notices.txt").read_text("utf8"),
        "Pyodide " + VERSION,
        NPM,
        "SHA-512 (base64) " + SRI,
    ]

    def include(key):
        if key in seen:
            return
        seen.add(key)
        entry = lock["packages"][key]
        for dep in entry["depends"]:
            include(dep)
        name = entry["file_name"]
        url = "https://cdn.jsdelivr.net/pyodide/v" + VERSION + "/full/" + name
        files[name] = get(name, url, "sha256", bytes.fromhex(entry["sha256"]))
        notices.extend(
            [entry["name"] + " " + entry["version"], url, "SHA-256 " + entry["sha256"]]
        )
        with zipfile.ZipFile(io.BytesIO(files[name])) as wheel:
            for file in wheel.namelist():
                if ".dist-info/licenses/" in file and not file.endswith("/"):
                    notices.extend([file, wheel.read(file).decode("utf8", "replace")])

    for k in MODULES:
        include(k)
    # TFLite uses two pure Python distributions read directly from their wheels.
    standalone = {
        "flatbuffers": (
            "https://files.pythonhosted.org/packages/e6/7f/bcc7654037a71c703a330be75a85a76b0b548c8d0edbfe092a662d268724/flatbuffers-26.12.11-py3-none-any.whl",
            "d66fbef33012bcb895eed8254f91ced8c3d5ef4ed6019ae3fe96195edd53e6b3",
        ),
        "tflite": (
            "https://files.pythonhosted.org/packages/db/9b/f35d52989cb458a911f1ed4164b37dcf6559237b73c962c09ed0b6cecd4f/tflite-2.18.0-py2.py3-none-any.whl",
            "a49a4316530377c597bb272176c12d5d3c4453640118b068c93a8c3cc6c5c2c1",
        ),
    }
    for key, (url, digest) in standalone.items():
        data = get(url.split("/")[-1], url, "sha256", bytes.fromhex(digest))
        files[key + ".whl"] = data
        notices.extend([key, url, "SHA-256 " + digest])
        with zipfile.ZipFile(io.BytesIO(data)) as wheel:
            for name in wheel.namelist():
                if name.endswith("/LICENSE"):
                    notices.extend([name, wheel.read(name).decode("utf-8")])
    ort_url = "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz"
    integrity = "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
    raw = get("onnxruntime-web.tgz", ort_url, "sha512", base64.b64decode(integrity))
    notices.extend(
        [
            "ONNX Runtime Web 1.31.1",
            ort_url,
            "SHA-512 (base64) " + integrity,
            (CLIENTS / "Browser-ONNX-notices.txt").read_text("utf-8"),
        ]
    )
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as bundle:
        for key in ("ort.wasm.bundle.min.mjs", "ort-wasm-simd-threaded.wasm"):
            files[key] = bundle.extractfile("package/dist/" + key).read()
    require(
        hashlib.sha256(files["ort-wasm-simd-threaded.wasm"]).hexdigest()
        == "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d",
        "Unexpected inference binary",
    )
    return files, "\n\n".join(notices).encode("utf8")


def application():
    """Read the source distribution. Do not traverse the parent computer."""
    data = io.BytesIO()
    manifest = (SOURCE / "SHA256SUMS").read_bytes()
    seen = set()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as archive:

        def append(key, content):
            p = zipfile.ZipInfo(key, (1980, 1, 1, 0, 0, 0))
            p.compress_type = zipfile.ZIP_DEFLATED
            p.create_system = 3
            p.external_attr = (0o100755 if key.endswith(".sh") else 0o100644) << 16
            archive.writestr(p, content, compresslevel=5)

        for line in manifest.decode("ascii").splitlines():
            key = line[66:]
            path = SOURCE / key
            require(
                key not in seen
                and not path.is_symlink()
                and path.resolve().is_relative_to(SOURCE)
                and path.relative_to(SOURCE).as_posix() == key
                and ".." not in Path(key).parts,
                "Bad source entry",
            )
            seen.add(key)
            content = path.read_bytes()
            require(
                hashlib.sha256(content).hexdigest() + "  " + key == line,
                "Source hash mismatch " + key,
            )
            append(key, content)
        append("SHA256SUMS", manifest)
    return data.getvalue()


def build(dest, vendor, *, download=False):
    require(
        not dest.exists() and not dest.is_relative_to(SOURCE),
        "Choose a fresh location outside the source directory",
    )
    files, notices = assets(vendor, download)
    files["application.zip"] = application()
    scripts = {
        k: encode((UI / k).read_bytes())
        for k in ("trace.js", "library.js", "workshop.js")
    }
    scripts["browser-engine.js"] = encode((CLIENTS / "browser-engine.js").read_bytes())
    payload = dict(
        runtime={k: encode(data) for k, data in files.items()},
        ui=scripts,
        modules=MODULES,
        notices=encode(notices),
    )
    script = (CLIENTS / "browser-host.js").read_text("utf8")
    css = "\n".join(
        (
            p.read_text("utf8")
            for p in (UI / "workshop.css", UI / "trace.css", CLIENTS / "browser.css")
        )
    )
    require(
        "</script" not in script.lower() and "</style" not in css.lower(),
        "Escaping required",
    )
    mark = "data:image/svg+xml;base64," + encode((UI / "mark.svg").read_bytes())
    body = (
        (UI / "index.html").read_text("utf8").split("<body>", 1)[1].split("</body>")[0]
    )
    body = body.replace("mark.svg", mark).replace(
        "Portable edition · 208", "Browser edition · 208"
    )
    body = body.replace(
        '<header id="top"></header>',
        '<header id="top"></header><div id="drive-host"></div>',
    )
    body = body.replace(
        "<p>Opening local tools…</p>",
        '<p id="load-info">Preparing the offline workspace…</p>',
    )
    digest = encode(hashlib.sha256(script.encode()).digest())
    security = f"default-src 'none'; script-src 'sha256-{digest}' blob: 'wasm-unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; worker-src blob:; connect-src 'none'; base-uri 'none'; form-action 'none'; object-src 'none'"
    html = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        + f'<meta http-equiv="Content-Security-Policy" content="{security}"><meta name="referrer" content="no-referrer">'
        + f'<title>Neuron Workshop · Offline browser</title><link rel="icon" href="{mark}"><style>{css}</style></head><body>'
        + body
        + '<script type="application/json" id="workshop-payload">'
        + json.dumps(payload, separators=(",", ":"))
        + "</script><script>"
        + script
        + "</script></body></html>\n"
    )
    data = html.encode("utf8")
    with dest.open("xb") as out:
        out.write(data)
    print(
        json.dumps(
            dict(
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                pyodide=VERSION,
                modules=MODULES,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vendor", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    build(args.output.resolve(), args.vendor.resolve(), download=args.download)
