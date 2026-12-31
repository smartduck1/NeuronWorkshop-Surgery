"""One history over independently encoded parts of a native model.

A .wspack.json document binds local names to relative paths. It contains no
Python classes or executable model loader. A Diffusers-style model_index.json
directory needs no Workshop descriptor. The tensors in an indexed PyTorch
checkpoint retain their original flat state-dict keys.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from .common import inside, is_link, keys, load, name_ok, relative, require
from .model import Model

_SIDECARS = {
    ".json",
    ".txt",
    ".md",
    ".vocab",
    ".model",
    ".tiktoken",
    ".spm",
    ".jinja",
    ".bpe",
    ".yaml",
    ".yml",
    ".tsv",
    ".csv",
    ".jinja2",
    ".vocabularies",
    ".merges",
    ".spiece",
}
_IDS = re.compile(r"[a-zA-Z0-9_-][a-zA-Z0-9._-]{0,127}\Z")


def sidecar(path):
    return path.suffix.lower() in _SIDECARS or path.name in ("LICENSE", "NOTICE")


def directory(root):
    """Enumerate real files and reject symlinks before loading any tensor files."""
    for p in sorted(root.rglob("*")):
        require(not is_link(p), "Use real files for all model components")
        if p.is_dir():
            continue
        tag = relative(p.relative_to(root).as_posix())
        if tag.startswith((".git/", ".cache/")) or tag == ".gitattributes":
            continue
        require(p.is_file(), f"Invalid model file {tag}")
        yield tag, p


def torch_directory(path):
    return (path / "pytorch_model.bin").is_file() or any(path.glob("*.bin.index.json"))


def lock_embeddings(model, config):
    # Mirror names refer to one trainable embedding in this runtime configuration.
    if type(config) is not dict:
        return
    model.info["tied_embeddings"] = config.get("tie_word_embeddings", "unspecified")
    model.info["model_type"] = config.get("model_type", "unspecified")
    if config.get("tie_word_embeddings") is True:
        pairs = [
            n
            for n in model.slots
            if n.endswith(
                ("embed_tokens.weight", "wte.weight", "lm_head.weight", "shared.weight")
            )
        ]
        if len(pairs) > 1:
            for n in pairs:
                model.slots[n] = replace(
                    model.slots[n],
                    locked="Multiple physical copies of tied embedding weights",
                )


class _Projection(Mapping):
    """Delegate member reads while preserving streamed blocks of the parent overlay."""

    def __init__(self, changes, names):
        self.changes = changes
        self.names = names

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        return iter(self.names)

    def __contains__(self, key):
        return key in self.names

    def __getitem__(self, key):
        return self.changes[self.names[key]]

    def blocks(self, key):
        if hasattr(self.changes, "blocks"):
            yield from self.changes.blocks(self.names[key])
        else:
            yield self[key]


class Components(Model):
    """Namespace each member, validate every asset and delegate native writes."""

    format = "component-pack"

    def __init__(self, path):
        super().__init__(path)
        self.members = {}
        self.joins = {}
        self.lookup = {}
        self.owner = {}
        self.identities = {}
        self.info["components"] = {}

    def _own(self, tag, key):
        key = relative(key)
        require(
            key not in self.owner and key != self.entry,
            f"Repeated component file {key}",
        )
        path = self.add_file(key)
        s = path.stat()
        if s.st_ino:
            identity = (s.st_dev, s.st_ino)
            require(identity not in self.identities, f"Aliased component file {key}")
            self.identities[identity] = key
        self.owner[key] = tag

    def _member(self, tag, model, *, flat=False):
        name_ok(tag)
        require(tag not in self.members, "Repeated model component")
        prefix = model.root.relative_to(self.root)

        def here(key):
            return (prefix / key).as_posix()

        for key in model.files:
            self._own(tag, here(key))
        self.members[tag] = model
        self.joins[tag] = prefix
        self.direct = self.direct and model.direct
        self.info["components"][tag] = dict(
            entry=model.path.relative_to(self.root).as_posix(),
            format=model.format,
            tensors=len(model.slots),
            files=len(model.files),
        )
        for k, s in model.slots.items():
            full = k if flat else tag + "::" + k
            slot = replace(s, name=full, file=here(s.file))
            if s.offset is None:
                self.add(slot)
            else:
                self.add_parts(
                    slot, [(here(f), off, n) for f, off, n in model.segments(s)]
                )
            self.lookup[full] = (tag, k)

    def file_hash(self, key):
        tag = self.owner.get(key)
        if tag is None:
            return super().file_hash(key)
        child = self.members[tag]
        local = self.files[key].relative_to(child.root).as_posix()
        return child.file_hash(local)

    def raw(self, name):
        self.slot(name, edit=False)
        tag, key = self.lookup[name]
        return self.members[tag].raw(key)

    def _split(self, edits):
        per = {}
        for name in edits:
            self.slot(name)
            tag, k = self.lookup[name]
            per.setdefault(tag, {})[k] = name
        return {tag: _Projection(edits, names) for tag, names in per.items()}

    def write(self, folder, edits):
        changed = self._split(edits)
        # A completely untouched component never goes through a container serializer.
        self._copy(
            folder, skip={key for key, tag in self.owner.items() if tag in changed}
        )
        for tag, projection in changed.items():
            dest = folder / self.joins[tag]
            dest.mkdir(parents=True, exist_ok=True)
            self.members[tag].write(dest, projection)

    def verify_copy(self, other, edits):
        require(
            isinstance(other, Components)
            and self.format == other.format
            and self.entry == other.entry
            and self.schema() == other.schema()
            and self.owner == other.owner
            and self.joins == other.joins
            and self.lookup == other.lookup
            and self.files.keys() == other.files.keys(),
            "Component layout changed",
        )
        changed = self._split(edits)
        protected = {key for key, tag in self.owner.items() if tag in changed}
        self._verify_bytes(other, {}, skip=protected)
        for tag, projection in changed.items():
            self.members[tag].verify_copy(other.members[tag], projection)

    def inspect(self):
        report = super().inspect()
        for row in report["items"]:
            tag, k = self.lookup[row["name"]]
            row["component"] = tag
            if self.format != "torch-directory" and row.get("frozen"):
                row["frozen"] = [tag + "::" + n for n in row["frozen"]]
        return report


class Pack(Components):
    """Explicit local-only grouping of direct and container models."""

    def __init__(self, path, *, trusted=False):
        from .formats import open_model

        super().__init__(path)
        d = keys(load(self.path), ["format", "components"], ["sidecars", "description"])
        require(d["format"] == "workshop.pack.v1", "Unknown Workshop component schema")
        members = d["components"]
        require(
            type(members) is dict and 1 <= len(members) <= 4096,
            "Supply a nonempty component map",
        )
        require(
            len({tag.casefold() for tag in members}) == len(members),
            "Ambiguous component names",
        )
        for tag, p in sorted(members.items()):
            require(
                _IDS.fullmatch(tag),
                "Use a short component name with letters, digits, dot, dash or underscore",
            )
            local = inside(self.root, relative(p), file=False)
            require(
                not local.name.lower().endswith(".wspack.json"),
                "Do not nest Workshop pack documents",
            )
            model = open_model(local, trusted=trusted)
            self._member(tag, model)
        extras = d.get("sidecars", [])
        require(type(extras) is list, "List any shared data files")
        for key in extras:
            require(sidecar(Path(relative(key))), "Only data sidecars are accepted")
            self._own(None, key)


class Pipeline(Components):
    """Discover a clean local pipeline containing component weight directories."""

    format = "model-pipeline"

    def __init__(self, path, *, trusted=False):
        from .formats import Safe

        super().__init__(path)
        data = load(inside(self.root, "model_index.json"))
        require(
            type(data) is dict and isinstance(data.get("_class_name"), str),
            "Expected a model_index.json pipeline class",
        )
        self.info["pipeline"] = name_ok(data["_class_name"])
        files = dict(directory(self.root))
        candidates = set()
        for key, p in files.items():
            if p.suffix.lower() in (".safetensors", ".bin"):
                parts = key.split("/")
                require(
                    len(parts) >= 2 and _IDS.fullmatch(parts[0]),
                    "Choose a pipeline with named component folders",
                )
                candidates.add(parts[0])
        require(
            0 < len(candidates) <= 4096,
            "Expected weight directories named in model_index.json",
        )
        for tag in sorted(candidates):
            require(
                type(data.get(tag)) is list
                and len(data[tag]) == 2
                and all(type(s) is str and s for s in data[tag]),
                f"Component {tag} is absent or disabled in model_index.json",
            )
            path = inside(self.root, tag, file=False)
            is_bin = any(
                key.startswith(tag + "/") and key.endswith(".bin") for key in files
            )
            if is_bin:
                require(
                    trusted,
                    "Use trusted=True or --trusted for a pipeline with PyTorch state dictionaries",
                )
                component = TorchDirectory(
                    path,
                    model_names=("pytorch_model.bin", "diffusion_pytorch_model.bin"),
                )
            else:
                component = Safe(path)
            self._member(tag, component.validate())
        for key, p in files.items():
            if key not in self.files:
                require(
                    sidecar(p),
                    f"Unexpected pipeline asset {key}. Use clean model data only.",
                )
                self._own(None, key)


class TorchDirectory(Components):
    """One trusted PyTorch state dictionary or a local index and all its shards."""

    format = "torch-directory"

    def __init__(self, path, *, model_names=("pytorch_model.bin",)):
        from .torch_zip import open_torch

        super().__init__(path)
        files = dict(directory(self.root))
        indices = [key for key in files if key.endswith(".bin.index.json")]
        require(
            len(indices) <= 1 and all("/" not in key for key in indices),
            "Use one top-level PyTorch index",
        )
        weights = {key for key, p in files.items() if p.suffix.lower() == ".bin"}
        require(bool(weights), "Missing PyTorch shards")
        expected = None
        if indices:
            body = load(files[indices[0]])
            require(
                type(body) is dict and type(body.get("weight_map")) is dict,
                "Expected a PyTorch shard map",
            )
            expected = {name_ok(k): relative(v) for k, v in body["weight_map"].items()}
            require(
                set(expected.values()) == weights,
                "Shards disagree with the PyTorch index",
            )
        else:
            require(
                len(weights) == 1 and next(iter(weights)) in model_names,
                "Use a canonical pytorch_model.bin or its index",
            )
        for key, p in files.items():
            if key in weights:
                continue
            require(
                sidecar(p), f"Unexpected PyTorch asset {key}. Use a clean data folder."
            )
            self._own(None, key)
        for key in sorted(weights):
            child = open_torch(files[key]).validate()
            self._member(key, child, flat=True)
        if expected is not None:
            require(
                expected == {k: s.file for k, s in self.slots.items()},
                "PyTorch tensor-to-shard mapping mismatch",
            )
        self.info.update(indexed=bool(indices), shards=len(weights))
        if "config.json" in self.files:
            lock_embeddings(self, load(self.files["config.json"]))
