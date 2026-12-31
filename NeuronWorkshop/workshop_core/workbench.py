"""Use the same library functions with arrays from any Workshop model.

The Python Workbench passes ordinary arguments and returns native objects.
A trusted local plan can connect several functions and write data-only
artifacts for a separate stage. Plans have the authority of Python code.
Review them before execution. The browser never accepts general programs.
"""

from __future__ import annotations

from dataclasses import dataclass, is_dataclass, fields
from functools import lru_cache
import importlib
import inspect
from pathlib import Path
import re
import sys

import numpy as np

from .common import (
    canonical,
    check_digest,
    digest,
    hashfile,
    inside,
    json_new,
    keys,
    load,
    loads,
    name_ok,
    optional,
    publish_dir,
    relative,
    require,
    WorkshopError,
)
from . import partition

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Tool:
    """A public symbol recorded from the supplied modules. No execution until call or resolve."""

    key: str
    module: str
    symbol: str
    signature: str
    description: str
    file: str
    sha256: str
    origin: str

    @property
    def qualified(self):
        return self.module + "." + self.symbol

    def resolve(self, *, on=None):
        """Bind a class, function or method, checking that an instance has the requested type."""
        folder = ROOT.joinpath(*self.module.split(".")).with_suffix(".py")
        require(
            folder.is_file() and hashfile(folder) == self.sha256,
            "Tool source changed. Open a fresh session.",
        )
        module = importlib.import_module(self.module)
        require(
            Path(module.__file__).resolve() == folder.resolve(),
            "A different installation shadowed the selected tool",
        )
        base, _, member = self.symbol.partition(".")
        item = getattr(module, base)
        if on is not None:
            require(
                member and isinstance(item, type) and isinstance(on, item),
                "This method needs an instance of " + base,
            )
            return getattr(on, member)
        if member:
            item = getattr(item, member)
        return item

    def invoke(self, *args, on=None, **kwargs):
        """User-provided code remains responsible for architecture, dtype, shape and permissions."""
        return self.apply(args, kwargs, on=on)

    def apply(self, args, kwargs, *, on=None):
        obj = self.resolve(on=on)
        if not callable(obj):
            require(
                on is not None and not args and not kwargs,
                "Read a property on its instance without arguments",
            )
            return obj
        try:
            signature = inspect.signature(obj)
        except (TypeError, ValueError):
            signature = None
        if signature is not None:
            try:
                signature.bind(*args, **kwargs)
            except TypeError as e:
                raise WorkshopError(f"{self.key}{signature} — {e}") from e
        return obj(*args, **kwargs)


@lru_cache(maxsize=1)
def _library():
    file = ROOT / "workshop_core" / "ui" / "library.js"
    prefix = b"window.WORKSHOP_LIBRARY="
    if not file.is_file():
        return None
    data = file.read_bytes().strip()
    if not data.startswith(prefix) or not data.endswith(b";"):
        return None
    return loads(data[len(prefix) : -1])


def _installed_index():
    """Use the offline browser index only while its source files match this installation."""
    data = _library()
    if data is None or "modules" not in data:
        return None
    names = {
        p.relative_to(ROOT).as_posix()
        for root in ("neuronkit", "wsp_tools", "workshop_core", "workshop_lab")
        for p in (ROOT / root).rglob("*.py")
        if p.name != "__init__.py" and "__pycache__" not in p.parts
    }
    if names != {m["path"] for m in data["modules"]}:
        return None
    out = []
    for module in data["modules"]:
        if not module.get("source_sha256"):
            return None
        path = module["path"]
        if (
            path[:-3].replace("/", ".") != module["name"]
            or hashfile(ROOT / path) != module["source_sha256"]
        ):
            return None
        tools = [
            dict(
                name=a["name"],
                call=a["signature"],
                summary=a["description"],
                **{"from": a.get("origin", module["name"])},
            )
            for a in module["symbols"]
            if a.get("source_kind") == "public"
        ]
        out.append(
            dict(source=path, module=module["name"], name=module["alias"], api=tools)
        )
    return sorted(out, key=lambda m: m["source"])


@lru_cache(maxsize=1)
def _registry():
    """Read installed source and aliases. No model libraries are imported."""
    from neuronkit.catalog import entries

    index = {}
    modules = {}
    for row in _installed_index() or entries():
        module = row["module"]
        path = row["source"]
        checksum = hashfile(ROOT / path)
        members = []
        for s in row["api"]:
            symbol = s["name"]
            tool = Tool(
                row["name"] + "." + symbol,
                module,
                symbol,
                s["call"],
                s["summary"],
                path,
                checksum,
                s.get("from", module),
            )
            for key in (tool.key, tool.qualified):
                require(key not in index, "Conflicting public API identifier " + key)
                index[key] = tool
            members.append(tool)
        for key in (row["name"], module):
            require(key not in modules, "Conflicting module name " + key)
            modules[key] = tuple(members)
    return index, modules


def tools(module=None):
    """Return public tools on disk. Use a full module name or a short alias from the library."""
    index, modules = _registry()
    if module is None:
        return tuple(t for k, t in index.items() if k == t.key)
    require(module in modules, "Unknown library module " + str(module))
    return modules[module]


def lookup(key):
    """Resolve a library identifier to its signature and source digest without importing the backend."""
    index, _ = _registry()
    name_ok(key, "tool")
    require(
        key in index,
        "Unknown tool "
        + key
        + ". Use the module and public name from the Tool library.",
    )
    return index[key]


def _identifier(name):
    require(
        type(name) is str and re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,95}", name),
        "Use a short step identifier",
    )
    return name


def _walk(x):
    if type(x) is list:
        for v in x:
            yield from _walk(v)
    if type(x) is not dict:
        return
    special = [k for k in x if k.startswith("$")]
    if not special:
        for v in x.values():
            yield from _walk(v)
        return
    require(len(special) == 1, "Use one data source per object")
    key = special[0]
    fields = {
        "$use": ["path"],
        "$weight": ["revision"],
        "$array": [],
        "$tuple": [],
        "$file": ["sha256"],
        "$tensor": ["file", "sha256"],
        "$project": [],
        "$tool": [],
        "$literal": [],
        "$variable": [],
        "$parent": [],
        "$json": ["sha256", "path"],
        "$runtime": [],
        "$folder": [],
    }
    require(key in fields, "Unknown plan input " + key)
    allowed = fields[key]
    if key in ("$array", "$tensor", "$weight", "$use"):
        allowed = allowed + ["backend", "dtype", "transpose", "slice"]
    keys(x, [key], allowed)
    if key in ("$tuple", "$array", "$runtime"):
        yield from _walk(x[key])
    if key == "$tensor" and "file" in x:
        yield from _walk(x["file"])
    yield key, x


def _api_record(tool):
    return dict(
        name=tool.qualified,
        source=tool.file,
        sha256=tool.sha256,
        signature=tool.signature,
        origin=tool.origin,
    )


def review(plan):
    """Validate the call graph and list all requested APIs, known files and referenced weights.

    This is a static inspection. It does not certify the safety of the selected code.
    """
    if isinstance(plan, (str, Path)):
        plan = load(plan)
    spec = loads(canonical(plan))
    keys(
        spec,
        ["type", "steps"],
        ["label", "recipe", "variables", "inputs", "reserve", "requires", "checks"],
    )
    require(spec["type"] == "workshop.plan.v1", "Unknown tool plan version")
    name_ok(spec.get("label", "Plan"), "label")
    require(
        type(spec["steps"]) is list and 1 <= len(spec["steps"]) <= 1024,
        "Supply 1 to 1,024 steps",
    )
    variables = spec.get("variables", {})
    require(type(variables) is dict, "Expected variable defaults")
    for name in variables:
        _identifier(name)
    calls = {}
    dependencies = {}
    models = {}
    resources = set()
    prior = set()

    def scan(item):
        found = set()
        for key, x in _walk(item):
            v = x[key]
            if key == "$use":
                require(
                    _identifier(v) in prior, "Unknown or forward step reference " + v
                )
                found.add(v)
            elif key == "$variable":
                require(_identifier(v) in variables, "Unknown variable " + v)
            elif key == "$tool":
                calls[v] = _api_record(lookup(v))
            elif key == "$weight":
                models.setdefault(name_ok(v), set()).add(
                    name_ok(x.get("revision", "selected"))
                )
            elif key == "$tensor":
                name_ok(v, "external tensor name")
                if type(x.get("file")) is str:
                    resources.add(relative(x["file"]))
                else:
                    require(
                        type(x.get("file")) is dict and "$file" in x["file"],
                        "Supply the relative input model file",
                    )
            elif key in ("$file", "$json"):
                resources.add(relative(v))
            elif key in ("$project", "$parent", "$folder"):
                require(v is True, "Use true to pass a context value")
            elif key == "$tuple":
                require(type(v) is list, "Supply a list for a tuple")
            if "sha256" in x:
                check_digest(x["sha256"])
        return found

    for step in spec["steps"]:
        keys(step, ["id", "tool"], ["args", "kwargs", "on", "save"])
        k = _identifier(step["id"])
        require(k not in prior, "Duplicate step " + k)
        tool = lookup(step["tool"])
        calls[step["tool"]] = _api_record(tool)
        require(
            type(step.get("args", [])) is list and type(step.get("kwargs", {})) is dict,
            "Use an array of arguments and an object of keyword arguments",
        )
        refs = scan([step.get("args"), step.get("kwargs")])
        if "on" in step:
            peer = _identifier(step["on"])
            require(peer in prior, "No previous instance with that name")
            refs.add(peer)
        if "save" in step:
            require(
                step["save"] in ("array", "json", "tree"),
                "Save an array, JSON or numeric tree",
            )
        dependencies[k] = sorted(refs)
        prior.add(k)
    require(type(spec.get("checks", [])) is list, "Provide output checks as a list")
    for rule in spec.get("checks", []):
        keys(rule, ["label", "value", "op", "expect"], ["measure"])
        name_ok(rule["label"])
        require(rule["op"] in ("eq", "lt", "gt", "le", "ge"), "Unknown comparison")
        require(
            rule.get("measure", "scalar")
            in ("scalar", "min", "max", "max_abs", "rms", "l2", "count"),
            "Unknown check measure",
        )
        scan([rule["value"], rule["expect"]])
    proposal = spec.get("recipe")
    if "recipe" in spec:
        keys(
            proposal, ["edits"], ["label", "limits", "validation", "exclude", "version"]
        )
        scan(proposal)
    fingerprint = spec.get("inputs")
    if fingerprint is not None:
        keys(fingerprint, ["base", "parent", "weights"])
        check_digest(fingerprint["base"])
        check_digest(fingerprint["weights"])
        if fingerprint["parent"] != "base":
            check_digest(fingerprint["parent"])
    require(
        type(spec.get("reserve", [])) is list, "Pass input panel filenames in reserve"
    )
    for file in spec.get("reserve", []):
        resources.add(relative(file))
    pins = spec.get("requires", {})
    require(type(pins) is dict, "List source SHA-256 digests by public tool name")
    for name, binding in pins.items():
        require(
            name in calls and calls[name]["sha256"] == check_digest(binding),
            "Tool source differs from its pin",
        )
    return dict(
        type="workshop.review.v1",
        digest=digest(spec),
        calls=calls,
        dependencies=dependencies,
        files=sorted(resources),
        used_weights={k: sorted(v) for k, v in models.items()},
        checks=[r["label"] for r in spec.get("checks", [])],
        recipe="recipe" in spec,
        advisory="A plan can call Python code with your permissions. Review the actual plan and modules before execution.",
    )


def _select(x, path):
    require(type(path) is list, "Supply a list of output fields or indices")
    for part in path:
        if (
            is_dataclass(x)
            and type(part) is str
            and part in {k.name for k in fields(x)}
        ):
            x = getattr(x, part)
        elif type(part) is str and isinstance(x, dict):
            require(part in x, "Unknown result key " + part)
            x = x[part]
        else:
            require(
                type(part) is int and part >= 0,
                "Use nonnegative indices or named dictionary fields",
            )
            x = x[part]
    return x


def _numpy(x):
    if type(x).__module__.startswith("torch") and hasattr(x, "detach"):
        x = x.detach().cpu()
        if str(x.dtype) == "torch.bfloat16":
            x = x.float()
        x = x.numpy()
    if hasattr(x, "numpy") and not isinstance(x, np.ndarray):
        x = x.numpy()
    a = np.asarray(x)
    require(a.dtype.kind in "buif" and np.isfinite(a).all(), "Use finite real arrays")
    return a


def _adapt(value, obj, *, always=False):
    """Slice and transpose in NumPy before converting to the chosen host representation."""
    if not always and not set(obj).intersection(
        ("slice", "transpose", "dtype", "backend")
    ):
        return value
    a = _numpy(value)
    if "slice" in obj:
        from .edits import selection

        a = a[selection(a.shape, obj["slice"])]
    if "transpose" in obj:
        order = obj["transpose"]
        require(
            order is True or type(order) is list and all(type(x) is int for x in order),
            "Use true to reverse axes or supply an explicit permutation",
        )
        a = a.transpose(None if order is True else order)
    if "dtype" in obj:
        dt = obj["dtype"]
        require(
            dt
            in (
                "float16",
                "float32",
                "float64",
                "int8",
                "int16",
                "int32",
                "int64",
                "uint8",
                "bool",
            ),
            "Use an explicit supported dtype",
        )
        with np.errstate(over="raise", invalid="raise"):
            a = a.astype(dt)
    backend = obj.get("backend", "numpy")
    if backend == "numpy":
        return a
    if backend == "list":
        return a.tolist()
    if backend == "torch":
        return optional("torch", "torch").from_numpy(a.copy(order="C"))
    if backend == "jax":
        result = optional("jax.numpy", "jax").asarray(a)
        require(
            result.dtype == a.dtype,
            "JAX would narrow this array. Choose the dtype explicitly or enable x64.",
        )
        return result
    if backend == "tensorflow":
        return optional("tensorflow", "tensorflow").convert_to_tensor(a)
    if backend == "mlx":
        return optional("mlx.core", "mlx").array(a)
    if backend == "cupy":
        return optional("cupy", "cupy").asarray(a)
    raise WorkshopError("Unknown array backend")


def _json(x):
    if type(x) in (int, float, str, bool) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, dict) and all(type(k) is str for k in x):
        return {k: _json(v) for k, v in x.items()}
    if is_dataclass(x):
        return {f.name: _json(getattr(x, f.name)) for f in fields(x)}
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return _numpy(x).tolist()


def _is_array(value):
    return isinstance(value, np.ndarray) or (
        hasattr(value, "dtype")
        and hasattr(value, "shape")
        and not isinstance(value, np.generic)
    )


def _record(value):
    if _is_array(value):
        return dict(type="array", dtype=str(value.dtype), shape=list(value.shape))
    if isinstance(value, (list, tuple)):
        return dict(type=type(value).__name__, length=len(value))
    if isinstance(value, dict):
        return dict(type="dict", keys=[str(k)[:180] for k in list(value)[:40]])
    if value is None or type(value) in (str, int, float, bool):
        return dict(
            type=type(value).__name__,
            value=value[:256] if type(value) is str else value,
        )
    return dict(type=type(value).__module__ + "." + type(value).__name__)


def _array_file(folder, key, x):
    a = _numpy(x)
    name = "data-" + _identifier(key) + ".npy"
    path = folder / name
    with path.open("xb") as dest:
        np.save(dest, a, allow_pickle=False)
    return dict(file=name, sha256=hashfile(path))


def _save(folder, key, value, format):
    if format == "array":
        return _array_file(folder, key, value)
    if format == "tree":
        from .tree import save_tree

        path = save_tree(value, folder / ("data-" + _identifier(key)))
    else:
        path = folder / ("data-" + _identifier(key) + ".json")
        json_new(path, _json(value))
    return dict(file=path.relative_to(folder).as_posix(), sha256=hashfile(path))


def _freeze(folder, recipe, where):
    """Detach numerical products from the tool or donor, with a pinned data file per array."""
    out = dict(recipe)
    edits = []
    for i, row in enumerate(recipe["edits"]):
        op = {}
        for key, value in row.items():
            if _is_array(value):
                require(
                    key in ("value", "A", "B", "basis", "reference", "source"),
                    "Pass a numerical output to a tensor field. Convert indices and offsets to lists.",
                )
                value = _array_file(folder, str("edit-") + str(i) + "-" + key, value)
            elif isinstance(value, np.generic):
                value = value.item()
            elif type(value) is dict and "file" in value:
                raise WorkshopError(
                    "Read external data through $tensor so the prepared recipe remains independent"
                )
            op[key] = value
        edits.append(op)
    out.update(edits=edits, binding=where)
    from .edits import edits_by_tensor

    result = loads(canonical(out))
    edits_by_tensor(result)
    return result


def _check(value, expect, rule):
    import operator
    from .common import number

    x = _numpy(value)
    measure = rule.get("measure", "scalar")
    require(
        x.size and (measure != "scalar" or x.ndim == 0),
        "A check needs a scalar or an explicit reduction",
    )
    a = np.asarray(x, dtype=float)
    with np.errstate(over="raise", invalid="raise"):
        stat = {
            "max": a.max,
            "min": a.min,
            "max_abs": lambda: np.abs(a).max(),
            "rms": lambda: np.sqrt(np.mean(a * a)),
            "l2": lambda: np.sqrt(np.sum(a * a)),
            "count": lambda: np.count_nonzero(a),
            "scalar": a.item,
        }[measure]()
    n = number(float(stat))
    v = number(expect)
    ok = getattr(operator, rule["op"])(n, v)
    return dict(
        label=rule["label"],
        measure=measure,
        value=n,
        expect=v,
        op=rule["op"],
        passed=bool(ok),
    )


class Workbench:
    """Pass independent arrays, native objects or public methods between library modules.

    This is a trusted local Python interface. A tool can have effects beyond
    computing a tensor. Check source and data contracts before running a plan.
    The API never starts a tool named by a checkpoint.
    """

    def __init__(self, project, revision="base"):
        self.project = project
        self.revision = revision
        project.ledger.path(revision)

    def binding(self):
        self.project.verify_base()
        return dict(
            base=self.project.base_id,
            parent=self.revision,
            weights=self.project.logical_id(self.revision),
        )

    def weight(self, name, *, revision=None, **options):
        """Fetch the decoded logical weight. Options include slice, transpose, dtype and backend."""
        keys(options, [], ["slice", "transpose", "dtype", "backend"])
        value = self.project.read(name, self.revision if revision is None else revision)
        return _adapt(value, options)

    def window(self,name,index=0,count=32,*,revision=None,**settings):
        """Read one small contiguous region of a large stored tensor into a flat array."""
        from .window import read
        return read(self.project,name,index,count,revision=self.revision if revision is None else revision,**settings)

    def call(self, tool, *args, on=None, **kw):
        """Invoke a public name on ordinary Python values. Return the original result."""
        return lookup(tool).apply(args, kw, on=on)

    def session(self, plan, *, assets=None, variables=None):
        """Prepare a reusable program description. Use execute only for a trusted plan."""
        return Program(self, plan, assets=assets, variables=variables)

    def run(
        self,
        plan,
        output,
        *,
        assets=None,
        variables=None,
        allow_tools=False,
        stage=False,
        validate=None,
    ):
        """Review, execute and optionally stage the prepared recipe. The model file stays unchanged."""
        return self.session(plan, assets=assets, variables=variables).execute(
            output, allow_tools=allow_tools, stage=stage, validate=validate
        )


class Program:
    """A declared sequence of ordinary local tool calls. Use a new program for each execution."""

    def __init__(self, bench, plan, *, assets=None, variables=None):
        self.bench = bench
        if type(plan) is not dict:
            path = Path(plan).resolve(strict=True)
            if assets is None:
                assets = path.parent
            plan = load(path)
        self.spec = loads(canonical(plan))
        self.assets = (
            Path.cwd().resolve()
            if assets is None
            else Path(assets).resolve(strict=True)
        )
        require(self.assets.is_dir(), "Expected a local asset directory")
        self.review = review(self.spec)
        self.params = dict(self.spec.get("variables", {}))
        if variables is not None:
            require(
                type(variables) is dict and variables.keys() <= self.params.keys(),
                "Only override declared variables",
            )
            self.params.update(loads(canonical(variables)))
        self._used = None
        self.outputs = {}
        self._receipts = {}
        self._external = {}
        self._borrowed = set()
        self._used_once = False

    def _target(self, spec):
        path = inside(self.assets, spec)
        if spec not in self._receipts:
            self._receipts[spec] = hashfile(path)
        return path

    def _verify_files(self):
        for name, capture in self._receipts.items():
            require(
                hashfile(inside(self.assets, name)) == capture,
                "A declared input changed while a tool was running",
            )
        for model, snapshot in self._external.values():
            require(
                model.snapshot() == snapshot,
                "A referenced model changed during the plan",
            )

    def _external_tensor(self, node):
        from .formats import open_model

        spec = node["file"]
        if type(spec) is dict:
            spec = spec["$file"]
        path = self._target(spec)
        if "sha256" in node:
            require(
                self._receipts[spec] == node["sha256"],
                "Tensor file differs from its pin",
            )
        if spec not in self._external:
            m = open_model(path, trusted=self.bench.project.trusted)
            self._external[spec] = (m, m.snapshot())
        return self._external[spec][0].read(node["$tensor"]).copy()

    def _value(self, node):
        if type(node) is list:
            return [self._value(v) for v in node]
        if type(node) is not dict:
            return node
        key = next((k for k in node if k.startswith("$")), None)
        if key is None:
            return {k: self._value(v) for k, v in node.items()}
        v = node[key]
        if key == "$literal":
            return loads(canonical(v))
        if key == "$tuple":
            return tuple(self._value(v))
        if key == "$variable":
            return loads(canonical(self.params[v]))
        if key == "$tool":
            return lookup(v).resolve()
        if key == "$parent":
            return self.bench.revision
        if key == "$folder":
            return self._used
        if key == "$project":
            return self.bench.project
        if key == "$runtime":
            from .runners import runner_from_config

            return runner_from_config(
                self._value(v), trusted=self.bench.project.trusted, assets=self.assets
            )
        if key in ("$file", "$json"):
            path = self._target(v)
            if "sha256" in node:
                require(
                    self._receipts[v] == node["sha256"],
                    "The declared file differs from its pin",
                )
            if key == "$file":
                return path
            return _select(load(path), node.get("path", []))
        if key == "$array":
            return _adapt(self._value(v), node, always=True)
        if key == "$use":
            return _adapt(_select(self.outputs[v], node.get("path", [])), node)
        if key == "$tensor":
            return _adapt(self._external_tensor(node), node)
        require(key == "$weight", "Unknown input source")
        ref = node.get("revision", self.bench.revision)
        self._borrowed.add(ref)
        return _adapt(self.bench.weight(v, revision=ref), node)

    def _reserve(self, recipe):
        train = set(partition.checked(recipe.get("exclude", [])))
        validation = set(partition.checked(recipe.get("validation", [])))
        require(not train & validation, "Fitting and validation sets overlap")
        for name in self.spec.get("reserve", []):
            provided = partition.from_panel(load(self._target(name)))
            train.update(provided.get("exclude", []))
            validation.update(provided.get("validation", []))
        for ref in self._borrowed - {self.bench.revision}:
            inherited = partition.reserved(self.bench.project.ledger, ref)
            train.update(inherited["exclude"])
            validation.update(inherited["validation"])
        require(
            not train & validation,
            "Training and validation overlap across inputs or referenced revisions",
        )
        partition.bind(recipe, sorted(train), sorted(validation))
        return recipe

    def execute(self, output, *, allow_tools=False, stage=False, validate=None):
        """Write an immutable audit and detached arrays. Stage only after those artifacts are complete."""
        require(
            allow_tools is True,
            "Review every plan and pass allow_tools=True only for trusted local code",
        )
        require(
            type(stage) is bool and (not stage or self.review["recipe"]),
            "Staging needs a recipe",
        )
        require(
            not self._used_once and not self.outputs,
            "Use a fresh program for another run",
        )
        require(
            validate is None or (stage and callable(validate)),
            "Attach a guard only when staging",
        )
        self._used_once = True
        # The review is repeated immediately before execution.
        require(review(self.spec) == self.review, "Program changed after review")
        bench = self.bench
        binding = bench.binding()
        if "inputs" in self.spec:
            require(
                self.spec["inputs"] == binding,
                "The supplied weights differ from the plan",
            )
        dest = Path(output).resolve()
        model = bench.project.model
        require(
            not dest.is_relative_to(bench.project.root.resolve())
            and not (model.path.is_dir() and dest.is_relative_to(model.path)),
            "Keep results separate from history and model",
        )
        for file in self.review["files"]:
            self._target(file)
        # Check pins before starting any tool, including those used only by later steps.
        for _, node in _walk(
            [self.spec["steps"], self.spec.get("recipe"), self.spec.get("checks")]
        ):
            if "sha256" in node:
                name = node.get("$file", node.get("$json", node.get("file")))
                if type(name) is dict:
                    name = name["$file"]
                require(
                    self._receipts[name] == node["sha256"],
                    "A file differs from its pin",
                )
        saved = {}
        stats = {}
        with publish_dir(dest) as folder:
            self._used = folder / "products"
            self._used.mkdir()
            try:
                for operation in self.spec["steps"]:
                    k = operation["id"]
                    peer = self.outputs.get(operation.get("on"))
                    if "on" in operation:
                        require(
                            peer is not None, "A method cannot bind to a null result"
                        )
                    args = self._value(operation.get("args", []))
                    kw = self._value(operation.get("kwargs", {}))
                    require(
                        type(args) is list and type(kw) is dict,
                        "Expected positional and keyword arguments",
                    )
                    value = lookup(operation["tool"]).apply(args, kw, on=peer)
                    require(
                        not inspect.isawaitable(value),
                        "Use the Python interface for asynchronous tools",
                    )
                    self.outputs[k] = value
                    stats[k] = _record(value)
                    if "save" in operation:
                        saved[k] = _save(folder, k, value, operation["save"])
                checks = [
                    _check(self._value(r["value"]), self._value(r["expect"]), r)
                    for r in self.spec.get("checks", [])
                ]
                ok = all(c["passed"] for c in checks)
                if self.review["recipe"] and ok:
                    result = self._value(self.spec["recipe"])
                    require(type(result) is dict, "Expected a recipe object")
                    result.setdefault("label", self.spec.get("label", "Tool plan"))
                    resolved = _freeze(folder, self._reserve(result), binding)
                    json_new(folder / "recipe.json", resolved)
                    saved["$recipe"] = dict(
                        file="recipe.json", sha256=hashfile(folder / "recipe.json")
                    )
                self._verify_files()
                require(
                    bench.binding() == binding, "Model storage moved during the program"
                )
                receipt = dict(
                    type="workshop.program.v1",
                    inputs=binding,
                    review=self.review,
                    variables=self.params,
                    files=self._receipts,
                    models={k: digest(v) for k, (_, v) in self._external.items()},
                    linked_revisions=sorted(self._borrowed),
                    steps=stats,
                    saved=saved,
                    checks=checks,
                    checks_passed=ok,
                    environment=dict(
                        python=sys.version.split()[0], numpy=np.__version__
                    ),
                    note="A generated recipe requires separate storage and behavior checks.",
                )
                json_new(folder / "program.json", self.spec)
                json_new(folder / "receipt.json", receipt)
            finally:
                self._used = None
        result = dict(
            output=str(dest),
            binding=binding,
            steps=len(stats),
            saved=sorted(saved),
            checks=checks,
            checks_passed=ok,
            revision=None,
        )
        if stage and ok:
            path = dest / "recipe.json"
            prepared = load(path)
            require(
                hashfile(path) == saved["$recipe"]["sha256"] and prepared == resolved,
                "The generated recipe changed",
            )
            result["revision"] = bench.project.stage(
                prepared, source_dir=dest, parent=bench.revision, validate=validate
            )
        return result
