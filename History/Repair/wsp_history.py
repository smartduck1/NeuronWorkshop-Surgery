"""Append-only, content-addressed checkpoint history and per-case regression tracing."""

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
import zlib
from datetime import datetime, timezone
from pathlib import Path


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def publish(path, raw):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, s = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "nt":
            os.rename(s, path)
        else:
            os.link(s, path)
    finally:
        Path(s).unlink(missing_ok=True)


def write(path, obj):
    publish(path, canonical(obj))


def when():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def token(label):
    if not isinstance(label, str) or not re.fullmatch("[a-z0-9][a-z0-9_-]{0,71}", label):
        raise ValueError("Choose a lowercase ID with digits, underscores or hyphens")
    return label


def normalized(case, value):
    if not isinstance(value, str):
        raise ValueError("Answer must be a string")
    return (
        value
        if case.get("exact")
        else " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    )


def grade(case, answer):
    if not isinstance(answer, str):
        raise ValueError("Answer must be a string")
    if ("accept" in case) == ("number" in case):
        raise ValueError("Choose accept or number")
    if "number" in case:
        target = float(case["number"])
        tol = float(case.get("tolerance", 0))
        if not math.isfinite(target) or not 0 <= tol < math.inf:
            raise ValueError("Invalid numeric target")
        try:
            x = float(answer)
        except ValueError:
            return False
        return math.isfinite(x) and abs(x - target) <= tol
    aliases = case["accept"]
    if (
        not isinstance(aliases, list)
        or not aliases
        or not all(isinstance(v, str) and v.strip() for v in aliases)
    ):
        raise ValueError("Missing aliases")

    if case.get("metric") == "wer":
        return any(normalized(case, answer).split() == normalized(case, a).split() for a in aliases)
    return any(normalized(case, answer) == normalized(case, a) for a in aliases)


def spec_map(rows):
    out = {}
    for row in rows:
        if type(row.get("exact", False)) is not bool:
            raise ValueError("exact must be a boolean")
        for attr in ("group", "stimulus"):
            if attr in row and (not isinstance(row[attr], str) or not row[attr].strip()):
                raise ValueError("Missing " + attr)
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in out:
            raise ValueError("Duplicate or empty case ID")
        if row.get("metric", "accuracy") not in ("accuracy", "wer") or (
            row.get("metric") == "wer" and "accept" not in row
        ):
            raise ValueError("Unsupported metric or invalid word reference")
        grade(row, "")
        out[key] = row
    if not out:
        raise ValueError("Empty suite")
    return out


def error_cost(case, answer):
    if case.get("metric") == "wer":
        from rapidfuzz.distance.Levenshtein import distance

        # The speech decoder records normalized word sequences.
        tokens = normalized(case, answer).split()
        return min(distance(tokens, normalized(case, a).split()) for a in case["accept"])
    return int(not grade(case, answer))


def transitions(before, after, items):
    if before.keys() != after.keys() or after.keys() != items.keys():
        raise ValueError("Unpaired cases")
    groups = {
        k: []
        for k in ["fixed", "lost", "changed_correct", "changed_wrong", "same_correct", "same_wrong"]
    }
    for key, c in items.items():
        a = grade(c, before[key])
        b = grade(c, after[key])
        k = (
            ("fixed" if b else "lost")
            if a != b
            else ("same_" if before[key] == after[key] else "changed_")
            + ("correct" if a else "wrong")
        )
        groups[k].append(key)
    return groups


class History:
    def __init__(self, root):
        self.root = Path(root)

    def _name(self, kind, label):
        return self.root / kind / (token(label) + ".json")

    def _put(self, kind, label, record):
        raw = canonical(record)
        write(self._name(kind, label), dict(body=record, sha256=sha(raw)))

    def _read(self, kind, label):
        doc = json.loads(self._name(kind, label).read_bytes())
        if doc["sha256"] != sha(canonical(doc["body"])) or doc["body"]["label"] != label:
            raise ValueError("Damaged " + kind + "/" + label)
        return doc["body"]

    def names(self, kind="nodes"):
        return sorted(p.stem for p in (self.root / kind).glob("*.json"))

    def _file(self, h):
        if not re.fullmatch("[0-9a-f]{64}", h):
            raise ValueError("Invalid digest")
        return self.root / "objects" / (h + ".z")

    def put(self, raw):
        h = sha(raw)
        path = self._file(h)
        if not path.exists():
            try:
                publish(path, zlib.compress(raw, 5))
            except FileExistsError:
                pass
        if self.get(h) != raw:
            raise ValueError("Storage failure")
        return h

    def _single(self, h):
        z = zlib.decompressobj()
        raw = z.decompress(self._file(h).read_bytes())
        if not z.eof or z.unused_data or sha(raw) != h:
            raise ValueError("Damaged checkpoint object " + h)
        return raw

    def get(self, h):
        path = self._file(h)
        if path.exists():
            return self._single(h)
        recipe = json.loads(path.with_suffix(".parts.json").read_bytes())
        if recipe.get("version") != 1 or recipe["sha256"] != h or not recipe["parts"]:
            raise ValueError("Invalid tensor recipe")
        buf = bytearray()
        for key, size in recipe["parts"]:
            fragment = self._single(key)
            if len(fragment) != size:
                raise ValueError("Wrong fragment size")
            buf.extend(fragment)
        if len(buf) != recipe["size"] or sha(buf) != h:
            raise ValueError("Damaged tensor reconstruction")
        return bytes(buf)

    def save(self, label, raw, note, parents=(), params=None, suffix=".onnx", share=False):
        token(label)
        parents = tuple(parents)
        if len(set(parents)) != len(parents) or label in parents:
            raise ValueError("Multiple identical parents or self edge")
        if self._name("nodes", label).exists():
            raise FileExistsError(label)
        if not raw or not note.strip():
            raise ValueError("Missing bytes or change note")
        for p in parents:
            self.ancestors(p)
        links = {p: sha(canonical(self.node(p))) for p in parents}
        if share:
            from wsp_store import store_model

            weight_sha = store_model(self, raw)
        else:
            weight_sha = self.put(raw)
        record = dict(
            label=label,
            when=when(),
            note=note,
            params=params or {},
            parents=list(parents),
            links=links,
            suffix=suffix,
            bytes=len(raw),
            weight_sha=weight_sha,
        )
        self._put("nodes", label, record)
        return record

    def node(self, label):
        return self._read("nodes", label)

    def model(self, label):
        note = self.node(label)
        raw = self.get(note["weight_sha"])
        if len(raw) != note["bytes"]:
            raise ValueError("Model size mismatch")
        return raw

    def checkout(self, label, path):
        self.ancestors(label)
        raw = self.model(label)
        publish(path, raw)
        if sha(Path(path).read_bytes()) != sha(raw):
            raise ValueError("Restore failure")

    def ancestors(self, label):
        order = []
        done = set()
        stack = set()

        pending = [(label, None, False)]
        hashes = {}
        while pending:
            n, want, leaving = pending.pop()
            if leaving:
                order.append(n)
                done.add(n)
                stack.remove(n)
                continue
            if n in stack:
                raise ValueError("Cycle")
            if n not in hashes:
                node = self.node(n)
                hashes[n] = sha(canonical(node))
            if want is not None and want != hashes[n]:
                raise ValueError("Changed parent " + n)
            if n in done:
                continue
            stack.add(n)
            if set(node["parents"]) != set(node["links"]) or len(node["parents"]) != len(
                node["links"]
            ):
                raise ValueError("Bad lineage")
            pending.append((n, None, True))
            for parent in reversed(node["parents"]):
                link = node["links"][parent]
                if not isinstance(link, str) or not re.fullmatch("[a-f0-9]{64}", link):
                    raise ValueError("Invalid parent digest")
                pending.append((parent, link, False))
        return order

    def suite(self, label, rows, context=None):
        spec = spec_map(rows)
        self._put(
            "suites",
            label,
            dict(label=label, n=len(spec), context=context or {}, cases=self.put(canonical(spec))),
        )

    def cases(self, suite):
        meta = self._read("suites", suite)
        spec = json.loads(self.get(meta["cases"]))
        if spec_map(spec.values()) != spec or meta["n"] != len(spec):
            raise ValueError("Bad manifest")
        return spec

    def record(self, suite, node, answers):
        token(suite)
        token(node)
        self.ancestors(node)
        self.model(node)
        spec = self.cases(suite)
        if answers.keys() != spec.keys():
            raise ValueError("Missing or extra case IDs")
        tally = sum(grade(case, answers[k]) for k, case in spec.items())
        rec = dict(
            label=node,
            suite=suite,
            suite_hash=sha(canonical(self._read("suites", suite))),
            node_hash=sha(canonical(self.node(node))),
            answers=self.put(canonical(answers)),
            correct=tally,
            n=len(spec),
        )
        self._put("runs/" + suite, node, rec)
        return tally

    def answers(self, suite, node, deep=False):
        if deep:
            self.ancestors(node)
            self.model(node)
        kind = "runs/" + token(suite)
        r = self._read(kind, node)
        if (
            r["suite"] != suite
            or sha(canonical(self._read("suites", suite))) != r["suite_hash"]
            or sha(canonical(self.node(node))) != r["node_hash"]
        ):
            raise ValueError("Changed test or model binding")
        answers = json.loads(self.get(r["answers"]))
        spec = self.cases(suite)
        if (
            answers.keys() != spec.keys()
            or len(spec) != r["n"]
            or sum(grade(v, answers[k]) for k, v in spec.items()) != r["correct"]
        ):
            raise ValueError("Corrupt answer table")
        return answers

    def trace(self, suite, leaf, case_id):
        item = self.cases(suite)[case_id]
        path = self.ancestors(leaf)
        evidence = {}
        edges = []
        for label in path:
            node = self.node(label)
            if self._name("runs/" + token(suite), label).exists():
                value = self.answers(suite, label)[case_id]
                ok = grade(item, value)
            else:
                value = ok = None
            cost = error_cost(item, value) if value is not None else None
            evidence[label] = dict(
                answer=value, correct=ok, cost=cost, note=node["note"], hash=node["weight_sha"]
            )
            for parent in node["parents"]:
                before = evidence[parent]["correct"]
                action = (
                    "unknown"
                    if before is None or ok is None
                    else (
                        ("fixed" if ok else "lost")
                        if ok != before
                        else (
                            "unchanged"
                            if value == evidence[parent]["answer"]
                            else "equivalent"
                            if ok
                            else "changed_wrong"
                        )
                    )
                )
                previous = evidence[parent]["cost"]
                if (
                    item.get("metric") == "wer"
                    and previous is not None
                    and cost is not None
                    and previous != cost
                ):
                    action = "fixed" if cost < previous else "lost"
                edges.append(
                    dict(
                        parent=parent,
                        child=label,
                        event=action,
                        error_delta=cost - previous
                        if previous is not None and cost is not None
                        else None,
                    )
                )
        return dict(
            suite=suite,
            case=item,
            evidence=evidence,
            edges=edges,
            losses=[e for e in edges if e["event"] == "lost"],
            recoveries=[e for e in edges if e["event"] == "fixed"],
            incomplete=any(r["correct"] is None for r in evidence.values()),
        )

    def scan(self, suite, leaf):
        """Report every damaging and repairing edge. A merge can have different outcomes per parent."""
        spec = self.cases(suite)
        nodes = self.ancestors(leaf)
        missing = []
        costs = {}
        edges = []
        alarms = set()
        for child in nodes:
            if not self._name("runs/" + token(suite), child).exists():
                missing.append(child)
            else:
                test = self.answers(suite, child, True)
                costs[child] = {k: error_cost(c, test[k]) for k, c in spec.items()}
            for parent in self.node(child)["parents"]:
                row = dict(parent=parent, child=child)
                if child not in costs or parent not in costs:
                    edges.append(dict(**row, status="unknown"))
                    continue
                delta = {k: costs[child][k] - costs[parent][k] for k in spec}
                lost = [k for k, x in delta.items() if x > 0]
                fixed = [k for k, x in delta.items() if x < 0]
                alarms.update(lost)
                edges.append(
                    dict(
                        **row,
                        status="paired",
                        lost=lost,
                        fixed=fixed,
                        errors_saved=-sum(delta.values()),
                    )
                )
        return dict(suite=suite, leaf=leaf, edges=edges, missing=missing, ever_worse=sorted(alarms))

    def compare(self, suite, first, last):
        a, b, cases = (
            self.answers(suite, first, True),
            self.answers(suite, last, True),
            self.cases(suite),
        )
        out = transitions(a, b, cases)
        if any(c.get("metric") == "wer" for c in cases.values()):
            out["fewer_errors"] = [
                k for k, c in cases.items() if error_cost(c, b[k]) < error_cost(c, a[k])
            ]
            out["more_errors"] = [
                k for k, c in cases.items() if error_cost(c, b[k]) > error_cost(c, a[k])
            ]
        return out

    def doctor(self):
        names = self.names()
        if not names:
            raise ValueError("Empty history")
        for k in names:
            self.ancestors(k)
            self.model(k)
        for suite in self.names("suites"):
            self.cases(suite)
            for label in self.names("runs/" + suite):
                self.answers(suite, label, True)
        for sub in (self.root / "runs").glob("*"):
            if sub.name not in self.names("suites"):
                raise ValueError("Orphan run " + sub.name)
        return dict(nodes=len(names), suites=self.names("suites"), ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("vault", type=Path)
    sub = cli.add_subparsers(dest="op", required=True)
    for op, fields in {
        "save": "label file note",
        "restore": "label file",
        "trace": "suite label case",
        "diff": "suite first last",
        "scan": "suite label out",
        "check": "",
        "list": "",
        "suite": "suite file",
        "record": "suite label file",
    }.items():
        c = sub.add_parser(op)
        for name in fields.split():
            c.add_argument(name)
        if op == "save":
            c.add_argument("--parent", action="append", default=[])
            c.add_argument(
                "--share", action="store_true", help="Reuse identical ONNX parameter blocks"
            )
        if op == "diff":
            c.add_argument("--details", action="store_true")
    a = cli.parse_args()
    h = History(a.vault)
    if a.op == "save":
        f = Path(a.file)
        result = h.save(a.label, f.read_bytes(), a.note, a.parent, suffix=f.suffix, share=a.share)
    elif a.op == "restore":
        h.checkout(a.label, a.file)
        result = {"restored": a.file, "sha256": h.node(a.label)["weight_sha"]}
    elif a.op == "trace":
        result = h.trace(a.suite, a.label, a.case)
    elif a.op == "scan":
        report = h.scan(a.suite, a.label)
        write(Path(a.out), report)
        result = dict(
            edges=len(report["edges"]),
            ever_worse=len(report["ever_worse"]),
            missing=report["missing"],
            file=a.out,
        )
    elif a.op == "diff":
        result = h.compare(a.suite, a.first, a.last)
        if not a.details:
            result = {k: len(v) for k, v in result.items()}
    elif a.op == "list":
        result = [h.node(n) for n in h.names()]
    elif a.op == "check":
        result = h.doctor()
    elif a.op == "suite":
        h.suite(a.suite, json.loads(Path(a.file).read_text(encoding="utf-8-sig")))
        result = h._read("suites", a.suite)
    else:
        result = {
            "correct": h.record(
                a.suite, a.label, json.loads(Path(a.file).read_text(encoding="utf-8-sig"))
            )
        }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
