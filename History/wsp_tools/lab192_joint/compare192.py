"""Pair reference and second-listener transcripts. Normalize simple English integer spelling while preserving raw scores."""

from common192 import *
import re, collections

SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def normalize(s):
    tape = re.findall("[a-z0-9]+", s.lower().replace("'", "").replace("’", ""))
    tokens = []
    for x in tape:
        if re.fullmatch(r"[1-9][0-9]?|0", x):
            n = int(x)
            if n < 20:
                tokens.append(SMALL[n])
            else:
                tokens.append(TENS[n // 10])
                if n % 10:
                    tokens.append(SMALL[n % 10])
        else:
            tokens.append(x)
    return tokens


def score(x, y):
    a = list(range(len(y) + 1))
    for i, c in enumerate(x):
        b = [i + 1]
        for j, d in enumerate(y):
            b.append(min(a[j + 1] + 1, b[-1] + 1, a[j] + (c != d)))
        a = b
    return a[-1]


def compare(root, out):
    data = []
    counts = {}
    whisper = read(root / "whisper.json")
    for name in ["panel", "answers", "reference"]:
        folder = "reference" if name == "reference" else "heldout"
        for item in read(root / ("heard-" + name + ".json"))["items"]:
            ref = normalize(item["text"])
            need(ref and item.get("file"), "missing render")
            a = normalize(item["heard"])
            b = normalize(whisper[folder + "/" + item["file"]])
            errors = [score(ref, v) for v in [a, b]]
            verdict = (
                "both exact"
                if max(errors) == 0
                else "same discrepancy"
                if a == b
                else "needs review"
            )
            data.append(
                dict(
                    item,
                    second=whisper[folder + "/" + item["file"]],
                    first_errors=errors[0],
                    second_errors=errors[1],
                    verdict=verdict,
                )
            )
            tally = counts.setdefault(
                item["mode"],
                dict(
                    first=0,
                    second=0,
                    raw_first=0,
                    words=0,
                    n=0,
                    both_exact=0,
                    common_miss=0,
                    unresolved=0,
                ),
            )
            for k, v in [
                ("first", errors[0]),
                ("second", errors[1]),
                ("words", len(ref)),
                ("raw_first", item["errors"]),
                ("n", 1),
                ("both_exact", int(max(errors) == 0)),
                ("common_miss", int(verdict == "same discrepancy")),
                ("unresolved", int(verdict == "needs review")),
            ]:
                tally[k] += v
    print(json.dumps(counts))
    write(out, dict(counts=counts, rows=data))


def cross_scores(source, out):
    report = read(source)
    tally = {}
    for row in report["items"]:
        count = tally.setdefault(
            row["mode"], dict(n=0, exact=0, agreement=0, generated=0, first_correct=0)
        )
        count["n"] += 1
        count["exact"] += int(normalize(row["text"]) == normalize(row["heard"]))
        goal = row["text"].split()[-1]
        need(
            goal.isdigit() and len(goal) == 1, "reference must end with a single digit"
        )
        expected = re.sub(r"\d$", str(row["top"]), row["text"])
        count["agreement"] += int(normalize(expected) == normalize(row["heard"]))
        count["first_correct"] += int(int(goal) == row["top"])
        count["generated"] += int(bool(row.get("file")))
    write(out, tally)
    print(tally)


if __name__ == "__main__":
    if sys.argv[1] == "--digits":
        cross_scores(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        compare(*(Path(x) for x in sys.argv[1:]))
