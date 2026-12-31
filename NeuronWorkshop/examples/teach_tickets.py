"""Use the existing Workshop teacher on a real untied text head.

The panel is a hand-written synthetic exercise. It is not evidence of a
production routing system. Run from the 208 NeuronWorkshop directory.
No hosted runtime, tokenizer modification, output mask or answer lookup.
The model input is only the ticket and the same task definitions for
every class. Keep generated projects and model copies private.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import gc
import hashlib
import json
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if (Path.cwd() / "workshop_core/history.py").is_file():
    sys.path.insert(0, str(Path.cwd()))

import numpy as np
from workshop_core import Project, evaluate
from workshop_core.rubric import audit_grades
from workshop_core.runners import Transformer
from workshop_core.teacher import stage_readout
from workshop_core.text_model import checkpoint, read_head

TRAIN = {
    "A": [
        "My subscription renewed at the wrong price.",
        "Where do I get a receipt for last month?",
        "I see two charges for a single order.",
        "We have been waiting for a refund.",
        "How do I remove sales tax from my bill?",
        "The credit card on file has expired.",
        "The annual fee seems much too high.",
        "Can your team send our invoice to accounting?",
        "My payment was declined.",
        "I want to change the billing address.",
        "Our trial ended and you debited my bank account.",
        "I was charged after I cancelled my plan.",
    ],
    "B": [
        "I forgot my password.",
        "The sign-in link no longer works.",
        "My authenticator was on a phone I no longer have.",
        "I got locked out after too many attempts.",
        "Please grant our new hire permission to see the reports.",
        "The page says I need administrator rights.",
        "I cannot access my profile.",
        "No one in the company can log in.",
        "How can I reset the security code?",
        "Can you remove a former colleague from our account?",
        "Our single sign-on sends us back to the login page.",
        "This username is not recognized.",
    ],
    "C": [
        "The laptop screen is cracked.",
        "Our printer is jammed.",
        "The power button is stuck.",
        "My keyboard is missing three keys.",
        "The device gets hot after a few minutes.",
        "The computer fan makes a rattling sound.",
        "One wheel fell off the mouse.",
        "The charger cable is frayed.",
        "My tablet battery will not hold a charge.",
        "After a fall, the camera lens broke.",
        "There is a loose connector in our card reader.",
        "My monitor flickers even when I switch cables.",
    ],
}
HOLD = {
    "A": [
        "The discount on my coupon never came off the total.",
        "A partial credit is missing from this quarter's statement.",
        "How much will you collect for six extra seats?",
        "Can I settle the balance by wire transfer?",
        "We paid in euros but the transaction is listed in dollars.",
        "My bank needs proof of purchase for reimbursement.",
        "Why did the amount due double in May?",
        "The emailed quote lists the wrong VAT number.",
    ],
    "B": [
        "The invitation for my workspace has already expired.",
        "I can view this folder but I need to be allowed to edit it.",
        "The verification text never arrives.",
        "Our intern should no longer be able to open the dashboard.",
        "My recovery email points to an old address.",
        "How do I enroll a second security key?",
        "Please unblock my user ID after the security review.",
        "I get a forbidden error as soon as I enter the team portal.",
    ],
    "C": [
        "I spilled coffee inside the workstation and it went dark.",
        "Both hinges have snapped off the lid.",
        "The scanner's glass has a long fracture.",
        "The headset plays sound in the left ear only.",
        "A screw is missing from the housing.",
        "The external drive clicks and no longer spins up.",
        "The rack unit smells of burnt plastic.",
        "My dock has a bent pin in the socket.",
    ],
}
ANCHORS = [
    "Which is larger, the sun or the moon?",
    "Translate English to French: The road is long.",
    "What is the opposite of high?",
    "What number comes just after 20?",
    "A puppy is a baby what?",
    "What color are ripe bananas?",
    "Read this: Hugo is a baker. What is Hugo's job?",
    "Is a table a type of tree?",
    "Classify the sentiment: I really dislike this service.",
    "Answer with one word. Which way is the opposite of west?",
    "Which comes first in the alphabet, R or X?",
    "Convert 12 hours to minutes.",
    "Which continent is Italy in?",
    "Select one. A: first, B: second, C: third. What is the middle choice?",
    "Write a name that starts with A.",
    "What is 10 divided by 2?",
    "Is water normally liquid or solid in a warm room?",
    "Which number is smaller, 5 or 6?",
    "Finish the phrase: once upon a",
    "How many sides does a pentagon have?",
]
GUARDS = [
    ("opposite", "Name the opposite of left.", ["right"]),
    ("math", "What is 5 plus 2?", ["7", "seven"]),
    ("spatial", "Blue is behind green. Which color is in front?", ["green"]),
    (
        "choice",
        "Answer with a letter. A = dog, B = tree, C = car. Which one barks?",
        ["A", "dog"],
    ),
    (
        "translation",
        "Translate English to French: Thank you.",
        ["merci", "merci beaucoup"],
    ),
    ("day", "Which day comes before Sunday?", ["Saturday"]),
    ("color", "What color is a typical ripe strawberry?", ["red"]),
    ("reading", "Eva plays the guitar. Sam plays drums. Who plays guitar?", ["Eva"]),
    ("animal", "Which animal makes honey?", ["bee", "bees", "a bee", "honeybees"]),
    (
        "science",
        "Water boils at what temperature in Celsius at sea level?",
        ["100", "100 degrees", "100 degrees Celsius", "100°C"],
    ),
    (
        "sentiment",
        "Positive or negative: This was the worst lunch of my life.",
        ["negative"],
    ),
    ("count", "How many months are in a year?", ["12", "twelve"]),
    ("sort", "Which is earlier in the alphabet, V or H?", ["H"]),
    ("shape", "What shape has three sides?", ["triangle", "a triangle"]),
    ("capital", "What is the capital of Japan?", ["Tokyo"]),
    ("verb", "Give the past tense of eat.", ["ate"]),
]
LABELS = {"A": "billing", "B": "account access", "C": "hardware"}
PATTERNS = [
    "Assign the support ticket to a team. A = billing, B = account access, C = hardware. Answer with one letter. Ticket: {}",
    "Choose the correct team for this request: {}\nA) billing\nB) account access\nC) hardware\nReturn the letter.",
    "Support message: {}\nWho should handle it? Reply A for billing, B for account access, or C for hardware.",
]
SETTINGS = dict(margin=2.0, passes=12, seed=773, max_drift=1.0e-4)
WEIGHT_SHA = "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8"


def blind_id(text):
    # No class or correct letter in the identifier or the ordering.
    return "case-" + hashlib.sha256(text.encode("utf8")).hexdigest()[:10]


def ticket_case(letter, j, value):
    # Only the wording of the task changes. Every label remains in every prompt.
    index = j % 2 if j < 4 else 2
    concepts = [
        letter,
        LABELS[letter],
        letter + ") " + LABELS[letter],
        letter + ": " + LABELS[letter],
    ]
    return dict(
        id=blind_id(PATTERNS[index].format(value)),
        input=PATTERNS[index].format(value),
        accept=[word + end for word in concepts for end in ("", ".")],
        grade="fold",
        group="unseen format" if index == 2 else "familiar format",
    )


def plan():
    cases = [
        ticket_case(k, j, t) for k, items in HOLD.items() for j, t in enumerate(items)
    ]
    cases.extend(
        dict(
            id=blind_id(q),
            input=q,
            accept=[v + z for v in a for z in ("", ".", "!")],
            grade="fold",
            group="unrelated",
        )
        for _, q, a in GUARDS
    )
    panel = dict(
        split="test",
        name="Held tickets and unrelated prompts",
        min_gains=1,
        repeats=2,
        batches=[1, 8],
        context="fresh",
        cases=sorted(cases, key=lambda case: case["id"]),
    )
    examples = [
        (PATTERNS[j % 2].format(t), k)
        for k, items in TRAIN.items()
        for j, t in enumerate(items)
    ]
    return dict(
        examples=examples,
        anchors=ANCHORS,
        settings=SETTINGS,
        panel=panel,
        target="lm_head.weight",
        generation_budget=8,
        source_sha256=WEIGHT_SHA,
    )


def save(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fit(src, folder, study):
    model, tok = checkpoint(src, "cpu")
    weight = model.get_output_embeddings().weight
    if weight.data_ptr() == model.get_input_embeddings().weight.data_ptr():
        raise ValueError("This trial requires an untied output head")
    project = Project(src, folder / "history")
    if not np.array_equal(
        weight.detach().cpu().float().numpy(), project.read(study["target"])
    ):
        raise ValueError("Framework and stored output weights disagree")
    text = [p for p, _ in study["examples"]]
    codes = [tok.encode(y, add_special_tokens=False) for _, y in study["examples"]]
    if not all(len(c) == 1 for c in codes):
        raise ValueError("This training example uses one token per label")
    labels = [c[0] for c in codes]
    vectors, _ = read_head(model, tok, text + study["anchors"], batch_size=8)
    values = vectors.numpy().copy()
    del weight, model, tok, vectors
    gc.collect()
    result = stage_readout(
        project,
        study["target"],
        values[: len(text)],
        labels,
        anchors=values[len(text) :],
        source_inputs=text + study["anchors"],
        label="Route support tickets with anchors",
        limits={"erased": 0, "collateral": 0},
        **study["settings"],
    )
    rev = result["revision"]
    base = project.read(study["target"])
    final = project.read(study["target"], rev)
    result["edited_rows"] = np.flatnonzero((base != final).any(axis=1)).tolist()
    result["changed_weights"] = int(np.count_nonzero(base != final))
    result["relative_norm"] = float(np.linalg.norm(final - base) / np.linalg.norm(base))
    return result


def analyze(report, study):
    stats = report["summary"]
    runs = report["payload"]["runs"]
    trial = report["payload"]["revision"]

    def observations(rev):
        table = {}
        for run in runs[rev]:
            for r in run["rows"]:
                table.setdefault(r["id"], []).append(r["answer"])
        return {k: sorted(set(v)) for k, v in table.items()}

    before, after = observations("base"), observations(trial)
    by_id = {row["id"]: row for row in stats["cases"]}
    groups = {}
    changed = []
    for row in study["panel"]["cases"]:
        k = row["id"]
        info = by_id[k]
        group = groups.setdefault(
            row["group"],
            dict(n=0, baseline=0, candidate=0, gains=0, losses=0, changed=0),
        )
        group["n"] += 1
        for dst, key in [
            ("baseline", "before"),
            ("candidate", "after"),
            ("gains", "gain"),
            ("losses", "loss"),
        ]:
            group[dst] += int(info[key])
        if before[k] != after[k]:
            group["changed"] += 1
            changed.append(dict(case=k, baseline=before[k], candidate=after[k]))
    return dict(
        groups=groups,
        changes=changed,
        review=stats["review"],
        losses=stats["losses"],
        gains=stats["gains"],
        eligible=stats["eligible"],
        report=report["id"],
    )


def trial(src, folder):
    if (
        not src.is_dir()
        or folder.is_relative_to(src)
        or sha(src / "model.safetensors") != WEIGHT_SHA
    ):
        raise ValueError(
            "Use the pinned FLAN-T5 directory and a separate empty destination"
        )
    folder.mkdir(parents=True)
    study = plan()
    save(folder / "plan.json", study)
    pin = sha(folder / "plan.json")
    print("Registered", pin, flush=True)
    result = fit(src, folder, study)
    save(folder / "fit.json", result)
    print(
        "Fit",
        result["revision"],
        result["training"]["before"],
        result["training"]["best"],
        "rows",
        len(result["edited_rows"]),
        "weights",
        result["changed_weights"],
        flush=True,
    )
    if pin != sha(folder / "plan.json"):
        raise ValueError("Study plan changed")
    project = Project(src, folder / "history", create=False)
    revision = result["revision"]
    runner = Transformer(max_tokens=study["generation_budget"], device="cpu")
    report = evaluate(project, revision, study["panel"], runner, temp_dir=folder)
    save(folder / "observations.json", report)
    stats = analyze(report, study)
    print(
        "Outcomes",
        stats["groups"],
        "review",
        stats["review"],
        "eligible",
        stats["eligible"],
        flush=True,
    )
    # Run the alternative review even when a stricter key appears to pass.
    # The follow-up panel in counterbalance() is a separate experiment.
    # Neither operation authorizes a production export.
    review = audit_grades(report)
    save(folder / "wording-review.json", review)
    print("Additional losses under alternate wording", review["new_losses"], flush=True)
    stats["baked"] = "withheld"
    stats.update(
        plan_sha256=pin,
        revision=revision,
        training=result["training"],
        edited_rows=result["edited_rows"],
        changed_weights=result["changed_weights"],
        relative_norm=result["relative_norm"],
        protected_score_drift=result["protected_max_abs"],
    )
    save(folder / "summary.json", stats)
    print("Trial complete", stats["baked"], flush=True)


def counterbalance(src, folder):
    """Test every code assignment on entirely new tickets without refitting."""
    from itertools import permutations

    extra = [
        ("A", "Could you split this renewal across two payment methods?"),
        ("A", "My statement still includes the cancelled add-on."),
        ("A", "Can the finance department issue a credit note for the short delivery?"),
        ("A", "The promised loyalty discount is missing from our renewal quote."),
        ("B", "I am stuck at the identity check after switching phones."),
        ("B", "My teammate sees the shared dashboard but my own user cannot open it."),
        ("B", "The credentials I was sent yesterday are already invalid."),
        ("B", "How do I revoke the old security token?"),
        ("C", "There are horizontal bands of dead pixels across the display."),
        ("C", "A piece of the USB plug broke off inside our workstation."),
        ("C", "The computer keeps turning off when the power cord moves."),
        ("C", "The copier feeds several sheets at once, even with new paper."),
    ]
    folder = folder.resolve()
    loc = folder / "counterbalance"
    loc.mkdir()
    cases = []
    for k, t in extra:
        for mapping in permutations("ABC"):
            tags = {letter: LABELS[key] for letter, key in zip("ABC", mapping)}
            answer = "ABC"[mapping.index(k)]
            text = f"Choose the correct team for this request: {t}\nA) {tags['A']}\nB) {tags['B']}\nC) {tags['C']}\nReturn the letter."
            valid = [
                answer,
                LABELS[k],
                answer + ") " + LABELS[k],
                answer + ": " + LABELS[k],
            ]
            order = "".join(mapping)
            change = (
                "original"
                if order == "ABC"
                else "moved"
                if k != answer
                else "other options moved"
            )
            cases.append(
                dict(
                    id=blind_id(text),
                    input=text,
                    grade="fold",
                    group=change,
                    families=[blind_id(t)],
                    accept=[v + z for v in valid for z in ("", ".")],
                )
            )
    panel = dict(
        name="Move the category labels",
        split="test",
        min_gains=1,
        context="fresh",
        cases=sorted(cases, key=lambda case: case["id"]),
        batches=[4, 12],
        repeats=2,
    )
    save(loc / "panel.json", panel)
    pin = sha(loc / "panel.json")
    print("Counterbalance", pin, flush=True)
    recorded = json.loads((folder / "fit.json").read_bytes())
    project = Project(src, folder / "history", create=False)
    runner = Transformer(max_tokens=8, device="cpu")
    report = evaluate(project, recorded["revision"], panel, runner, temp_dir=loc)
    save(loc / "observations.json", report)
    stats = analyze(report, dict(panel=panel))
    state = report["summary"]
    stats["whole_family"] = {}
    sources = {case["id"]: case["families"][0] for case in cases}
    for key in ("before", "after"):
        good = set(sources.values())
        for row in state["cases"]:
            if not row[key]:
                good.discard(sources[row["id"]])
        stats["whole_family"][key] = len(good)
    stats["sources"] = state["sources"]
    stats["revision"] = recorded["revision"]
    stats["panel_sha256"] = pin
    stats["distinct_tickets"] = len(extra)
    save(loc / "summary.json", stats)
    print(
        "Counterbalance",
        stats["groups"],
        stats["whole_family"],
        "eligible",
        stats["eligible"],
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--counterbalance",
        action="store_true",
        help="Use an existing trial to test label permutations on new tickets",
    )
    args = ap.parse_args()
    action = counterbalance if args.counterbalance else trial
    action(args.model.resolve(), args.output.resolve())
