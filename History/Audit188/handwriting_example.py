"""Reproduce a direct model edit with scikit-learn's bundled handwritten digits.

No downloads. Hold back the end of the original sample order. The packaged
dataset does not identify writers. Claims about new writers are out of scope.
"""

import argparse
from pathlib import Path

import numpy as np
from onnx import helper as oh, numpy_helper as nh, TensorProto as T
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

import wsp_guardedit as editor
from vision_inputs import check, sha, digest


def classifier(w, b):
    """Export an ordinary ten-way linear classifier, with no edit-specific nodes."""
    node = oh.make_node("Gemm", ["ink", "readout", "offset"], ["logits"], transB=1)
    graph = oh.make_graph(
        [node],
        "handwritten digits",
        [oh.make_tensor_value_info("ink", T.FLOAT, [None, w.shape[1]])],
        [oh.make_tensor_value_info("logits", T.FLOAT, [None, len(w)])],
        initializer=[nh.from_array(w, "readout"), nh.from_array(b, "offset")],
    )
    return oh.make_model(
        graph, opset_imports=[oh.make_opsetid("", 17)], ir_version=9
    ).SerializeToString()


def banks(out):
    out.mkdir(parents=True, exist_ok=False)
    x, y = load_digits(return_X_y=True)
    x = x.astype("f") / 16
    seen = set()
    keep = []
    for j, row in enumerate(x):
        key = sha(row.tobytes())
        if key in seen:
            continue
        keep.append(j)
        seen.add(key)
    x, y = x[keep], y[keep]
    parent = LogisticRegression(C=1.0, max_iter=800, solver="lbfgs", tol=1e-7)
    parent.fit(x[:510], y[:510])
    check(np.array_equal(parent.classes_, np.arange(10)), "unexpected classes")
    raw = classifier(parent.coef_.astype("f"), parent.intercept_.astype("f"))
    check(
        np.array_equal(editor.infer(raw, x[:510]).argmax(1), parent.predict(x[:510])),
        "export changed fitted predictions",
    )
    with (out / "digits.onnx").open("xb") as f:
        f.write(raw)
    for name, left, right in (
        ("train", 510, 920),
        ("guard", 920, 1230),
        ("test", 1230, len(y)),
    ):
        # Do not imply writer IDs. Group adjacent runs of ten to avoid
        # treating every neighboring test change as independent evidence.
        keys = np.asarray([f"digit-{i:04d}" for i in keep[left:right]])
        groups = np.asarray(
            [f"{name}-block-{(i - left) // 10}" for i in range(left, right)]
        )
        with (out / (name + ".npz")).open("xb") as f:
            np.savez_compressed(
                f, x=x[left:right], y=y[left:right], id=keys, group=groups
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="new directory")
    args = p.parse_args()
    d = args.out
    banks(d)
    model = d / "digits.onnx"
    before = digest(model)
    run = d / "trial"
    result = editor.fit(
        model, d / "train.npz", d / "guard.npz", [d / "test.npz"], run, budget=0.16
    )
    print(result)
    if result["status"] == "frozen":
        print(
            editor.audit(
                run, model, [d / "test.npz"], d / "audit", expected=result["lock"]
            )
        )
    check(digest(model) == before, "parent changed")


if __name__ == "__main__":
    main()
