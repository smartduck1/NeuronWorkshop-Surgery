"""Wire-level packed weights. Generate records independently of the Workshop codec."""

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from workshop_core import Project
from workshop_core.adapters import stage_lora
from workshop_core.diagnostics import inspect_tensor
from workshop_core.formats import open_model
from workshop_core.history import undo, verify_bake
from workshop_core.path_sweep import screen


def save(path, items):
    header = {}
    body = bytearray()
    for name, (key, value) in items.items():
        start = len(body)
        body.extend(value.tobytes("C"))
        header[name] = dict(
            dtype=key, shape=list(value.shape), data_offsets=[start, len(body)]
        )
    data = json.dumps(header).encode("ascii")
    data += b" " * ((-len(data)) % 8)
    path.write_bytes(struct.pack("<Q", len(data)) + data + body)


def words(data, bits, *, awq=False):
    # One Python integer per logical row plus an independent AWQ write permutation.
    result = []
    for row in data:
        if awq:
            row = row.reshape(-1, 8)[:, [0, 2, 4, 6, 1, 3, 5, 7]].reshape(-1)
        span = sum(int(n) << (bits * i) for i, n in enumerate(row))
        result.append(span.to_bytes(len(row) * bits // 8, "little"))
    return np.frombuffer(b"".join(result), "<u4").reshape(len(data), -1)


def codes(word_matrix, bits, awq=False):
    result = []
    for row in word_matrix:
        n = int.from_bytes(row.tobytes(), "little")
        digits = [
            (n >> (i * bits)) & ((1 << bits) - 1) for i in range(len(row) * 32 // bits)
        ]
        if awq:
            shuffled = np.empty(len(digits), dtype=int)
            shuffled.reshape(-1, 8)[:, [0, 2, 4, 6, 1, 3, 5, 7]] = np.reshape(
                digits, (-1, 8)
            )
            digits = shuffled
        result.append(digits)
    return np.array(result, dtype=np.float32)


def model_dir(root, items, config):
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config), encoding="utf8")
    (root / "tokenizer.json").write_bytes(b"{}")
    files = {}
    for i in (0, 1):
        subset = dict(list(items.items())[i::2])
        filename = f"model-{i}.safetensors"
        if subset:
            save(root / filename, subset)
            for name in subset:
                files[name] = filename
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": files}), encoding="utf8"
    )


def gpt(method, bits=4, seed=2991):
    rng = np.random.default_rng(seed)
    awq = method == "awq"
    matrix = rng.integers(0, 1 << bits, size=(96, 64))
    numbers = rng.integers(0, 1 << bits, size=(3, 64))
    scales = (rng.integers(1, 9, size=(3, 64)) / 64).astype("<f2")
    ix = np.arange(96, dtype="<i4") // 32
    opts = dict(bits=bits, group_size=32, quant_method="awq" if awq else "gptq")
    if awq:
        opts.update(version="gemm", zero_point=True, backend="autoawq")
    else:
        opts.update(checkpoint_format=method, desc_act=True)
        rng.shuffle(ix)
    z = numbers + (method == "gptq")
    value = (matrix - z[ix]) * scales[ix]
    raw = words(matrix, 4, awq=True) if awq else words(matrix.T, bits).T
    items = {
        "gate.qweight": ("I32", raw),
        "gate.qzeros": ("I32", words(numbers, bits, awq=awq)),
        "gate.scales": ("F16", scales),
        "gate.bias": ("F32", rng.normal(size=64).astype("<f4")),
    }
    if not awq:
        items["gate.g_idx"] = ("I32", ix)
    return dict(quantization_config=opts), items, value, matrix, scales[ix]


def mlx(bits, seed=99911):
    rng = np.random.default_rng(seed)
    mat = rng.integers(0, 1 << bits, size=(21, 128))
    nonzero = rng.choice([-1, 1], size=(21, 4))
    a = (nonzero * rng.integers(1, 9, size=(21, 4)) / 16).astype("<f4")
    b = (rng.integers(-10, 10, size=(21, 4)) / 32).astype("<f4")
    values = mat * a.repeat(32, axis=1) + b.repeat(32, axis=1)
    items = {
        "lm.weight": ("U32", words(mat, bits)),
        "lm.scales": ("F32", a),
        "lm.biases": ("F32", b),
    }
    return (
        dict(quantization=dict(group_size=32, bits=bits)),
        items,
        values,
        mat,
        a.repeat(32, axis=1),
    )


def edit(key, index, value):
    return dict(
        edits=[dict(op="set", target=key, slice=list(index), value=value)],
        limits={"collateral": 0, "erased": 0},
    )


class Quantized(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def workflow(self, name, cfg, items, expected, key, i, j, change):
        d = self.root / name
        d.mkdir()
        model_dir(d / "host", items, cfg)
        p = Project(d / "host", d / "history")
        slot = p.model.slot(key)
        self.assertEqual(slot.shape, expected.shape)
        self.assertTrue(slot.layout()["frozen"])
        np.testing.assert_array_equal(p.read(key), expected)
        for m in slot.layout()["frozen"]:
            with self.assertRaises(ValueError):
                p.model.slot(m)
        reference = expected.copy()
        reference[i, j] = change

        def judge(view):
            a, b = view.rows(key, [0, i])
            np.testing.assert_array_equal(a, expected[[0, i]])
            np.testing.assert_array_equal(b, reference[[0, i]])
            inputs = np.ones((1, reference.shape[1]))
            np.testing.assert_allclose(
                view.response(key, inputs), inputs @ (reference - expected).T, atol=1e-7
            )
            return True

        # Force varied tile lengths. In particular, an entire packed GPTQ word
        # can encode many more rows than the nominal element budget.
        with patch("workshop_core.streaming.ELEMENTS", 398):
            rev = p.stage(edit(key, [i, j], float(change)), validate=judge)
            np.testing.assert_array_equal(p.read(key, rev), reference)
            info = inspect_tensor(p, key, rev, against="base")
            self.assertEqual(info["changed"], 1)
            self.assertEqual(info["peaks"][0]["index"], [i, j])
            self.assertEqual(p.compare("base", rev)["tensors"][0]["index"], [i, j])
            p.bake(rev, d / "bake", weights_only=True)
        verify_bake(d / "bake")
        reloaded = open_model(d / "bake/model")
        np.testing.assert_array_equal(reloaded.read(key), reference)
        for tag in items:
            if tag != key:
                self.assertEqual(reloaded.raw(tag), p.model.raw(tag))
        before = p.model.snapshot()
        self.assertTrue(undo(d / "bake", d / "history", d / "back")["exact_files"])
        self.assertEqual(open_model(d / "back/model").snapshot(), before)
        with self.assertRaisesRegex(ValueError, "model subfolder"):
            open_model(d / "back")
        with self.assertRaises(ValueError):
            p.stage(edit(key, [i, j], float(expected[i, j] + 1.0e-6)))
        self.assertEqual(len(p.ledger.list()), 1)
        return reloaded

    def test_gptq_v1_v2_and_awq_words(self):
        for method in ["gptq", "gptq_v2", "awq"]:
            for bits in [2, 3, 4, 8] if method != "awq" else [4]:
                with self.subTest(method=method, bits=bits):
                    cfg, items, old, grid, step = gpt(method, bits)
                    i, j = 93, 34
                    delta = 1 if grid[i, j] == 0 else -1
                    change = old[i, j] + delta * step[i, j]
                    model = self.workflow(
                        method + str(bits),
                        cfg,
                        items,
                        old,
                        "gate.qweight",
                        i,
                        j,
                        change,
                    )
                    row = np.frombuffer(model.raw("gate.qweight"), "<u4").reshape(
                        items["gate.qweight"][1].shape
                    )
                    obtained = (
                        codes(row, 4, True) if method == "awq" else codes(row.T, bits).T
                    )
                    grid[i, j] += delta
                    np.testing.assert_array_equal(obtained, grid)

    def test_mlx_affine_across_word_boundaries(self):
        for bits in (2, 3, 4, 5, 6, 8):
            with self.subTest(bits=bits):
                cfg, items, old, grid, step = mlx(bits)
                i, j = 20, 106
                delta = 1 if grid[i, j] == 0 else -1
                change = old[i, j] + delta * step[i, j]
                model = self.workflow(
                    "mlx" + str(bits), cfg, items, old, "lm.weight", i, j, change
                )
                raw = np.frombuffer(model.raw("lm.weight"), "<u4").reshape(
                    items["lm.weight"][1].shape
                )
                grid[i, j] += delta
                np.testing.assert_array_equal(codes(raw, bits), grid)

    def test_fp8_scalars_blocks_and_expert_banks(self):
        for index, (dtype, u8, dims, tensor) in enumerate(
            [
                ("F8_E4M3", False, (17, 19), False),
                ("F8_E4M3", True, (2, 13, 19), False),
                ("F8_E5M2", False, (13, 17), True),
            ]
        ):
            shape = (*dims[:-2], (dims[-2] + 3) // 4, (dims[-1] + 7) // 8)
            grid = np.zeros(dims, "u1")
            one = 0x38 if dtype == "F8_E4M3" else 0x3C
            grid[..., :4, :] = one | 0x80
            grid[..., -1, -1] = 0x80
            scale = (
                np.arange(np.prod(shape)).reshape(shape) % 6
                if not tensor
                else np.array(3)
            )
            fp = np.power(2.0, scale - 3).astype("<f4")
            expected = (
                fp
                if tensor
                else fp.repeat(4, axis=-2).repeat(8, axis=-1)[
                    ..., : dims[-2], : dims[-1]
                ]
            )
            cfg = dict(
                quantization_config=dict(
                    quant_method="fp8", weight_block_size=None if tensor else [4, 8]
                )
            )
            aux = ("F8_E8M0", (scale + 124).astype("u1")) if u8 else ("F32", fp)
            items = {"v.weight": (dtype, grid), "v.weight_scale_inv": aux}
            path = self.root / f"bank{index}"
            model_dir(path, items, cfg)
            p = Project(path, self.root / f"journal{index}")
            target = np.zeros(dims, "f")
            target[..., :4, :] = -1.0
            target = target * expected
            np.testing.assert_array_equal(p.read("v.weight"), target)
            point = tuple(i - 2 for i in dims)
            gain = 1.0 if tensor else expected[point]
            code = edit("v.weight", point, float(gain))
            with patch("workshop_core.streaming.ELEMENTS", 52):
                rev = p.stage(code)
                self.assertEqual(
                    p.compare("base", rev)["tensors"][0]["index"], list(point)
                )
                self.assertEqual(p.read("v.weight", rev)[point], gain)
                p.bake(rev, self.root / f"fp8{index}", weights_only=True)
            actual = open_model(self.root / f"fp8{index}/model").raw("v.weight")
            grid[point] = one
            self.assertEqual(actual, grid.tobytes())
            with self.assertRaises(ValueError):
                p.stage(edit("v.weight", point, 1.0e20))

    @unittest.skipUnless(
        importlib.util.find_spec("ml_dtypes"), "Optional independent ML dtypes"
    )
    def test_reference_every_finite_fp8_and_midpoint(self):
        import ml_dtypes
        from workshop_core.packed import _decode_float, _float_codes

        for name, dtype in [
            ("F8_E4M3", ml_dtypes.float8_e4m3fn),
            ("F8_E5M2", ml_dtypes.float8_e5m2),
        ]:
            raw = np.arange(256, dtype=np.uint8)
            ref = raw.view(dtype).astype(np.float32)
            ok = np.isfinite(ref)
            for value in raw[~ok]:
                with self.assertRaises(ValueError):
                    _decode_float(np.asarray([value]), name)
            values = ref[ok]
            self.assertEqual(_decode_float(raw[ok], name).tobytes(), values.tobytes())
            np.testing.assert_array_equal(_float_codes(values, name), raw[ok])
            values = np.unique(values)
            mids = 0.5 * (values[1:] + values[:-1])
            a = np.r_[mids, np.nextafter(mids, np.inf), np.nextafter(mids, -np.inf)]
            np.testing.assert_array_equal(
                _float_codes(a, name), a.astype(dtype).view("u1")
            )

    def test_lora_keeps_order_on_quantized_rows(self):
        cfg, items, old, grid, step = gpt("gptq_v2", 3)
        model_dir(self.root / "q", items, cfg)
        p = Project(self.root / "q", self.root / "history")
        # PEFT uses [output, rank] @ [rank, input]. Here the packed matrix uses [input, output].
        row, col = 73, 41
        b = np.zeros((64, 1), "<f4")
        a = np.zeros((1, 96), "<f4")
        a[0, row] = 1.0
        delta = step[row, col] * (1 if grid[row, col] == 0 else -1)
        b[col, 0] = delta
        adapter = self.root / "factors.safetensors"
        save(
            adapter,
            {"gate.lora_A.weight": ("F32", a), "gate.lora_B.weight": ("F32", b)},
        )
        with patch("workshop_core.streaming.ELEMENTS", 800):
            out = stage_lora(
                p, adapter, scale=1.0, limits={"collateral": 0, "erased": 0}
            )
        self.assertTrue(out["targets"][0]["transpose"])
        adapter.unlink()
        p.bake(out["revision"], self.root / "export", weights_only=True)
        old[row, col] += delta
        np.testing.assert_array_equal(
            open_model(self.root / "export/model").read("gate.qweight"), old
        )

    def test_grid_rounding_before_strength_selection(self):
        cfg, items, old, grid, step = gpt("awq")
        grid[:] = 1
        items["gate.qweight"] = ("I32", words(grid, 4, awq=True))
        items["gate.scales"] = ("F16", np.full((3, 64), 0.25, "<f2"))
        items["gate.qzeros"] = ("I32", np.zeros((3, 8), "<i4"))
        model_dir(self.root / "model", items, cfg)
        x = np.eye(96)
        p = Project(self.root / "model", self.root / "journal")
        spec = dict(
            layers=[dict(weight="gate.qweight", transpose=True)],
            direction=[dict(target="gate.qweight", index=[20, 12], delta=0.25)],
            scales=[0.05, 0.3, 0.7, 2],
        )
        validation = dict(
            split="validation",
            batches=[2, 1],
            cases=[
                dict(id="a", input=x[20].tolist(), accept=[12]),
                dict(id="b", input=x[82].tolist(), accept=[0]),
            ],
        )
        check = screen(p, spec, validation, stage=True)
        self.assertEqual(check["selected"], 2)
        self.assertEqual(check["rows"][0]["changed"], 0)
        self.assertEqual(p.read("gate.qweight", check["revision"])[20, 12], 0.5)

    def test_reject_other_layouts_and_malformed_controls(self):
        cfg, items, old, grid, step = gpt("gptq")
        changes = [
            (dict(bits=5), {}),
            (dict(checkpoint_format="marlin"), {}),
            (dict(group_size=2), {}),
            (dict(quant_method="awq", version="gemv"), {}),
            (dict(quant_method="unknown"), {}),
            ({}, {"gate.qzeros": ("I32", np.zeros((2, 4), "<i4"))}),
            ({}, {"gate.scales": ("F32", np.zeros((3, 64), "<f4"))}),
            ({}, {"gate.g_idx": ("I32", np.full(96, -1, "<i4"))}),
        ]
        for i, (bad, replacements) in enumerate(changes):
            path = self.root / f"bad{i}"
            model_dir(
                path,
                {**items, **replacements},
                dict(quantization_config={**cfg["quantization_config"], **bad}),
            )
            with self.assertRaises(ValueError):
                open_model(path).read("gate.qweight")
        loose = self.root / "unrelated.safetensors"
        save(loose, items)
        for name in ("gate.scales", "gate.qweight"):
            self.assertFalse(open_model(loose).slot(name, edit=False).editable)

    def test_fp4_double_quantized_grid_and_reject_bad_scale_metadata(self):
        from workshop_core.packed import Codebook

        # A hand-encoded bitsandbytes FP4 bank. Each byte holds two values with the earlier value high.
        positive = [0.0, 1 / 192, 2 / 3, 1.0, 1 / 3, 1 / 2, 1 / 6, 1 / 4]
        table = np.array(positive + [-v for v in positive], "<f4")
        shape = (22, 32)
        record = dict(
            quant_type="fp4",
            blocksize=64,
            dtype="float32",
            shape=shape,
            nested_offset=0.5,
            nested_blocksize=8,
            nested_dtype="float32",
        )
        data = np.arange(352, dtype="uint16").astype("u1").reshape(-1, 1)
        shifts = np.linspace(-1, 1, 256, dtype="<f4")
        levels = np.array([0.25, 0.0625], "<f4")
        index = np.arange(11, dtype="u1") * 21
        packed = {
            "unit.weight": ("U8", data),
            "unit.weight.quant_map": ("F32", table),
            "unit.weight.absmax": ("U8", index),
            "unit.weight.nested_absmax": ("F32", levels),
            "unit.weight.nested_quant_map": ("F32", shifts),
            "unit.weight.quant_state.bitsandbytes__fp4": (
                "U8",
                np.frombuffer(json.dumps(record).encode(), "u1"),
            ),
        }
        scale = np.array(
            [
                shifts[index[i // 64]] * levels[i // 512] + np.float32(0.5)
                for i in range(704)
            ],
            "<f4",
        )
        symbols = np.array(
            [v for byte in data.ravel().tolist() for v in divmod(byte, 16)]
        )
        wanted = (table[symbols] * scale).reshape(shape)
        cfg = dict(
            quantization_config=dict(
                quant_method="bitsandbytes", bnb_4bit_quant_type="fp4"
            )
        )
        i, j = 19, 9
        value = scale[i * shape[1] + j]
        new = self.workflow("bnb", cfg, packed, wanted, "unit.weight", i, j, value)
        self.assertIsInstance(new.slot("unit.weight"), Codebook)
        delta = new.raw("unit.weight")[i * 16 + j // 2] ^ int(data[i * 16 + j // 2, 0])
        self.assertLess(delta, 16)
        self.assertNotEqual(delta, 0)
        point = new.slot("unit.weight").round_point(
            [i, j], [-0.99 * value, 0.99 * value]
        )
        np.testing.assert_array_equal(point, [-value, value])
        cfg["quantization_config"]["bnb_4bit_use_double_quant"] = False
        model_dir(self.root / "bad", packed, cfg)
        with self.assertRaises(ValueError):
            open_model(self.root / "bad")

    def test_absent_metadata_map_in_mlx_safetensors(self):
        # Null is the representation some MLX writers use for the optional map.
        for i, (item, valid) in enumerate(
            [(None, True), ({}, True), ([], False), ({"x": 1}, False)]
        ):
            path = self.root / f"plain-{i}.safetensors"
            header = {
                "__metadata__": item,
                "m": dict(dtype="F32", shape=[1], data_offsets=[0, 4]),
            }
            text = json.dumps(header).encode()
            path.write_bytes(
                struct.pack("<Q", len(text)) + text + struct.pack("<f", 0.5)
            )
            if valid:
                self.assertEqual(open_model(path).read("m")[0], 0.5)
            else:
                with self.assertRaises(ValueError):
                    open_model(path)
