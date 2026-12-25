import importlib.util
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from eval_v23 import ROOT, SCALE, fixture, run
from mara import Backend, BrainScale, SocialCore, scale_brain
from mara.snapshot import encode, pack
from mara.tensor_backend import LIB, L, Raw, File

NATIVE = LIB.is_file()
BACKENDS = ("py", "cpp") if NATIVE else ("py",)
TORCH = all(importlib.util.find_spec(x) for x in ("torch", "safetensors"))


class TensorTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "веса.safetensors"

    def close(self, t, expected):
        self.assertEqual(t.size, len(expected))
        for a, b in zip(t.data, expected):
            self.assertAlmostEqual(a, b, delta=1e-5)

    def test_operations(self):
        for name in BACKENDS:
            b = Backend(name)
            x = b.tensor((3,), [1, -2, 3])
            y = b.tensor((3,), [3, 0, 2])
            a = b.tensor((2, 3), [1, 2, 3, 4, 5, 6])
            m = b.tensor((3, 2), [2, 1, 0, 2, 1, 3])
            if name == "cpp":
                self.assertEqual(x.raw.data % 64, 0)
            self.assertEqual(a.raw.stride[:2], [3, 1])
            self.close(b.dot(x, y), [9])
            self.close(b.matvec(a, x), [6, 12])
            self.close(b.matmul(a, m), [5, 14, 14, 32])
            self.close(b.add(x, y), [4, -2, 5])
            self.close(b.mul(x, y), [3, 0, 6])
            self.close(b.scale(x, 0.5), [0.5, -1, 1.5])
            self.close(b.clamp(x, -1, 1), [1, -1, 1])
            self.close(b.silu(x), [v / (1 + math.exp(-v)) for v in x.data])
            self.close(
                b.softmax(b.tensor((2, 2), [1001, 1000, -999, -999])),
                [math.e / (1 + math.e), 1 / (1 + math.e), 0.5, 0.5],
            )
            self.close(b.rmsnorm(x), [v / math.sqrt(14 / 3 + 1e-6) for v in x.data])
            self.assertEqual((b.argmin(x), b.argmax(x)), (1, 2))
            self.close(b.axpy(x, 0.5, y), [3.5, -1, 3.5])
            self.close(b.decay(y, 0.5), [1.75, -0.5, 1.75])
            for dtype in ("F32", "I32"):
                rows = b.tensor((2, 3), [1, 2, 3, 4, 5, 6], dtype)
                r = b.gather_row(rows, 1)
                self.close(r, [4, 5, 6])
                b.scatter_row(rows, 0, r)
                self.close(rows, [4, 5, 6] * 2)
                self.close(rows.grow(3), [4, 5, 6] * 2 + [0] * 3)
            self.assertEqual(b.dot(x, x).data[:], [14])
            with self.assertRaises(ValueError):
                b.matmul(a, a)
            with self.assertRaises(ValueError):
                b.gather_row(a, -1)
            with self.assertRaises(ValueError):
                b.tensor((2**62, 4))

    @unittest.skipUnless(NATIVE, "build libmara first")
    def test_direct_c_errors(self):
        b = Backend("cpp")
        a = b.tensor((2, 3))
        y = b.tensor((3,))
        lib = b.lib
        self.assertLess(lib.mara_matmul(a.raw, a.raw, a.raw), 0)
        self.assertLess(lib.mara_gather_row(a.raw, 2, y.raw), 0)
        self.assertLess(lib.mara_scatter_row(a.raw, -1, y.raw), 0)
        self.assertLess(lib.mara_tensor_create(Raw(), 1, 2, (L * 2)(2**62, 8)), 0)
        self.assertLess(lib.mara_tensor_create(Raw(), 1, 5, None), 0)
        self.path.write_bytes(b"broken")
        self.assertLess(lib.mara_safetensors_load(str(self.path).encode(), File()), 0)

    def test_wire_format(self):
        header = '{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"y":{"dtype":"I32","shape":[1,1],"data_offsets":[8,12]}}'.encode()
        header += b" " * (-len(header) % 8)
        expected = struct.pack("<Q", len(header)) + header + struct.pack("<ffi", 1.25, -2.5, -7)
        for name in BACKENDS:
            b = Backend(name)
            b.save(self.path, dict(x=b.tensor((2,), [1.25, -2.5]), y=b.tensor((1, 1), [-7], "I32")))
            self.assertEqual(self.path.read_bytes(), expected)
            for reader in BACKENDS:
                ts, meta = Backend(reader).load(self.path)
                self.assertEqual(meta, {})
                self.close(ts["x"], [1.25, -2.5])
                self.close(ts["y"], [-7])

    def test_unicode_scalar_and_zero_extent(self):
        for name in BACKENDS:
            b = Backend(name)
            b.save(self.path, {"🌱": b.tensor((1, 0, 3, 4)), "x": b.tensor((), [2])}, {"я": "тест"})
            for reader in BACKENDS:
                values, meta = Backend(reader).load(self.path)
                self.assertEqual(meta, {"я": "тест"})
                self.assertEqual(values["🌱"].size, 0)
                self.assertEqual(values["x"].data[:], [2])

    def test_bad_headers(self):
        valid = dict(dtype="F32", shape=[1], data_offsets=[0, 4])
        bad = [
            dict(valid, dtype="F64"),
            dict(valid, shape=[2**62]),
            dict(valid, shape=[-1]),
            dict(valid, shape=[1] * 5),
            dict(valid, data_offsets=[1, 5]),
            dict(valid, data_offsets=[0, 12]),
        ]
        headers = [json.dumps({"x": d}).encode() for d in bad] + [
            b'{"x":{},"x":{}}',
            b'{"__metadata__":{"a":2}}',
            b"{",
            b"{}",
            b'{"\xff":{}}',
            json.dumps({"x": valid, "y": valid}).encode(),
        ]
        for raw in [b"", b"\xff" * 8] + [struct.pack("<Q", len(h)) + h + b"1234" for h in headers]:
            self.path.write_bytes(raw)
            for name in BACKENDS:
                with self.assertRaises(ValueError):
                    Backend(name).load(self.path)

    def test_checkpoints(self):
        for version in range(11, 23):
            for name in BACKENDS:
                original = SocialCore.load(fixture(version), backend=name)
                original.save(self.path)
                for target in BACKENDS:
                    c = SocialCore.load(self.path, backend=target)
                    self.assertEqual(encode(pack(original)), encode(pack(c)), version)
                    out = self.path.with_suffix(".json")
                    c.save(out)
                    self.assertEqual(
                        encode(pack(original)), encode(pack(SocialCore.load(out, backend=target)))
                    )

    def test_growth_keeps_rows(self):
        for name in BACKENDS:
            core = SocialCore.load(fixture(22), backend=name)
            core.save(self.path)
            tensors, _ = core.backend.load(self.path)
            store = core.field._zones["active"].store
            old = {k: bytes(a) for k, a in store.arrays.items()}
            scale_brain(core, SCALE)
            for k, a in store.arrays.items():
                self.assertTrue(bytes(a).startswith(old[k]))
                self.assertFalse(any(bytes(a)[len(old[k]) :]))
            self.assertEqual(core.field.active_limit, 3276)
            core.save(self.path)
            new, _ = core.backend.load(self.path)
            for k, v in tensors.items():
                self.assertTrue(new[k].bytes().startswith(v.bytes()))
                self.assertFalse(any(new[k].bytes()[len(v.bytes()) :]))
            self.assertEqual(SocialCore.load(self.path).scale, SCALE)
            with self.assertRaises(ValueError):
                scale_brain(core, BrainScale())
            with self.assertRaises(ValueError):
                BrainScale(tactics_cap=63)

    def test_large_counter_and_no_stale_slot(self):
        for name in BACKENDS:
            c = SocialCore.load(fixture(22), backend=name)
            p = next(iter(c.field.active.values()))
            p.age = 2**45 + 12
            p.observations = 2**31 + 1
            c.save(self.path)
            new = SocialCore.load(self.path, backend=name)
            self.assertEqual(next(iter(new.field.active.values())), p)
            lex = new.lexicon
            lex.settle(("kept", "evicted", "last"), -0.125)
            entry = lex.entries["last"]
            del lex._entries["evicted"]
            lex.settle(("new",), 0.5)
            self.assertEqual(entry.expected_delta, -0.125)
            self.assertIs(lex.entries["last"], entry)

    def test_scaled_capacity_actually_used(self):
        c = SocialCore(scale=SCALE)
        for i in range(1200):
            c.lexicon.settle((f"word{i}",), 0.1)
            c.field._grow([(f"{i:032x}", "engage")], 0.4)
        self.assertEqual(len(c.lexicon), 1200)
        self.assertEqual(len(c.field.plastic), 1200)
        self.assertEqual(c.field.plastic_capacity, 4096)

    def test_corrupt_shape_tail_and_weights(self):
        c = SocialCore.load(fixture(22))
        for mode in ("tail", "shape", "nan"):
            c.save(self.path)
            ts, meta = c.backend.load(self.path)
            if mode == "tail":
                ts["lexicon.heat"].data[-1] = 1
            elif mode == "shape":
                ts["self_reg.obs"] = c.backend.tensor((1,))
            else:
                ts["plastic.weights"].data[0] = float("nan")
            c.backend.save(self.path, ts, meta)
            with self.assertRaises(ValueError):
                SocialCore.load(self.path)

    @unittest.skipUnless(NATIVE and TORCH, "optional CPU PyTorch + safetensors and built libmara")
    def test_torch_edit(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file

        c = SocialCore.load(fixture(22), backend="cpp")
        c.save(self.path)
        with safe_open(str(self.path), framework="pt") as f:
            meta = f.metadata()
        ts = load_file(str(self.path))
        self.assertEqual(ts["lexicon.obs"].dtype, torch.int32)
        self.assertEqual(ts["plastic.weights"].dtype, torch.float32)
        ts["plastic.weights"][0] = 0.25
        ts["broca.action_scores"][0, 0] = 0.125
        target = self.path.with_name("torch.safetensors")
        save_file(ts, str(target), metadata=meta)
        edited = SocialCore.load(target, backend="cpp")
        self.assertEqual(next(iter(edited.field.active.values())).weight, 0.25)
        self.assertEqual(
            next(iter(edited.broca_frames.entries.values())).action_scores["engage"], 0.125
        )
        save_file({"torch": torch.arange(6, dtype=torch.int32).reshape(2, 3)}, str(target))
        values, meta = c.backend.load(target)
        self.assertEqual(values["torch"].data[:], list(range(6)))

    @unittest.skipUnless(NATIVE, "build libmara first")
    def test_behavior(self):
        py = run("py")
        self.assertEqual(py, run("cpp"))
        self.assertEqual(len(py["rows"]), 20)
        self.assertEqual([v["action"] for v in py["profiles"].values()], ["engage", "silence"])
        self.assertEqual(py["paired"]["Угодник"]["brush_off"], 36)
        self.assertEqual(py["paired"]["Партнёр"]["engage"], 60)

    def test_cli(self):
        cli = [sys.executable, str(ROOT / "social_v10.py"), "--backend", "py"]
        subprocess.check_output(
            cli + ["--state", str(fixture(22)), "--export-tensors", str(self.path)]
        )
        out = self.path.with_suffix(".json")
        subprocess.check_output(
            cli
            + [
                "--import-tensors",
                str(self.path),
                "--state",
                str(out),
                "--scale",
                "plastic=4096,self_reg=256",
            ]
        )
        self.assertEqual(SocialCore.load(out).scale, BrainScale(4096, self_reg_cap=256))
