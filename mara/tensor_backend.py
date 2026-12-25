"""Contiguous CPU tensors. No compiler or third-party import at runtime."""

import ctypes as C
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import weakref

I, F, L, S = C.c_int32, C.c_float, C.c_int64, C.c_char_p
DTYPES = {"F32": F, "I32": I}
MAX_BYTES = 1 << 30
LIB = Path(__file__).with_name(
    "libmara" + {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
)


class Raw(C.Structure):
    _fields_ = [
        ("data", C.c_void_p),
        ("ndim", I),
        ("dtype", I),
        ("shape", L * 4),
        ("stride", L * 4),
        ("owns_data", I),
    ]


class SynapticRaw(C.Structure):
    _fields_ = [(key, Raw) for key in ("core","plastic","gain","heat","obs")] + [("max_norm", F)]


class Entry(C.Structure):
    _fields_ = [("name", S), ("tensor", Raw)]


class Meta(C.Structure):
    _fields_ = [("key", S), ("value", S)]


class File(C.Structure):
    _fields_ = [
        ("count", L),
        ("metadata_count", L),
        ("entries", C.POINTER(Entry)),
        ("metadata", C.POINTER(Meta)),
    ]


def check(code):
    if code == -2:
        raise MemoryError("libmara allocation failed")
    if code == -3:
        raise OSError("libmara file error")
    if code:
        raise ValueError(f"libmara error {code}")


@lru_cache
def library():
    lib = C.CDLL(str(LIB))
    t, p, file = C.POINTER(Raw), C.POINTER(L), C.POINTER(File)
    layer, ids = C.POINTER(SynapticRaw), C.POINTER(I)
    signatures = dict(
        l2_norm=[t,t],
        synaptic_alloc=[layer,t,F,ids],
        synaptic_forward=[layer,ids,L,t],
        synaptic_update=[layer,ids,L,t,F,F,F],
        synaptic_decay=[layer,F,F],
        tensor_create=[t, I, I, p],
        tensor_free=[t],
        clamp=[t, F, F, t],
        decay=[t, F],
        argmin=[t, p],
        argmax=[t, p],
        softmax=[t, t],
        silu=[t, t],
        scatter_row=[t, L, t],
        gather_row=[t, L, t],
        safetensors_save=[S, file],
        safetensors_load=[S, file],
        file_free=[file],
        update64=[
            C.POINTER(C.c_double),
            C.POINTER(C.c_double),
            p,
            L,
            L,
            C.c_double,
            C.c_double,
            C.c_double,
            C.c_double,
        ],
        tick64=[C.POINTER(C.c_double), p, L, C.c_double],
        extreme64=[C.POINTER(C.c_double), L, I, p],
    )
    for op in ("add", "mul", "matmul", "matvec", "dot"):
        signatures[op] = [t, t, t]
    for op in ("scale", "axpy", "rmsnorm"):
        signatures[op] = [t, F, t]
    for op, args in signatures.items():
        getattr(lib, "mara_" + op).argtypes = args
    return lib


def layout(shape):
    if len(shape) > 4:
        raise ValueError("rank exceeds four")
    n, strides = 1, []
    for d in reversed(shape):
        if type(d) is not int or not 0 <= d <= MAX_BYTES // 4 or n * d > MAX_BYTES // 4:
            raise ValueError("invalid shape")
        strides.append(n)
        n *= d
    return n, tuple(reversed(strides))


class Tensor:
    def __init__(self, backend, shape, dtype, values=None, *, local=False):
        self.backend, self.shape, self.dtype = backend, tuple(shape), dtype
        self.size, stride = layout(self.shape)
        if dtype not in DTYPES:
            raise ValueError("invalid dtype")
        typ = DTYPES[dtype]
        code = 1 if dtype == "F32" else 2
        self.raw = Raw()
        if backend.lib and not local:
            check(
                backend.lib.mara_tensor_create(self.raw, code, len(shape), (L * len(shape))(*shape))
            )
            self.data = (typ * self.size).from_address(self.raw.data)
            weakref.finalize(self.data, backend.lib.mara_tensor_free, self.raw)
        else:
            storage = C.create_string_buffer(4*self.size+63)
            self.data = (typ * self.size).from_buffer(storage, -C.addressof(storage)%64)
            self.raw = Raw(
                C.addressof(self.data), len(shape), code, (L * 4)(*shape), (L * 4)(*stride), 0
            )
        if values is not None:
            values = list(values)
            if dtype == "I32" and any(
                type(v) is not int or not -(2**31) <= v < 2**31 for v in values
            ):
                raise ValueError("int32 overflow")
            self.data[:] = values

    def bytes(self):
        return endian(bytes(self.data))

    def grow(self, n):
        if not self.shape or n < self.shape[0]:
            raise ValueError("cannot shrink")
        out = self.backend.tensor((n, *self.shape[1:]), dtype=self.dtype)
        C.memmove(out.raw.data, self.raw.data, self.size * 4)
        return out


def endian(data):
    if sys.byteorder == "little":
        return data
    return b"".join(data[i : i + 4][::-1] for i in range(0, len(data), 4))


class Backend:
    def __init__(self, name="auto"):
        if name not in ("auto", "py", "cpp"):
            raise ValueError("unknown backend")
        self.lib = None
        if name != "py":
            try:
                self.lib = library()
            except (OSError, AttributeError) as exc:
                if name == "cpp":
                    raise ValueError("libmara unavailable, run python build_libmara.py") from exc
        self.name = "cpp" if self.lib else "py"

    def __deepcopy__(self, memo):
        return self

    def tensor(self, shape, values=None, dtype="F32"):
        return Tensor(self, shape, dtype, values)

    def update64(self, row, net, rate, bonus, cooling):
        if self.lib:
            store, index = row._binding
            a = store.arrays
            check(
                self.lib.mara_update64(
                    a["weight"],
                    a["heat"],
                    a["age"],
                    len(store.rows),
                    index,
                    net,
                    rate,
                    bonus,
                    cooling,
                )
            )
        else:
            row.age = 0
            row.weight += rate * (net - row.weight)
            row.heat = (
                min(12.0, row.heat + min(1.0, bonus + net)) if net > 0 else row.heat * cooling
            )

    def tick64(self, heat, age, n, gamma):
        if self.lib:
            check(self.lib.mara_tick64(heat, age, n, gamma))
        else:
            for i in range(n):
                heat[i] *= gamma
                if age is not None and age[i] < 2**63 - 1:
                    age[i] += 1

    def extreme64(self, seq, high):
        if not self.lib:
            return (max if high else min)(range(len(seq)), key=seq.__getitem__)
        idx = L()
        check(self.lib.mara_extreme64((C.c_double * len(seq))(*seq), len(seq), high, idx))
        return idx.value

    def _product(self, op, a, b):
        ranks = {"dot": (1, 1), "matvec": (2, 1), "matmul": (2, 2)}
        if (
            (len(a.shape), len(b.shape)) != ranks[op]
            or a.shape[-1] != b.shape[0]
            or a.dtype != "F32"
            or b.dtype != "F32"
        ):
            raise ValueError("product shape or dtype")
        out = self.tensor(a.shape[:-1] + b.shape[1:])
        if self.lib:
            check(getattr(self.lib, "mara_" + op)(a.raw, b.raw, out.raw))
        else:
            k, n = b.shape[0], math.prod(b.shape[1:])
            for i in range(out.size):
                value = 0.0
                for j in range(k):
                    value += a.data[i // n * k + j] * b.data[j * n + i % n]
                out.data[i] = value
        return out

    def dot(self, a, b):
        return self._product("dot", a, b)

    def matmul(self, a, b):
        return self._product("matmul", a, b)

    def matvec(self, a, b):
        return self._product("matvec", a, b)

    def _apply(self, op, x, *args):
        if x.dtype != "F32" or any(
            isinstance(a, Tensor) and (a.shape != x.shape or a.dtype != x.dtype) for a in args
        ):
            raise ValueError("shape or dtype mismatch")
        args = [a if isinstance(a, Tensor) else F(a).value for a in args]
        if op == "clamp" and not args[0] <= args[1] or op == "rmsnorm" and not args[0] > 0:
            raise ValueError("invalid bounds")
        if op in ("softmax", "rmsnorm") and (not x.size or not x.shape):
            raise ValueError("empty axis")
        inplace = op in ("decay", "axpy")
        out = x if op == "decay" else args[1] if op == "axpy" else self.tensor(x.shape)
        if self.lib:
            raw = [a.raw if isinstance(a, Tensor) else a for a in args]
            if not inplace:
                raw.append(out.raw)
            check(getattr(self.lib, "mara_" + op)(x.raw, *raw))
        elif op in ("softmax", "rmsnorm"):
            k = x.shape[-1]
            for i in range(0, x.size, k):
                row = x.data[i : i + k]
                if op == "softmax":
                    peak = max(row)
                    row = [math.exp(v - peak) for v in row]
                    norm = sum(row)
                else:
                    norm = math.sqrt(sum(v * v for v in row) / k + args[0])
                out.data[i : i + k] = [v / norm for v in row]
        else:
            for i, v in enumerate(x.data):
                if op == "add":
                    r = v + args[0].data[i]
                elif op == "mul":
                    r = v * args[0].data[i]
                elif op == "axpy":
                    r = out.data[i] + args[0] * v
                elif op == "clamp":
                    r = min(args[1], max(args[0], v))
                elif op == "silu":
                    r = v / (1 + math.exp(-v)) if v >= 0 else v * math.exp(v) / (1 + math.exp(v))
                else:
                    r = v * args[0]
                out.data[i] = r
        return out

    def add(self, x, y):
        return self._apply("add", x, y)

    def mul(self, x, y):
        return self._apply("mul", x, y)

    def scale(self, x, a):
        return self._apply("scale", x, a)

    def axpy(self, x, a, y):
        return self._apply("axpy", x, a, y)

    def clamp(self, x, lo, hi):
        return self._apply("clamp", x, lo, hi)

    def decay(self, x, gamma):
        return self._apply("decay", x, gamma)

    def l2_norm(self, x):
        if x.dtype != 'F32' or len(x.shape) not in (1,2) or not x.size:
            raise ValueError("expected F32 vector or matrix")
        out = Tensor(self, x.shape, 'F32', local=True)
        if self.lib:
            check(self.lib.mara_l2_norm(x.raw, out.raw))
        else:
            d = x.shape[-1]
            for i in range(0, x.size, d):
                row = x.data[i:i+d]
                norm = math.sqrt(sum(v*v for v in row))
                if not math.isfinite(norm):
                    raise ValueError("non-finite vector")
                if norm >= 1e-8:
                    out.data[i:i+d] = [v/norm for v in row]
        return out

    def softmax(self, x):
        return self._apply("softmax", x)

    def rmsnorm(self, x, eps=1e-6):
        return self._apply("rmsnorm", x, eps)

    def silu(self, x):
        return self._apply("silu", x)

    def _extreme(self, x, high):
        if not x.size or x.dtype != "F32":
            raise ValueError("expected nonempty F32")
        if not self.lib:
            return self.extreme64(x.data, high)
        idx = L()
        check((self.lib.mara_argmax if high else self.lib.mara_argmin)(x.raw, idx))
        return idx.value

    def argmin(self, x):
        return self._extreme(x, False)

    def argmax(self, x):
        return self._extreme(x, True)

    def _row(self, x, i, y):
        if len(x.shape) != 2 or type(i) is not int or not 0 <= i < x.shape[0]:
            raise ValueError("row index")
        write = y is not None
        if not write:
            y = self.tensor(x.shape[1:], dtype=x.dtype)
        if y.shape != x.shape[1:] or x.dtype != y.dtype:
            raise ValueError("row shape or dtype")
        if self.lib:
            check(
                (self.lib.mara_scatter_row if write else self.lib.mara_gather_row)(x.raw, i, y.raw)
            )
        elif write:
            x.data[i * y.size : (i + 1) * y.size] = y.data[:]
        else:
            y.data[:] = x.data[i * y.size : (i + 1) * y.size]
        return x if write else y

    def gather_row(self, x, i):
        return self._row(x, i, None)

    def scatter_row(self, x, i, y):
        return self._row(x, i, y)

    def save(self, path, tensors, metadata=None):
        metadata = metadata or {}
        if "__metadata__" in tensors or any(
            type(s) is not str or "\0" in s for s in (*tensors, *metadata, *metadata.values())
        ):
            raise ValueError("invalid name or metadata")
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            if self.lib:
                entries = (Entry * len(tensors))(
                    *(Entry(k.encode(), t.raw) for k, t in tensors.items())
                )
                meta = (Meta * len(metadata))(
                    *(Meta(k.encode(), v.encode()) for k, v in metadata.items())
                )
                check(
                    self.lib.mara_safetensors_save(
                        str(temp).encode(), File(len(entries), len(meta), entries, meta)
                    )
                )
            else:
                save_python(temp, tensors, metadata)
            with temp.open("rb+") as stream:
                os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def load(self, path):
        if not self.lib:
            return load_python(self, Path(path))
        src = File()
        check(self.lib.mara_safetensors_load(str(path).encode(), src))
        try:
            result = {}
            for e in src.entries[: src.count]:
                t = e.tensor
                x = self.tensor(t.shape[: t.ndim], dtype="F32" if t.dtype == 1 else "I32")
                C.memmove(x.raw.data, t.data, x.size * 4)
                result[e.name.decode()] = x
            return result, {
                m.key.decode(): m.value.decode() for m in src.metadata[: src.metadata_count]
            }
        finally:
            self.lib.mara_file_free(src)


def save_python(path, tensors, meta):
    header = {"__metadata__": meta} if meta else {}
    start = 0
    for k, t in tensors.items():
        end = start + t.size * 4
        header[k] = dict(dtype=t.dtype, shape=t.shape, data_offsets=(start, end))
        start = end
    raw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    if len(raw) > 100000000 or start > MAX_BYTES:
        raise ValueError("file too large")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for t in tensors.values():
            f.write(t.bytes())


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def load_python(backend, path):
    def require(ok):
        if not ok:
            raise ValueError("invalid safetensors file")

    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        n = int.from_bytes(f.read(8), "little")
        require(2 <= n <= min(100000000, size - 8) and size - 8 - n <= MAX_BYTES)
        raw = f.read(n)
        require(raw.startswith(b"{"))
        try:
            header = json.loads(raw.decode(), object_pairs_hook=unique)
        except RecursionError as exc:
            raise ValueError("invalid safetensors header") from exc
        require(type(header) is dict)
        meta = header.pop("__metadata__", {})
        require(
            type(meta) is dict
            and all(type(s) is str and "\0" not in s for s in (*meta, *meta.values(), *header))
        )
        for value in (*meta, *meta.values(), *header):
            value.encode("utf-8")
        specs = []
        for name, d in header.items():
            require(type(d) is dict and set(d) == {"dtype", "shape", "data_offsets"})
            shape, bounds = d["shape"], d["data_offsets"]
            require(
                d["dtype"] in ("F32", "I32")
                and type(shape) is list
                and type(bounds) is list
                and len(bounds) == 2
                and all(type(x) is int for x in bounds)
            )
            require(bounds[1] - bounds[0] == layout(shape)[0] * 4)
            specs.append((*bounds, name))
        out = {}
        for start, end, name in sorted(specs):
            require(start == f.tell() - 8 - n and end <= size - 8 - n)
            t = backend.tensor(header[name]["shape"], dtype=header[name]["dtype"])
            data = f.read(end - start)
            require(len(data) == end - start)
            C.memmove(t.raw.data, endian(data), len(data))
            out[name] = t
        require(f.tell() == size)
        return out, meta
