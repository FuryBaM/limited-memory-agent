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
        token_project_form=[S, L, C.c_uint64, t],
        broca_slot_update=[t, t, t, L, L, t, L, F],
        broca_slot_score=[t, t, t, ids, L, t, L, L, t, t],
        broca_ctx_hash=[S, L, C.c_uint64, L, p],
        broca_ctx_update=[t, t, L, S, L, S, L, C.c_uint64],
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


_MASK64 = 0xFFFFFFFFFFFFFFFF


def _mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _fnv1a64(parts, seed):
    h = (0xCBF29CE484222325 ^ (seed & _MASK64)) & _MASK64
    for data in parts:
        for b in data:
            h = ((h ^ b) * 0x100000001B3) & _MASK64
    return _mix64(h)


def slot_fit_floor(tightness, obs):
    if obs < 3 or tightness < 0.16:
        return -1.0
    conf = min(1.0, (obs - 2) / 3.0)
    return tightness * 0.50 * conf


def _project_form_py(raw_utf8, d_slot, seed):
    pos = []
    n_bytes = len(raw_utf8)
    i = 0
    while i < n_bytes and len(pos) < 128:
        pos.append(i)
        c = raw_utf8[i]
        if c < 0x80:
            i += 1
        elif (c & 0xE0) == 0xC0:
            i += 2
        elif (c & 0xF0) == 0xE0:
            i += 3
        elif (c & 0xF8) == 0xF0:
            i += 4
        else:
            i += 1
        if i > n_bytes:
            i = n_bytes
    length = len(pos)
    pos.append(n_bytes)
    if length == 0:
        return [0.0] * d_slot
    v = [0.0] * d_slot

    def add(parts, wt):
        h = _fnv1a64(parts, seed)
        v[(h >> 1) % d_slot] += wt if (h & 1) else -wt

    add((raw_utf8[pos[length - 1] : pos[length]], b"$"), 2.2)
    if length >= 2:
        add((raw_utf8[pos[length - 2] : pos[length]], b"$"), 3.0)
    if length >= 3:
        add((raw_utf8[pos[length - 3] : pos[length]], b"$"), 2.8)
    if length >= 4:
        add((raw_utf8[pos[length - 4] : pos[length]], b"$"), 2.0)
    add((b"L2=", str(min(length, 14) // 2).encode("ascii")), 0.9)
    add((b"L2s=", str((min(length, 14) + 1) // 2).encode("ascii")), 0.9)
    add((b"^", raw_utf8[0 : pos[1]]), 0.25)
    if length >= 2:
        add((b"^", raw_utf8[0 : pos[2]]), 0.25)
    norm = math.sqrt(sum(x * x for x in v))
    if norm < 1e-8:
        return [0.0] * d_slot
    return [x / norm for x in v]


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

    def token_project_form(self, token, d_slot, seed=0):
        if type(token) is not str or type(d_slot) is not int or d_slot < 1:
            raise ValueError("invalid form projection arguments")
        raw = token.casefold().encode("utf-8")
        out = Tensor(self, (d_slot,), "F32", local=True)
        seed_u64 = seed & _MASK64
        if self.lib:
            check(self.lib.mara_token_project_form(raw, len(raw), seed_u64, out.raw))
        else:
            out.data[:] = _project_form_py(raw, d_slot, seed_u64)
        return out

    def broca_slot_update(self, protos, obs, tightness, frame_id, slot_idx, tok_vec, alpha=0.0):
        if (
            len(protos.shape) != 3
            or protos.dtype != "F32"
            or obs.shape != protos.shape[:2]
            or obs.dtype != "I32"
            or tightness.shape != protos.shape[:2]
            or tightness.dtype != "F32"
        ):
            raise ValueError("invalid broca profile buffers")
        fcap, mslots, d_slot = protos.shape
        if not (0 <= frame_id < fcap and 0 <= slot_idx < mslots):
            raise ValueError("invalid frame or slot index")
        if tok_vec.shape != (d_slot,) or tok_vec.dtype != "F32":
            raise ValueError("invalid token vector")
        alpha_f = F(alpha).value
        if not (math.isfinite(alpha_f) and 0.0 <= alpha_f <= 1.0):
            raise ValueError("invalid alpha")
        if self.lib:
            check(
                self.lib.mara_broca_slot_update(
                    protos.raw,
                    obs.raw,
                    tightness.raw,
                    frame_id,
                    slot_idx,
                    tok_vec.raw,
                    d_slot,
                    alpha_f,
                )
            )
            return
        tv = tok_vec.data[:]
        if not all(map(math.isfinite, tv)):
            raise ValueError("non-finite token vector")
        norm = math.sqrt(sum(float(x) * float(x) for x in tv))
        if norm < 1e-8:
            return
        u = [float(x) / norm for x in tv]
        slot_flat = frame_id * mslots + slot_idx
        base = slot_flat * d_slot
        n = obs.data[slot_flat]
        if n <= 0:
            protos.data[base : base + d_slot] = u
            tightness.data[slot_flat] = 1.0
            obs.data[slot_flat] = 1
            return
        p = [float(x) for x in protos.data[base : base + d_slot]]
        sim = sum(a * b for a, b in zip(p, u))
        w = (1.0 / (n + 1.0)) if alpha_f == 0.0 else float(alpha_f)
        tmp = [(1.0 - w) * a + w * b for a, b in zip(p, u)]
        pnorm = math.sqrt(sum(x * x for x in tmp))
        if pnorm < 1e-8:
            protos.data[base : base + d_slot] = [0.0] * d_slot
        else:
            protos.data[base : base + d_slot] = [x / pnorm for x in tmp]
        if n == 1:
            tightness.data[slot_flat] = sim
        else:
            tw = (1.0 / float(n)) if alpha_f == 0.0 else float(alpha_f)
            tightness.data[slot_flat] = float(tightness.data[slot_flat]) + tw * (
                sim - float(tightness.data[slot_flat])
            )
        if n < 2**31 - 1:
            obs.data[slot_flat] = n + 1

    def broca_slot_score(self, protos, obs, tightness, frame_ids, tok_vecs, slots=1):
        if (
            len(protos.shape) != 3
            or protos.dtype != "F32"
            or obs.shape != protos.shape[:2]
            or obs.dtype != "I32"
            or tightness.shape != protos.shape[:2]
            or tightness.dtype != "F32"
        ):
            raise ValueError("invalid broca profile buffers")
        fcap, mslots, d_slot = protos.shape
        if slots not in (1, mslots):
            raise ValueError("slots must be 1 or MAX_SLOTS")
        if len(tok_vecs.shape) != 2 or tok_vecs.dtype != "F32" or tok_vecs.shape[1] != d_slot:
            raise ValueError("invalid tok_vecs")
        fids = tuple(frame_ids)
        n_frames = len(fids)
        n_toks = tok_vecs.shape[0]
        if any(type(i) is not int or not 0 <= i < fcap for i in fids):
            raise ValueError("invalid frame id")
        out_shape = (n_frames, n_toks) if slots == 1 else (n_frames, mslots, n_toks)
        out_fit = Tensor(self, out_shape, "F32", local=True)
        out_pass = Tensor(self, out_shape, "I32", local=True)
        if self.lib:
            c_ids = (I * n_frames)(*fids) if n_frames else None
            check(
                self.lib.mara_broca_slot_score(
                    protos.raw,
                    obs.raw,
                    tightness.raw,
                    c_ids,
                    n_frames,
                    tok_vecs.raw,
                    n_toks,
                    d_slot,
                    out_fit.raw,
                    out_pass.raw,
                )
            )
            return out_fit, out_pass
        pd = protos.data
        od = obs.data
        td = tightness.data
        kd = tok_vecs.data
        fd = out_fit.data
        qd = out_pass.data
        for fi, fid in enumerate(fids):
            for s in range(slots):
                slot_flat = fid * mslots + s
                n = od[slot_flat]
                out_base = (fi * slots + s) * n_toks
                if n <= 0:
                    for ti in range(n_toks):
                        fd[out_base + ti] = 0.0
                        qd[out_base + ti] = 1
                    continue
                pbase = slot_flat * d_slot
                fl = slot_fit_floor(float(td[slot_flat]), n)
                for ti in range(n_toks):
                    tbase = ti * d_slot
                    dot = 0.0
                    for j in range(d_slot):
                        dot += float(pd[pbase + j]) * float(kd[tbase + j])
                    fd[out_base + ti] = dot
                    qd[out_base + ti] = 1 if dot >= fl else 0
        return out_fit, out_pass

    def broca_ctx_hash(self, token, ctx_cap, seed=0):
        if type(token) is not str or type(ctx_cap) is not int or ctx_cap < 1:
            raise ValueError("invalid broca_ctx_hash arguments")
        raw = token.casefold().encode("utf-8")
        seed_u64 = seed & _MASK64
        if self.lib:
            out = L()
            check(self.lib.mara_broca_ctx_hash(raw, len(raw), seed_u64, ctx_cap, out))
            return out.value
        return _fnv1a64((b"ctx:", raw), seed_u64) % ctx_cap

    def broca_ctx_update(self, ctx_vecs, ctx_obs, bucket, left, right, seed=0):
        if (
            len(ctx_vecs.shape) != 2
            or ctx_vecs.dtype != "F32"
            or len(ctx_obs.shape) != 1
            or ctx_obs.dtype != "I32"
            or ctx_obs.shape[0] != ctx_vecs.shape[0]
        ):
            raise ValueError("invalid broca ctx buffers")
        ccap, d = ctx_vecs.shape
        if type(bucket) is not int or not 0 <= bucket < ccap:
            raise ValueError("invalid ctx bucket")
        l_raw = left.casefold().encode("utf-8") if left else b""
        r_raw = right.casefold().encode("utf-8") if right else b""
        if not l_raw and not r_raw:
            return
        seed_u64 = seed & _MASK64
        if self.lib:
            check(
                self.lib.mara_broca_ctx_update(
                    ctx_vecs.raw,
                    ctx_obs.raw,
                    bucket,
                    l_raw,
                    len(l_raw),
                    r_raw,
                    len(r_raw),
                    seed_u64,
                )
            )
            return
        u = [0.0] * d
        for tags, raw, wt in (
            ((b"L0:", b"L1:", b"L2:", b"L3:"), l_raw, 1.5),
            ((b"R0:", b"R1:", b"R2:", b"R3:"), r_raw, 1.0),
        ):
            if not raw:
                continue
            for tag in tags:
                h = _fnv1a64((tag, raw), seed_u64)
                u[(h >> 1) % d] += wt if (h & 1) else -wt
        norm = math.sqrt(sum(x * x for x in u))
        if norm < 1e-8:
            return
        u = [x / norm for x in u]
        base = bucket * d
        n = ctx_obs.data[bucket]
        if n <= 0:
            ctx_vecs.data[base : base + d] = u
            ctx_obs.data[bucket] = 1
            return
        w = max(0.02, 1.0 / (n + 1.0))
        tmp = [(1.0 - w) * float(ctx_vecs.data[base + j]) + w * u[j] for j in range(d)]
        pnorm = math.sqrt(sum(x * x for x in tmp))
        if pnorm < 1e-8:
            ctx_vecs.data[base : base + d] = [0.0] * d
        else:
            ctx_vecs.data[base : base + d] = [x / pnorm for x in tmp]
        if n < 2**31 - 1:
            ctx_obs.data[bucket] = n + 1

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
