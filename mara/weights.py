"""V23 checkpoint mapping. The manifest has identities, not a JSON weight copy."""

from hashlib import sha256
import json
import math
import struct

from . import snapshot
from .frames import ACTIONS, MAX_SLOTS
from .slots import BrainScale
from .tensor_backend import Backend, unique


# Each physical column maps to one scalar or a small fixed-width vector per row.
def tables(data, scale):
    yield (
        "plastic",
        scale.plastic_cap,
        data["field"]["parameters"],
        (("weights", "weight"), ("heat", "heat"), ("obs", "observations"), ("age", "age")),
    )
    yield (
        "lexicon",
        scale.lexicon_cap,
        data.get("assoc", []),
        (
            ("values", "expected_delta variance consistency"),
            ("heat", "heat"),
            ("obs", "hits signed_hits"),
        ),
    )
    yield (
        "self_reg",
        scale.self_reg_cap,
        data.get("self_regulation", {}).get("slots", []),
        (
            ("offsets", "offset"),
            ("heat", "heat"),
            ("obs", "observations"),
            ("probe", "last_probe evidence"),
        ),
    )
    yield (
        "tactics",
        scale.tactics_cap,
        data["speaker_tactics"],
        (("deltas", "expected_delta"), ("heat", "heat"), ("obs", "observations")),
    )
    yield (
        "broca",
        scale.broca_cap,
        data["broca_frames"]["frames"],
        (
            ("action_scores", " ".join(ACTIONS)),
            ("heat", "heat"),
            ("uses", "uses"),
            ("counts", "corpus_freq tried"),
        ),
    )
    yield (
        "habits",
        32,
        data.get("habits", []),
        (("scores", "score"), ("heat", "heat"), ("obs", "hits")),
    )
    for key in ("fast", "archive"):
        yield (
            key,
            data["limit"],
            data[key],
            (("values", "benefit harm surprise"), ("heat", "heat"), ("obs", "n last outcome")),
        )
    yield "seeds", data["limit"], data["seeds"], (("values", "benefit harm"),)


def require(condition):
    if not condition:
        raise ValueError("invalid Mara tensor manifest or data")


def columns(data, scale):
    for name, cap, items, schema in tables(data, scale):
        require(type(items) is list and len(items) <= cap)
        if name == "seeds":
            rows = [dict(benefit=r[2], harm=r[3]) if len(r) == 4 else {} for r in items]
        elif name == "broca":
            rows = items
        else:
            rows = [r[-1] for r in items]
        for col, fields in schema:
            keys = fields.split()
            dtype = "I32" if col in ("obs", "age", "probe", "uses", "counts") else "F32"
            shape = (cap, len(keys)) if len(keys) > 1 else (cap,)
            records = [r["action_scores"] for r in rows] if col == "action_scores" else rows
            yield name + "." + col, shape, dtype, records, keys
        if name == "seeds":
            for item, row in zip(items, rows):
                item[2:] = [row["benefit"], row["harm"]] if row else []


def export(core, path):
    data = snapshot.pack(core,tensor_manifest=True)
    tensors = {"synaptic."+name:t for name,t in zip(core.synaptic.names,core.synaptic.buffers())}
    make = core.backend.tensor
    for name, shape, dtype, rows, keys in columns(data, core.scale):
        t = tensors[name] = make(shape, dtype=dtype)
        # The companion words preserve V22 doubles exactly. On import an
        # external change to a public F32 value takes precedence over them.
        if dtype == "F32":
            exact = tensors["exact." + name] = make((*shape, 2), dtype="I32")
        for i, row in enumerate(rows):
            for j, key in enumerate(keys):
                index = i * len(keys) + j
                x = row.pop(key)
                if dtype == "F32":
                    exact.data[2 * index : 2 * index + 2] = struct.unpack(
                        "<ii", struct.pack("<d", x)
                    )
                elif not -(2**31) <= x < 2**31:
                    # Only emit high words for a very long-lived counter.
                    high = "high." + name
                    if high not in tensors:
                        tensors[high] = make((*shape, 2), dtype="I32")
                    tensors[high].data[2 * index : 2 * index + 2] = [1, x >> 32]
                    x = (x + 2**31) % 2**32 - 2**31
                t.data[index] = x
    params = data["field"]["parameters"]
    keys = tensors["plastic.keys"] = make((core.scale.plastic_cap,), dtype="I32")
    for i in range(len(params)):
        keys.data[i] = i + 1
    lang = core.broca_frames
    d = lang.d_slot
    b_proto = tensors["broca.slot_proto"] = make((core.scale.broca_cap, MAX_SLOTS, d), dtype="F32")
    b_tight = tensors["broca.slot_tightness"] = make((core.scale.broca_cap, MAX_SLOTS), dtype="F32")
    b_obs = tensors["broca.slot_obs"] = make((core.scale.broca_cap, MAX_SLOTS), dtype="I32")
    for out_i, f in enumerate(lang._frames.values()):
        src_i = f._binding[1]
        p_src = src_i * MAX_SLOTS * d
        p_dst = out_i * MAX_SLOTS * d
        b_proto.data[p_dst : p_dst + MAX_SLOTS * d] = lang.slot_proto.data[p_src : p_src + MAX_SLOTS * d]
        s_src = src_i * MAX_SLOTS
        s_dst = out_i * MAX_SLOTS
        b_tight.data[s_dst : s_dst + MAX_SLOTS] = lang.slot_tightness.data[s_src : s_src + MAX_SLOTS]
        b_obs.data[s_dst : s_dst + MAX_SLOTS] = lang.slot_obs.data[s_src : s_src + MAX_SLOTS]
    meta = {
        "mara.version": "25",
        "mara.state": snapshot.encode(data).decode(),
        "mara.actions": ",".join(ACTIONS),
    }
    core.backend.save(path, tensors, meta)


def restore(cls, path, backend):
    tensors, meta = Backend(backend).load(path)
    try:
        require(meta["mara.version"] in ("23","24","25") and meta["mara.actions"] == ",".join(ACTIONS))
        data = json.loads(meta["mara.state"], object_pairs_hook=unique)
        scale = BrainScale(**data.get("brain_scale", {}))

        def take(name, shape, dtype, count):
            t = tensors.pop(name)
            require(t.shape == shape and t.dtype == dtype)
            start = count * math.prod(shape[1:]) * 4
            require(not any(t.bytes()[start:]))
            return t

        params = data["field"]["parameters"]
        ids = take("plastic.keys", (scale.plastic_cap,), "I32", len(params))
        require(sorted(ids.data[: len(params)]) == list(range(1, len(params) + 1)))
        data["field"]["parameters"] = [params[i - 1] for i in ids.data[: len(params)]]
        for name, shape, dtype, rows, keys in columns(data, scale):
            t = take(name, shape, dtype, len(rows))
            if dtype == "F32":
                exact = take("exact." + name, (*shape, 2), "I32", len(rows))
            high = None
            if dtype == "I32" and "high." + name in tensors:
                high = take("high." + name, (*shape, 2), "I32", len(rows))
            for i, row in enumerate(rows):
                for j, key in enumerate(keys):
                    index = i * len(keys) + j
                    x = t.data[index]
                    require(key not in row and math.isfinite(x))
                    if dtype == "F32":
                        raw = struct.pack("<ii", *exact.data[2 * index : 2 * index + 2])
                        old = struct.unpack("<d", raw)[0]
                        require(math.isfinite(old))
                        if struct.pack("<f", old) == struct.pack("<f", x):
                            x = old
                    elif high is not None:
                        present, upper = high.data[2 * index : 2 * index + 2]
                        require(present in (0, 1) and upper >= 0 and (present or not upper))
                        if present:
                            x = (upper << 32) + (x & 0xFFFFFFFF)
                    row[key] = x
        require(("synaptic" in data) == (meta["mara.version"] in ("24","25")))
        data["checksum"] = sha256(snapshot.encode(data)).hexdigest()
        core = snapshot.restore(cls, data, backend,tensors=tensors)
        require(not tensors)
        return core
    except (
        AttributeError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        RecursionError,
        struct.error,
    ) as exc:
        raise ValueError("invalid Mara checkpoint") from exc
