"""Dense, stable-index CPU columns behind the existing dataclass API.

On-line columns retain V22 binary64/int64 precision. The C kernels borrow
aligned buffers; the Python fallback operates on the very same layout.
"""

import ctypes as C
from dataclasses import dataclass, fields
from collections.abc import Mapping
from copy import deepcopy
from .tensor_backend import Backend


@dataclass(frozen=True, slots=True)
class BrainScale:
    plastic_cap: int = 1000
    lexicon_cap: int = 500
    self_reg_cap: int = 100
    tactics_cap: int = 64
    broca_cap: int = 512
    broca_ctx_cap: int = 1024

    synaptic_v: int = 500
    d_core: int = 32
    d_plast: int = 8
    assoc_cap: int = 256

    def __post_init__(self):
        for f in fields(self):
            n = getattr(self, f.name)
            if type(n) is not int or not f.default <= n <= 1_000_000:
                raise ValueError(f"invalid {f.name}")

        # V23 and V24 capacity names control one common token namespace.
        cap = max(self.lexicon_cap,self.synaptic_v)
        object.__setattr__(self,'synaptic_v',cap)
        object.__setattr__(self,'lexicon_cap',cap)
        if cap*(self.d_core+self.d_plast+3)>2**26:
            raise ValueError('synaptic allocation too large')

    @property
    def active_cap(self):
        return self.plastic_cap * 4 // 5


def aligned(typ, capacity):
    storage = C.create_string_buffer(C.sizeof(typ) * capacity + 63)
    return (typ * capacity).from_buffer(storage, -C.addressof(storage) % 64)


def columnar(cls):
    """Use the regular slot until insertion, then access its column by row."""
    types = {
        f.name: C.c_double if f.type is float else C.c_int64
        for f in fields(cls)
        if f.type in (int, float)
    }

    def column(name):
        slot = getattr(cls, name)

        def read(obj):
            binding = obj._binding
            if binding is None:
                return slot.__get__(obj)
            store, i = binding
            return store.arrays[name][i]

        def write(obj, value):
            binding = obj._binding
            if binding is None:
                slot.__set__(obj, value)
            else:
                store, i = binding
                store.arrays[name][i] = value

        return property(read, write)

    class Row(cls):
        __slots__ = ("_binding",)
        column_types = types

        def __init__(self, *args, **kwargs):
            object.__setattr__(self, "_binding", None)
            super().__init__(*args, **kwargs)

        def __deepcopy__(self, memo):
            return type(self)(
                **{f.name: deepcopy(getattr(self, f.name), memo) for f in fields(self)}
            )

    for name in types:
        setattr(Row, name, column(name))
    Row.__name__ = Row.__qualname__ = cls.__name__
    return Row


class ScoreView(Mapping):
    """Fixed action vocabulary, one dense column per score."""

    def __init__(self, row):
        self.row = row

    def __len__(self):
        return len(self.row.actions)

    def __iter__(self):
        return iter(self.row.actions)

    def __getitem__(self, key):
        store, index = self.row._binding
        return store.arrays["score." + key][index]

    def __setitem__(self, key, value):
        store, index = self.row._binding
        store.arrays["score." + key][index] = value

    def __deepcopy__(self, memo):
        return dict(self)


class Columns:
    def __init__(self, row_type, capacity, backend=None):
        self.backend = backend or Backend("py")
        self.row_type = row_type
        self.rows = []
        self.arrays = {}
        self.grow(capacity)

    def grow(self, capacity):
        if self.arrays and capacity == self.capacity:
            return
        if self.arrays and capacity < self.capacity:
            raise ValueError("cannot shrink")
        new = {name: aligned(typ, capacity) for name, typ in self.row_type.column_types.items()}
        for action in getattr(self.row_type, "actions", ()):
            new["score." + action] = aligned(C.c_double, capacity)
        for name, old in self.arrays.items():
            C.memmove(new[name], old, C.sizeof(old))
        self.arrays = new
        self.capacity = capacity

    def bind(self, row):
        if row._binding is not None or len(self.rows) >= self.capacity:
            raise ValueError("invalid slot insertion")
        index = len(self.rows)
        for name, a in self.arrays.items():
            a[index] = (
                row.action_scores[name[6:]] if name.startswith("score.") else getattr(row, name)
            )
        if hasattr(row, "actions"):
            row.action_scores = ScoreView(row)
        self.rows.append(row)
        object.__setattr__(row, "_binding", (self, index))

    def remove(self, row):
        _, index = row._binding
        last = self.rows.pop()
        if hasattr(row, "actions"):
            row.action_scores = dict(row.action_scores)
        object.__setattr__(row, "_binding", None)
        for name, a in self.arrays.items():
            if not name.startswith("score."):
                object.__setattr__(row, name, a[index])
            a[index] = a[len(self.rows)]
            a[len(self.rows)] = 0
        if row is not last:
            self.rows[index] = last
            object.__setattr__(last, "_binding", (self, index))

    def tick(self, gamma):
        if self.rows:
            self.backend.tick64(self.arrays["heat"], self.arrays.get("age"), len(self.rows), gamma)


class Rows(dict):
    """Ordered keys preserve tie breaking independently of dense row indices."""

    def __init__(self, columns):
        super().__init__()
        self.store = columns

    def __setitem__(self, key, value):
        if key in self:
            old = self[key]
            if hasattr(old, "actions"):
                old.action_scores = dict(old.action_scores)
            _, i = old._binding
            object.__setattr__(old, "_binding", None)
            for name, a in self.store.arrays.items():
                if name.startswith("score."):
                    a[i] = value.action_scores[name[6:]]
                else:
                    object.__setattr__(old, name, a[i])
                    a[i] = getattr(value, name)
            if hasattr(value, "actions"):
                value.action_scores = ScoreView(value)
            self.store.rows[i] = value
            object.__setattr__(value, "_binding", (self.store, i))
        else:
            self.store.bind(value)
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self.store.remove(self[key])
        super().__delitem__(key)

    def __deepcopy__(self, memo):
        out = Rows(Columns(self.store.row_type, self.store.capacity, self.store.backend))
        for k, v in self.items():
            out[k] = deepcopy(v, memo)
        return out

    def coldest(self):
        index = self.store.backend.extreme64([v.heat for v in self.values()], False)
        return list(self)[index]


def scale_brain(core, new_scale):
    if not isinstance(new_scale, BrainScale):
        raise ValueError("expected BrainScale")
    if any(getattr(new_scale, f.name) < getattr(core.scale, f.name) for f in fields(new_scale)):
        raise ValueError("scale only supports growth")
    layer = core.synaptic.resized(new_scale.synaptic_v,new_scale.d_core,new_scale.d_plast)
    for owner, rows, cap in (
        (core.field, core.field._zones["active"], new_scale.plastic_cap),
        (core.lexicon, core.lexicon._entries, new_scale.lexicon_cap),
        (core.self_regulation, core.self_regulation._slots, new_scale.self_reg_cap),
        (core.speaker_tactics, core.speaker_tactics._slots, new_scale.tactics_cap),
    ):
        rows.store.grow(cap)
        owner.capacity = cap
    core.broca_frames.resize(
        new_scale.broca_cap,
        max(core.broca_frames.d_slot, new_scale.d_core),
        new_ctx_cap=max(core.broca_frames.ctx_cap, new_scale.broca_ctx_cap),
        backend=core.backend,
    )
    core.field.active_limit = new_scale.active_cap
    if hasattr(core, "associative") and new_scale.assoc_cap > core.associative.capacity:
        core.associative = core.associative.resized(new_scale.assoc_cap)
    core.synaptic = core.lexicon.synaptic = layer
    layer.on_evict = core.lexicon.evict
    core.field.bind_synaptic(layer)
    core.scale = new_scale
    return core
