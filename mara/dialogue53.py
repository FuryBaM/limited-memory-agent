"""V53: quantize persistent NEXT weights after each write, never the physiology."""
from random import Random
from .dialogue52 import Core52, transitions
from .precision import Packed, encode, MODES

FIELDS = ("residual", "origin", "hypothesis", "inhibition")


def storage(mode, name):
    if mode == "mixed":
        return "int4" if name == "residual" else "fp16"
    return mode


class Core53(Core52):
    def __init__(self, *args, precision="mixed", **kwargs):
        super().__init__(*args, **kwargs)
        if precision not in MODES:
            raise ValueError("unknown precision")
        self.precision = precision
        self.rounding = Random(self.field.seed) if precision == "int4_sr" else None

    def _pack(self, mode, values):
        return Packed(mode, encode(mode, values, self.rounding))

    def _restore_weights(self, mode, text, values):
        return Packed.restore(mode, text, values)

    def compress(self):
        for row in transitions(self.associative):
            for name in FIELDS:
                v = getattr(row, name)
                if v and not isinstance(v, Packed):
                    mode = storage(self.precision, name)
                    setattr(row, name, self._pack(mode, v))

    def hear(self, text, sid="A"):
        turn = super().hear(text, sid)
        self.compress()
        return turn

    def _step(self, index):
        super()._step(index)
        self.compress()

    def payload(self):
        return sum(len(v.data) for row in transitions(self.associative)
                   for name in FIELDS if (v := getattr(row, name)))

    def dump_internal(self):
        packed = [[getattr(r, k).data.hex() if getattr(r, k) else "" for k in FIELDS]
                  for r in transitions(self.associative)]
        return dict(version=53, base=super().dump_internal(), precision=self.precision,
                    packed=packed, rng=self.rounding.getstate()[1] if self.rounding else None)

    def restore_internal(self, data):
        if isinstance(data, dict) and data.get("version") == 49:
            super().restore_internal(data)
            self.compress()
            return
        if (not isinstance(data, dict) or set(data) != {"version","base","precision","packed","rng"}
                or data["version"] != 53 or data["precision"] not in MODES):
            raise ValueError("invalid V53 state")
        super().restore_internal(data["base"])
        self.precision = data["precision"]
        state = data["rng"]
        if self.precision == "int4_sr":
            if (not isinstance(state, (list, tuple)) or len(state) != 625
                    or any(type(x) is not int or not 0 <= x < 2**32 for x in state)
                    or state[-1] > 624):
                raise ValueError("invalid rounding state")
            self.rounding = Random(0)
            self.rounding.setstate((3, tuple(state), None))
        elif state is not None:
            raise ValueError("unexpected rounding state")
        rows = transitions(self.associative)
        if not isinstance(data["packed"], list) or len(rows) != len(data["packed"]):
            raise ValueError("invalid packed trace count")
        for row, values in zip(rows, data["packed"]):
            if not isinstance(values, list) or len(values) != len(FIELDS):
                raise ValueError("invalid packed trace")
            for name, text in zip(FIELDS, values):
                v = getattr(row, name)
                if v or text != "":
                    setattr(row, name, self._restore_weights(storage(self.precision, name), text, v))
