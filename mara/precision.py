"""Little-endian weight blocks. Arithmetic uses Python floats, storage uses bytes."""
from bisect import bisect_left
from math import hypot, isfinite
from struct import pack, unpack, unpack_from

MODES = ("fp32", "fp16", "int8", "int4", "fp4", "int4_sr", "mixed")
LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6.)
CUTS = (.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)
SIZE = dict(fp32=128, fp16=64, int8=36, int4=20, int4_sr=20, fp4=20)


def e2m1(value):
    i = bisect_left(CUTS, abs(value))
    i += int(i < 7 and abs(value) == CUTS[i] and i % 2 == 1)
    return i + 8*(value < 0)


def encode(mode, values, rng):
    if mode not in SIZE or len(values) not in (32, 1024):
        raise ValueError("invalid weight block")
    if mode in ("fp32", "fp16"):
        return pack("<%d%s" % (len(values), "f" if mode == "fp32" else "e"), *values)
    data = bytearray()
    for start in range(0, len(values), 32):
        block = values[start:start+32]
        limit = 127 if mode == "int8" else 6 if mode == "fp4" else 7
        raw = pack("<f", max(map(abs, block))/limit)
        data.extend(raw)
        scale, = unpack("<f", raw)
        if not scale:
            data.extend(bytes(SIZE[mode]-4))
            continue
        if mode == "int8":
            data.extend(pack("<32b", *(max(-127, min(127, round(v/scale))) for v in block)))
            continue
        if mode == "fp4":
            codes = [e2m1(v/scale) for v in block]
        elif mode == "int4_sr":
            codes = []
            for v in block:
                z = abs(v)/scale
                i = int(z)
                codes.append(min(7, i+(rng.random() < z-i)) + 8*(v < 0))
        else:
            codes = [min(7, round(abs(v)/scale))+8*(v < 0) for v in block]
        data.extend(a | b << 4 for a, b in zip(codes[::2], codes[1::2]))
    return bytes(data)


def decode(mode, data):
    size = SIZE[mode]
    if mode in ("fp32", "fp16"):
        return unpack("<%d%s" % (32*len(data)//size, "f" if mode == "fp32" else "e"), data)
    result = []
    for offset in range(0, len(data), size):
        scale, = unpack_from("<f", data, offset)
        if not isfinite(scale) or scale < 0:
            raise ValueError("invalid block scale")
        if mode == "int8":
            result.extend(scale*v for v in unpack_from("<32b", data, offset+4))
        else:
            levels = LEVELS if mode == "fp4" else range(8)
            lut = tuple(scale*v for v in levels)+tuple(-scale*v for v in levels)
            for byte in data[offset+4:offset+size]:
                result.extend((lut[byte & 15], lut[byte >> 4]))
    return tuple(result)


class Packed:
    __slots__ = ("mode", "data")

    def __init__(self, mode, data):
        self.mode, self.data = mode, data

    def __len__(self):
        return 32*len(self.data)//SIZE[self.mode]

    def __iter__(self):
        values = decode(self.mode, self.data)
        # The three short state vectors live inside the unit ball.
        if len(values) == 32:
            norm = hypot(*values)
            if norm > 1:
                return iter(tuple(v/norm for v in values))
        return iter(values)

    def __getitem__(self, index):
        return tuple(self)[index]

    @classmethod
    def restore(cls, mode, text, expected):
        if not isinstance(text, str) or len(text) != len(expected)//32*SIZE[mode]*2:
            raise ValueError("invalid packed length")
        obj = cls(mode, bytes.fromhex(text))
        if len(obj.data)*2 != len(text) or tuple(obj) != tuple(expected):
            raise ValueError("inconsistent weights")
        return obj
