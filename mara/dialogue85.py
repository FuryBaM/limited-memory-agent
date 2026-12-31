"""Plastic context projections. No persistent list of lexical addresses."""
from itertools import product
from math import hypot, sqrt
from zlib import crc32

from .areas82 import BANKS, N, SIZE
from .dialogue83 import Core83
from .language80 import LocalLanguage, Pulse

CONTEXTS = 512
MASK = (1<<CONTEXTS)-1


def assembly(address):
    # Five banks encode a 32-bit lexical address. Three check banks reject
    # recombinations of unrelated cells during the reverse pass.
    value = address | (crc32(address.to_bytes(4,"little"),85)<<32)
    return tuple(k*SIZE+((value>>(7*k)) & (SIZE-1)) for k in range(BANKS))


def positions(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length()-1
        mask ^= low


class Synapses:
    """1024 x 512 tied synapses. Four binary planes per presynaptic cell."""
    def __init__(self):
        self.rows = [(0,0,0,0)]*N
        self.touched = {}

    def reinforce(self, address, context):
        for cell in assembly(address):
            row = self.rows[cell]
            carry = 1<<context
            updated = []
            for plane in row:
                updated.append(plane ^ carry)
                carry &= plane
            if not carry:
                self.touched.setdefault((cell,context),self.level(cell,context))
                self.rows[cell] = tuple(updated)

    def level(self,cell,context):
        return sum(((p>>context)&1)<<k for k,p in enumerate(self.rows[cell]))

    def contexts(self,address):
        active = MASK
        cells = assembly(address)
        for i in cells:
            a,b,c,d = self.rows[i]
            active &= a|b|c|d
        return {j:min(self.level(i,j) for i in cells) for j in positions(active)}

    def decode(self,context):
        # Bound inverse work even in an overloaded context.
        banks = [[] for _ in range(BANKS)]
        bit = 1<<context
        for i,(a,b,c,d) in enumerate(self.rows):
            if (a|b|c|d)&bit:
                banks[i//SIZE].append(i)
        lanes = [sorted(bank,key=lambda i:-self.level(i,context))[:4] for bank in banks[:5]]
        for cells in product(*lanes):
            value = sum((i%SIZE)<<(7*k) for k,i in enumerate(cells)) & 0xffffffff
            check = assembly(value)
            if value and check[:5]==cells and all(check[k] in banks[k] for k in range(5,BANKS)):
                yield value

    def dump(self):
        return "".join(p.to_bytes(64,"little").hex() for row in self.rows for p in row)

    @classmethod
    def restore(cls,data):
        if type(data)!=str or len(data)!=N*4*128:
            raise ValueError("invalid synaptic context size")
        raw = bytes.fromhex(data)
        if len(raw)!=N*4*64:
            raise ValueError("truncated synaptic context")
        result = cls()
        result.rows = [tuple(int.from_bytes(raw[j:j+64],"little")
                             for j in range(i,i+256,64)) for i in range(0,len(raw),256)]
        return result


class ContextLanguage(LocalLanguage):
    def __init__(self):
        super().__init__()
        self.synapses = Synapses()

    def stage_extra(self):
        old = self.synapses.rows
        self.synapses.rows = old.copy()
        return old

    def rollback_extra(self,checkpoint):
        self.synapses.rows = checkpoint

    def _observe(self,focus,others):
        super()._observe(focus,others)
        if others:
            raw = b"".join(x.to_bytes(4,"little") for x in sorted(others))
            self.synapses.reinforce(focus,crc32(raw)%CONTEXTS)

    def learn(self,text):
        try:
            return super().learn(text)
        finally:
            changed = self.synapses.touched
            self._squared = sum((self.synapses.level(*ij)-v)**2 for ij,v in changed.items())
            changed.clear()

    def metered_learn(self,text):
        char,context = super().metered_learn(text)
        return char,hypot(context,sqrt(self._squared/32)/15)

    def familiar_span(self,address):
        return bool(self.synapses.contexts(address))

    def _expand(self,focus):
        pulse = self._pulse or Pulse()
        if not pulse.spread:
            return {}
        pulse.excite(focus,pulse.supply)
        best = {focus:1.}
        wave = best.copy()
        depth = 0
        decoded = {}
        while wave and depth<self.hops:
            following = {}
            for start,amp in wave.items():
                left = self.synapses.contexts(start)
                targets = set()
                for j in sorted(left,key=left.get,reverse=True)[:BANKS]:
                    if j not in decoded:
                        decoded[j] = tuple(self.synapses.decode(j))
                    targets.update(decoded[j])
                for dest in sorted(targets-{start}):
                    right = self.synapses.contexts(dest)
                    overlap = sum(sqrt(left[j]*right[j]) for j in left.keys() & right.keys())
                    support = overlap/sqrt((1+sum(left.values()))*(1+sum(right.values())))
                    gain = 1.
                    for idx in (start,dest):
                        if idx in self.contacts:
                            gain *= self.contacts[idx].gain
                    current = amp*min(.99,support*sqrt(gain))*pulse.supply
                    if current>best.get(dest,1e-8):
                        following[dest] = best[dest] = current
                        pulse.excite(dest,current)
                        pulse.flux += current
            depth += bool(following)
            wave = {i:following[i] for i in sorted(following,key=following.get,reverse=True)[:BANKS]}
        pulse.depth = max(pulse.depth,depth)
        del best[focus]
        return best


class Core85(Core83):
    language_type = ContextLanguage

    def dump_internal(self):
        return dict(version=85,base=super().dump_internal(),synapses=self.language.synapses.dump())

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==85:
            if (set(data)!={"version","base","synapses"} or type(data["base"])!=dict
                    or data["base"].get("version")!=83):
                raise ValueError("invalid V85 snapshot")
            weights = Synapses.restore(data["synapses"])
            super().restore_internal(data["base"])
            self.language.synapses = weights
            return
        super().restore_internal(data)
        for address,(bits,_) in self.language.traces.items():
            for j in positions(bits):
                self.language.synapses.reinforce(address,j)
        self.language.synapses.touched.clear()
