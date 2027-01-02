"""Independent recurrent motor weights. Production accepts sparse numeric cues only."""
import ctypes as C
from math import exp, isfinite
from zlib import crc32

from .language76 import CAP, validate
from .language77 import BYTES, native
from .language78 import displacement

WIDTH = 8
LIMIT = 32


def pattern(text):
    """Unordered subword sketch. The sound of a candidate is not a motor target."""
    padded = "^" + " ".join(text.casefold().split()) + "$"
    grams = {padded[i:i+3].encode() for i in range(len(padded)-2)}
    if not grams:
        return ()
    # Pair opposite extrema. A common suffix alone should rarely turn on
    # a majority of the competing motor sequence's inputs.
    keys = []
    for i in range(WIDTH):
        projection = [crc32(g, (i+1)*2654435761 & 0xffffffff) for g in grams]
        keys.append(crc32(max(projection).to_bytes(4, "little"), min(projection)) or 1)
    return tuple(keys)


class Broca:
    def __init__(self):
        self.weights = (C.c_uint8*BYTES)()
        self.alphabet = ""
        self.gain = [1.]*32
        self.echo = ()
        self.strength = 0.
        self.recent = ()

    def learn(self, pairs, available, scale):
        """Supervision is provided by the external sensory channel only."""
        if available <= 0 or not pairs:
            return 0.
        codes = {c:i+2 for i,c in enumerate(self.alphabet)}
        updated = type(self.weights).from_buffer_copy(self.weights)
        for cue, symbols in pairs:
            if not cue or not 1 <= len(symbols) <= LIMIT:
                continue
            for c in symbols:
                if len(codes)<CAP:
                    codes.setdefault(c,len(codes)+2)
            if not all(c in codes for c in symbols):
                continue
            ids = (C.c_uint8*len(symbols))(*(codes[c] for c in symbols))
            # Lane zero records unconditional terminal support. The native
            # decoder discounts frequent paths by sqrt(1 + prior).
            keys = (C.c_uint32*(WIDTH+1))(0,*cue)
            result = native()(updated,BYTES,keys,None,WIDTH+1,
                              len(codes)+2,ids,len(ids),None,None)
            if result:
                raise ValueError("invalid motor update")
        delta = displacement(bytes(self.weights),updated)
        if scale*delta > available:
            return 0.
        self.weights, self.alphabet = updated, "".join(codes)
        return delta

    def response(self, cue):
        """External outcome weights and the efference copy modulate excitability."""
        if not cue:
            return 0.
        return sum(self.gain[i%32] for i in cue)/len(cue)/(1+self.strength*sum(i in self.echo for i in cue)/len(cue))

    def plan(self, cue):
        """Read-only motor decoding without an external emission."""
        if not cue or not self.alphabet:
            return ""
        if (type(cue)!=tuple or len(cue)!=WIDTH or
                not all(type(i)==int and 0<i<2**32 for i in cue)):
            raise ValueError("expected a numeric motor pattern")
        out, scores = (C.c_uint8*(8*LIMIT))(), (C.c_double*8)()
        strength = (C.c_float*WIDTH)(*(self.gain[i%32] for i in cue))
        n = native()(self.weights,BYTES,(C.c_uint32*WIDTH)(*cue),strength,WIDTH,
                     len(self.alphabet)+2,None,0,out,scores)
        if n<0:
            raise ValueError("invalid motor read")
        if not n or (n>1 and scores[0]<=scores[1]) or scores[0]<sum(strength)*.5:
            return ""
        # The native beam generates symbol IDs from cue and preceding IDs.
        return "".join(self.alphabet[i-2] for i in out[:LIMIT] if i)

    def render(self, cue, credits):
        if credits <= 0:
            return ""
        if cue and isinstance(cue[0],tuple):
            words = []
            for signal in cue:
                word = self.plan(signal)
                price = len(word)+bool(words)
                if not word or price>credits:
                    break
                words.append(word)
                credits -= price
            return " ".join(words)
        plan = self.plan(cue)
        # Release only complete words. No credit is spent on unvoiced symbols.
        if len(plan)>credits:
            plan = plan[:credits+1].rpartition(" ")[0]
        return plan.strip()

    def hear_self(self, motor, auditory):
        self.recent = motor
        self.echo = auditory
        self.strength = 1.

    def fade(self, seconds):
        self.strength *= exp(-seconds/5.)

    def settle(self, delta):
        before = self.recent
        self.recent = ()
        for i in {x%32 for x in before}:
            self.gain[i] = min(2.,max(.25,self.gain[i]+.2*delta))

    def dump(self):
        return dict(alphabet=self.alphabet, weights=bytes(self.weights).hex(),
                    gain=self.gain.copy(), echo=list(self.echo), strength=self.strength)

    @classmethod
    def restore(cls, data):
        if type(data)!=dict or set(data)!={"alphabet","weights","gain","echo","strength"}:
            raise ValueError("invalid Broca snapshot")
        abc, raw, gain, echo = (data[k] for k in ("alphabet","weights","gain","echo"))
        validate(abc)
        if (len(set(abc))!=len(abc) or len(abc)>CAP or type(raw)!=str or len(raw)!=BYTES*2
                or type(gain)!=list or len(gain)!=32
                or any(type(x) not in (float,int) or not .25<=x<=2 or not isfinite(x) for x in gain)
                or type(data["strength"]) not in (float,int) or not 0<=data["strength"]<=1
                or type(echo)!=list or len(echo) not in (0,WIDTH)
                or any(type(i)!=int or not 0<i<2**32 for i in echo)):
            raise ValueError("invalid motor state")
        layer = cls()
        layer.weights = type(layer.weights).from_buffer_copy(bytes.fromhex(raw))
        layer.strength = data["strength"]
        layer.alphabet, layer.gain, layer.echo = abc, gain.copy(), tuple(echo)
        return layer
