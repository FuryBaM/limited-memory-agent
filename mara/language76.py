"""Bounded online character model. The alphabet is discovered in arrival order."""
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache

from .tensor_backend import library

CHUNKS = 3125
PARAMETERS = CHUNKS*32
BYTES = PARAMETERS//2
CAP = 158  # remaining lanes are end of utterance and unknown
BOS = 160


@lru_cache
def native():
    fn = library().mara_language76
    fn.argtypes = [C.POINTER(C.c_uint8),C.c_int,C.POINTER(C.c_uint32),C.c_int,
                   C.POINTER(C.c_uint8),C.c_int,C.c_int,C.c_int,C.POINTER(C.c_double)]
    fn.restype = C.c_int
    return fn


@dataclass(frozen=True)
class Score:
    steps: int
    hits: int
    bits: float
    confidence: float

    @property
    def accuracy(self):
        return self.hits/max(1,self.steps)


def validate(text):
    if type(text)!=str or len(text)>65535 or any(0xd800<=ord(c)<=0xdfff for c in text):
        raise ValueError("expected at most 65535 Unicode scalar values")


class Language:
    def __init__(self):
        self.weights = (C.c_uint8*BYTES)()
        self.alphabet = ""

    def _run(self,prefix,text,mode,limit=0,end=True):
        validate(prefix)
        validate(text)
        codes = {c:i+2 for i,c in enumerate(self.alphabet)}
        alphabet = len(codes)+2
        context = ([BOS]+[codes.get(c,1) for c in prefix[-32:]])[-32:]
        history = (C.c_uint32*len(context))(*context)
        if mode==2:
            if type(limit)!=int or not 1<=limit<=256:
                raise ValueError("expected a generation limit in 1..256")
            ids = (C.c_uint8*limit)()
        else:
            labels = []
            for c in text:
                if mode==1 and len(codes)<CAP and c not in codes:
                    codes[c] = len(codes)+2
                labels.append(codes.get(c,1))
            if end:
                labels.append(0)
            if not labels:
                raise ValueError("empty target")
            ids = (C.c_uint8*len(labels))(*labels)
        stats = (C.c_double*4)()
        if native()(self.weights,BYTES,history,len(context),ids,len(ids),mode,alphabet,stats):
            raise ValueError("invalid character operation")
        if mode==1:
            self.alphabet = "".join(codes)
        n = int(stats[0])
        score = Score(n,int(stats[1]),stats[2],stats[3]/max(1,n))
        if mode==2:
            return "".join(self.alphabet[i-2] for i in ids[:n]),score.confidence
        return score

    def learn(self,text):
        """Predict each code point and the boundary before updating."""
        return self._run("",text,1)

    def score(self,text,prefix="",end=False):
        return self._run(prefix,text,0,end=end)

    def complete(self,prefix,limit=64):
        return self._run(prefix,"",2,limit)

    def nonzero(self):
        return sum(int(bool(x&15))+int(bool(x>>4)) for x in self.weights)

    def dump(self):
        return dict(alphabet=self.alphabet,packed=bytes(self.weights).hex())

    @classmethod
    def restore(cls,data):
        if type(data)!=dict or set(data)!={"alphabet","packed"}:
            raise ValueError("invalid character layer")
        alphabet,packed = data["alphabet"],data["packed"]
        validate(alphabet)
        if (len(alphabet)>CAP or len(set(alphabet))!=len(alphabet)
                or type(packed)!=str or len(packed)!=BYTES*2):
            raise ValueError("invalid character state")
        raw = bytes.fromhex(packed)
        if len(raw)!=BYTES:
            raise ValueError("truncated weights")
        result = cls()
        result.alphabet = alphabet
        result.weights = (C.c_uint8*BYTES).from_buffer_copy(raw)
        return result
