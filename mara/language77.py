"""Online masked span learning. No facts, role labels or lexeme strings are stored."""
import ctypes as C
from functools import lru_cache
from math import sqrt
import re
from zlib import crc32

from .language76 import Language, PARAMETERS, validate
from .tensor_backend import library

CHUNKS = 28125
BYTES = 16*CHUNKS
TOTAL = PARAMETERS+32*CHUNKS
TRACES = 16
WORD = re.compile(r"[^\W_]+")


@lru_cache
def native():
    fn = library().mara_language77
    byte = C.POINTER(C.c_uint8)
    fn.argtypes = [byte,C.c_int,C.POINTER(C.c_uint32),C.POINTER(C.c_float),C.c_int,
                   C.c_int,byte,C.c_int,byte,C.POINTER(C.c_double)]
    fn.restype = C.c_int
    return fn


def key(s):
    return crc32(s.casefold().encode()) or 1


def pair(a,b):
    return crc32(min(a,b).to_bytes(4,"little")+max(a,b).to_bytes(4,"little"),77) or 1


def parts(word):
    # Decreasing overlap with shorter prefixes, independent of language.
    word = word.casefold()
    return {key(word[:n]):(n/len(word))**3 for n in range(max(2,len(word)-4),len(word)+1)} | {key(word):1.}


def spans(text):
    return [m.group() for m in WORD.finditer(text) if len(m.group())<=32]


class AssociativeLanguage(Language):
    trace_capacity = TRACES

    def __init__(self):
        super().__init__()
        self.context = (C.c_uint8*BYTES)()
        self.traces = {}

    def _observe(self,focus,others):
        # A bit denotes an unordered context in which the missing span occurred.
        if not others:
            return
        if focus not in self.traces and len(self.traces)>=self.trace_capacity:
            victim = min(self.traces,key=lambda x:self.traces[x][1])
            del self.traces[victim]
        bits,heat = self.traces.get(focus,(0,0))
        context = b"".join(x.to_bytes(4,"little") for x in sorted(others))
        bit = 1 << (crc32(context)%512)
        self.traces[focus] = (bits|bit,min(65535,heat+1))

    def _expand(self,focus):
        bits = self.traces.get(focus,(0,0))[0]
        for other,(mask,_) in self.traces.items():
            hits = (bits&mask).bit_count()
            if other!=focus and hits:
                yield other,hits/sqrt((1+bits.bit_count())*(1+mask.bit_count()))

    def features(self,words,bridge=False):
        features = {}
        full = [key(w) for w in words]
        for i,w in enumerate(words):
            cues = parts(w)
            alternatives = {full[i]:1.}
            if bridge:
                alternatives.update(self._expand(full[i]))
            for a,v in cues.items():
                features[a] = max(features.get(a,0.),v)
            for j,other in enumerate(words):
                if i==j:
                    continue
                for a,v in alternatives.items():
                    for b,u in parts(other).items():
                        address = pair(a,b)
                        features[address] = max(features.get(address,0.),32*v*u)
        return dict(sorted(features.items(),key=lambda p:-p[1])[:511])

    def observe_spans(self,words):
        pass

    def learn(self,text):
        stats = super().learn(text)
        codes = {c:i+2 for i,c in enumerate(self.alphabet)}
        words = spans(text)
        for i,w in enumerate(words):
            if any(c not in codes for c in w):
                continue
            neighbors = words[max(0,i-3):i]+words[i+1:i+4]
            self._observe(key(w),[key(x) for x in neighbors])
            keys = [0,*self.features(neighbors)]
            ids = (C.c_uint8*len(w))(*(codes[c] for c in w))
            result = native()(self.context,BYTES,(C.c_uint32*len(keys))(*keys),None,
                              len(keys),len(codes)+2,ids,len(w),None,None)
            if result:
                raise ValueError("invalid masked character update")
        self.observe_spans(words)
        return stats

    def candidates(self,text,bridge=True):
        validate(text)
        words = spans(text)[-12:]
        cues = self.features(words,bridge)
        if not cues:
            return []
        out = (C.c_uint8*256)()
        scores = (C.c_double*8)()
        n = len(cues)
        count = native()(self.context,BYTES,(C.c_uint32*n)(*cues),(C.c_float*n)(*cues.values()),
                         n,len(self.alphabet)+2,None,0,out,scores)
        if count<0:
            raise ValueError("invalid masked character read")
        present = {w.casefold() for w in words}
        ranking = []
        for i in range(count):
            value = "".join(self.alphabet[j-2] for j in out[i*32:(i+1)*32] if j)
            if value.casefold() not in present:
                ranking.append((value,scores[i]))
        return ranking

    def recall(self,text,bridge=True):
        ranked = self.candidates(text,bridge)
        if not ranked:
            return "",0.
        word,s = ranked[0]
        second = ranked[1][1] if len(ranked)>1 else 0.
        return (word,(s-second)/(1+s)) if s>second else ("",0.)

    def nonzero(self):
        return super().nonzero()+sum(bool(x&15)+bool(x>>4) for x in self.context)

    def extra(self):
        return dict(context=bytes(self.context).hex(),traces=[[k,*v] for k,v in self.traces.items()])

    def restore_extra(self,data):
        if (type(data)!=dict or set(data)!={"context","traces"} or type(data["context"])!=str
                or len(data["context"])!=BYTES*2 or type(data["traces"])!=list
                or len(data["traces"])>self.trace_capacity):
            raise ValueError("invalid V77 context")
        raw = bytes.fromhex(data["context"])
        if len(raw)!=BYTES:
            raise ValueError("truncated V77 weights")
        rows = {}
        for item in data["traces"]:
            if (type(item)!=list or len(item)!=3 or any(type(i)!=int for i in item)
                    or not 0<item[0]<2**32 or item[0] in rows or not 0<item[1]<2**512
                    or not 0<item[2]<65536):
                raise ValueError("invalid V77 trace")
            rows[item[0]] = tuple(item[1:])
        self.traces = rows
        self.context = (C.c_uint8*BYTES).from_buffer_copy(raw)
