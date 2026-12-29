"""V74. Live competition entropy is consumed immediately, never checkpointed."""
import ctypes as C
from dataclasses import asdict, dataclass
from random import Random

from .dialogue64 import entropy_words, stream_seed
from .dialogue73 import Chunks73, Core73


@dataclass
class RankSource:
    mode: str = "seeded"
    stream: int = 0
    hardware: int = 0
    fallback: int = 0

    def __post_init__(self):
        if (self.mode not in ("seeded","live","off")
                or any(type(x)!=int or not 0<=x<2**63
                       for x in (self.stream,self.hardware,self.fallback))):
            raise ValueError("invalid competition source")

    def draw(self,seed,index,level):
        if self.mode=="off":
            return (C.c_float*8)()
        if self.mode=="live":
            word,count = entropy_words(1)
            self.hardware += count
            self.fallback += 1-count
        else:
            word = Random(stream_seed(seed,f"rank74/{self.stream}/{index}")).randbytes(8)
        return (C.c_float*8)(*(.14*level*(x/127.5-1) for x in word))


class Chunks74(Chunks73):
    def _rank_drive(self,noise):
        return self.rank.draw(self.meta_seed,self.regulator.samples,noise)


class Core74(Core73):
    bank_type = Chunks74

    def __init__(self,*args,rank_mode="seeded",stream=0,**kwargs):
        self.rank = RankSource(rank_mode,stream)
        super().__init__(*args,**kwargs)
        if not self.memory.room(1,optional=True):
            raise ValueError("no room for competition source")
        self.memory.context_slots += 1
        self.memory.check()

    def _make_bank(self):
        b = super()._make_bank()
        b.rank = self.rank
        return b

    def set_rank(self,mode,stream=0):
        source = RankSource(mode,stream,self.rank.hardware,self.rank.fallback)
        self.rank = source
        for bank in self.banks.values():
            bank.rank = source

    def dump_internal(self):
        return dict(version=74,base=super().dump_internal(),rank=asdict(self.rank))

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==74:
            if (set(data)!={"version","base","rank"} or type(data["base"])!=dict
                    or data["base"].get("version")!=73 or type(data["rank"])!=dict
                    or data["rank"].keys()!=asdict(RankSource()).keys()):
                raise ValueError("invalid V74 snapshot")
            self.rank = RankSource(**data["rank"])
            data = data["base"]
        super().restore_internal(data)
