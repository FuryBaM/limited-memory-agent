"""Local competition on reciprocal V82 pathways. One packed row per cell."""
from math import exp, hypot, sqrt
from .areas82 import Areas, N, code, key, spans, spikes
from .dialogue82 import Core82, CoupledField

WIDTH = 32
KEEP = 8
COUNT = 3*N
STRIDE = WIDTH//2


class Assemblies(Areas):
    def __init__(self):
        super().__init__()
        self.rows = bytearray(COUNT*STRIDE)
        self.load = [0.]*COUNT
        self.phase = 0

    def weight(self, i, j):
        return (self.rows[i*STRIDE+(j%WIDTH)//2] >> (4*(j%2))) & 15

    def compete(self, state):
        # Rank within one neighbourhood. Recurrent output cannot exceed input.
        out = {}
        for name, values in state.items():
            offset = "wmb".index(name)*N
            targets = [p.rows if k[0]==name else p.cols
                       for k,p in self.links.items() if name in k and k not in self.disabled]
            pools = {}
            for i in values:
                pools.setdefault(i//WIDTH,[]).append(i)
            winners = out[name] = {}
            for pool in pools.values():
                def score(i):
                    row = offset+i
                    support = sum(self.weight(row,j)*values[j] for j in pool if i!=j)
                    # Connected cells can sustain activity through existing synapses.
                    strength = sum(sum(m.get(i,{}).values()) for m in targets)
                    reach = 1/WIDTH + strength/(8+strength)
                    return values[i]*reach*(1+support/(15+support))/(1+self.load[row])
                for i in sorted(pool,key=lambda i:(score(i),-i),reverse=True)[:KEEP]:
                    winners[i] = values[i]
        return out

    def plasticity(self, language, text, available, scale):
        # Reconstruct sensory drive without any residual activity or motor echo.
        words = spans(text)[-12:]
        features = language.features(language.groups(words),False)
        external = self.compete(dict(w=spikes(features,391),m=spikes(features,521),
                                     b={i:1. for w in words for i in code(key(w),711)}))
        delta = {}
        active = {}
        for k,v in external.items():
            offset = "wmb".index(k)*N
            for i,x in v.items():
                row = offset+i
                active[row] = x
                for j,y in v.items():
                    if i!=j and i//WIDTH==j//WIDTH:
                        delta[row,j%WIDTH] = round(2*min(x,y))
        # Stagger turnover across rows. A dormant synapse loses one level
        # every 16 accepted observations. A repeated pair can offset the loss.
        for row in range(self.phase,COUNT,16):
            for j in range(WIDTH):
                if self.weight(row,j):
                    delta[row,j] = delta.get((row,j),0)-1
        changes = []
        squared = 0
        for (i,j),d in delta.items():
            old = self.weight(i,j)
            new = min(15,max(0,old+d))
            if old!=new:
                changes.append((i*STRIDE+j//2,4*(j%2),new))
                squared += (new-old)**2
        dw = sqrt(squared/WIDTH)/15
        if available<=0 or scale*dw>available:
            return 0.
        for pos,shift,new in changes:
            self.rows[pos] = (self.rows[pos] & ~(15<<shift)) | (new<<shift)
        self.phase = (self.phase+1)%16
        self.load = [.875*x+.125*active.get(i,0.) for i,x in enumerate(self.load)]
        return dw

    def connect(self,language,text,available,scale):
        pairs,dw = super().connect(language,text,available,scale)
        if not pairs:
            return pairs,dw
        extra = self.plasticity(language,text,available-scale*dw,scale)
        return pairs,hypot(dw,extra)

    def echo(self,cells):
        super().echo(cells)
        self.state = self.compete(self.state)

    def rest(self,seconds,energy):
        super().rest(seconds,energy)
        self.state = self.compete(self.state)
        factor = exp(-seconds/60.)
        self.load = [x*factor for x in self.load]

    def local(self):
        return dict(rows=self.rows.hex(),load=self.load.copy(),phase=self.phase)

    def restore_local(self,data):
        if (type(data)!=dict or set(data)!={"rows","load","phase"}
                or type(data["phase"])!=int or not 0<=data["phase"]<16
                or type(data["rows"])!=str or len(data["rows"])!=2*COUNT*STRIDE
                or type(data["load"])!=list or len(data["load"])!=COUNT
                or any(type(x) not in (float,int) or not 0<=x<=1 for x in data["load"])):
            raise ValueError("invalid local state")
        rows = bytearray.fromhex(data["rows"])
        if len(rows)!=COUNT*STRIDE or any(
                rows[i*STRIDE+i%WIDTH//2] & (15<<(4*(i%2))) for i in range(COUNT)):
            raise ValueError("invalid local weights")
        self.rows,self.load,self.phase = rows,data["load"].copy(),data["phase"]


class SparseField(CoupledField):
    def competition(self):
        contest = super().competition()
        contest.motor_source = "broca83"
        return contest


class Core83(Core82):
    event_type = SparseField

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.areas = Assemblies()

    def dump_internal(self):
        return dict(version=83,base=super().dump_internal(),local=self.areas.local())

    def restore_internal(self,data):
        layer = Assemblies()
        if isinstance(data,dict) and data.get("version")==83:
            if (set(data)!={"version","base","local"} or type(data["base"])!=dict
                    or data["base"].get("version")!=82):
                raise ValueError("invalid V83 snapshot")
            layer.restore_local(data["local"])
            data = data["base"]
        super().restore_internal(data)
        layer.links,layer.source = self.areas.links,self.areas.source
        layer.state = layer.compete(self.areas.state)
        self.areas = layer
