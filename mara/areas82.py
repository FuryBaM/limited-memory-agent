"""Three sparse populations with reciprocal, saturating Hebbian projections."""
from math import exp, isfinite, sqrt
from .language77 import key, spans
from .language80 import Pulse

BANKS, SIZE = 8, 128
N = BANKS * SIZE
PATHS = ("wm","mb","wb")


def code(index, salt):
    # Independent banks avoid routing a whole lexical address to the decoder.
    x = index ^ salt
    cells = []
    for i in range(BANKS):
        x = (1664525*x + 1013904223) & 0xffffffff
        cells.append(i*SIZE + (x >> 25))
    return tuple(cells)


def spikes(features, salt):
    result = {}
    for index, value in features.items():
        for cell in code(index,salt):
            result[cell] = max(result.get(cell,0.), value/32)
    return result


def merge(*signals):
    result = {}
    for signal, scale in signals:
        for i,x in signal.items():
            result[i] = max(result.get(i,0.), x*scale)
    return result


class Projection:
    """Sparse 4-bit weights, indexed in both directions."""
    def __init__(self):
        self.rows = {}
        self.cols = {}

    def put(self, i, j, v):
        self.rows.setdefault(i,{})[j] = v
        self.cols.setdefault(j,{})[i] = v

    def transmit(self, activity, reverse=False):
        inputs = self.cols if reverse else self.rows
        votes = {}
        for i, x in activity.items():
            bank = i//SIZE
            for j, weight in inputs.get(i,{}).items():
                row = votes.setdefault(j,[0.]*BANKS)
                row[bank] = max(row[bank], x*2*weight/(1+weight))
        # Coincidence across independent banks rejects isolated collisions.
        return {j:min(row) for j,row in votes.items() if all(row)}

    def dump(self):
        return [[i,j,v] for i,row in self.rows.items() for j,v in row.items()]

    def restore(self, edges):
        if type(edges)!=list or len(edges)>N*N:
            raise ValueError("invalid projection")
        for edge in edges:
            if (type(edge)!=list or len(edge)!=3 or any(type(x)!=int for x in edge)
                    or not 0<=edge[0]<N or not 0<=edge[1]<N or not 1<=edge[2]<=15
                    or edge[1] in self.rows.get(edge[0],{})):
                raise ValueError("invalid synapse")
            self.put(*edge)


class Areas:
    def __init__(self):
        self.links = {k:Projection() for k in PATHS}
        self.state = {k:{} for k in "wmb"}
        self.source = "idle"
        self.disabled = set()

    def connect(self, language, text, available, scale):
        """Joint external observation. Hold out each target from its own context."""
        words = spans(text)[-12:]
        increments = {}
        pairs = []
        for i, word in enumerate(words):
            # The acoustic population is clamped by external symbols only here.
            b = code(key(word), 711)
            pairs.append((tuple(j+1 for j in b), word))
            neighbors = words[max(0,i-3):i]+words[i+1:i+4]
            f = language.features(neighbors, False)
            strongest = max(f.values(), default=0.)
            for index, value in f.items():
                if value != strongest:
                    continue
                w, m = code(index,391), code(index,521)
                for name,left,right in (("wm",w,m),("mb",m,b),("wb",w,b)):
                    for a in left:
                        for dest in right:
                            k = (name,a,dest)
                            increments[k] = increments.get(k,0)+1
        changes = []
        squared = 0
        for (name,i,j), inc in increments.items():
            matrix = self.links[name]
            old = matrix.rows.get(i,{}).get(j,0)
            new = min(15,old+inc)
            squared += (new-old)**2
            changes.append((matrix,i,j,new))
        dw = sqrt(squared/32)/15
        if scale*dw>available or available<=0:
            return [],0.
        for matrix,i,j,new in changes:
            matrix.put(i,j,new)
        return pairs,dw

    def step(self, state, supply):
        new = {k:{} for k in state}
        for path,projection in self.links.items():
            if path in self.disabled:
                continue
            a,b = path
            for src,dst,rev in ((a,b,False),(b,a,True)):
                incoming = projection.transmit(state[src],rev)
                new[dst] = merge((new[dst],1.),(incoming,.4*supply))
        return new

    def compete(self, state):
        return state

    def excite(self, language, text, energy, spread=True):
        words = spans(text)[-12:]
        pulse = Pulse(supply=min(1.,1.05*energy/(.05+energy)), spread=spread)
        surface = language.features(language.groups(words),False)
        language._pulse = pulse
        try:
            context = language.features(words,True)
        finally:
            language._pulse = None
        drives = dict(w=spikes(surface,391),m=spikes(context,521),b={})
        state = {k:merge((drives[k],1.),(self.state[k],.02)) for k in drives}
        state["b"] = {}
        # Sensory adaptation. A currently heard sound competes less strongly
        # for production, even after learning the question on a previous turn.
        heard = {j for word in words for j in code(key(word),711)}
        # Contractive feedback, with clamped external drive during this event.
        while True:
            wave = self.step(self.compete(state),pulse.supply)
            wave["b"] = {i:x/(1+SIZE*(i in heard)) for i,x in wave["b"].items()}
            updated = {k:merge((state[k],1.),(wave[k],1.)) for k in state}
            difference = sum(x-state[k].get(i,0.) for k in state for i,x in updated[k].items())
            state = updated
            if difference<1e-6:
                break
        state = self.compete(state)
        self.state, self.source = state, "external"
        cue, margins = [], []
        for bank in range(BANKS):
            ranked = sorted(((x,i) for i,x in state["b"].items() if i//SIZE==bank),reverse=True)
            if not ranked:
                return (), 0.
            top,cell = ranked[0]
            second = ranked[1][0] if len(ranked)>1 else 0.
            cue.append(cell+1)
            margins.append((top-second)/(.05+top))
        return tuple(cue),sum(margins)/BANKS

    def echo(self, cells):
        self.state["b"] = {i-1:1. for i in cells}
        reflected = self.step(self.state,1.)
        self.state = {k:merge((self.state[k],.2),(reflected[k],1.)) for k in self.state}
        self.source = "self"

    def rest(self, seconds, energy):
        keep = exp(-seconds)
        wave = self.step(self.state,energy)
        self.state = {k:{i:x for i,x in merge((self.state[k],keep),(wave[k],seconds*keep)).items()
                         if x>1e-8} for k in self.state}
        self.source = "idle"

    def dump(self):
        return dict(links={k:p.dump() for k,p in self.links.items()},source=self.source,
                    state={k:[[i,x] for i,x in v.items()] for k,v in self.state.items()})

    @classmethod
    def restore(cls,data):
        if (type(data)!=dict or set(data)!={"links","state","source"}
                or type(data["links"])!=dict or set(data["links"])!=set(PATHS)
                or type(data["state"])!=dict or set(data["state"])!=set("wmb")
                or data["source"] not in ("external","self","idle")):
            raise ValueError("invalid interarea state")
        self = cls()
        self.source = data["source"]
        for k,p in self.links.items():
            p.restore(data["links"][k])
        for k,rows in data["state"].items():
            if type(rows)!=list or len(rows)>N:
                raise ValueError("invalid activity")
            for row in rows:
                if (type(row)!=list or len(row)!=2 or type(row[0])!=int or not 0<=row[0]<N
                        or row[0] in self.state[k] or type(row[1]) not in (float,int)
                        or not 0<=row[1]<=1 or not isfinite(row[1])):
                    raise ValueError("invalid neuron")
                self.state[k][row[0]]=row[1]
        return self
