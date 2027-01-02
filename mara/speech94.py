"""Numeric continuation weights shared by the speech planner and resting loop."""
from math import dist
from zlib import crc32
from .sequence import normalize
from .areas82 import code
from .language77 import key
from .replay92 import Bank
from .replay93 import confirm, influence

ROWS = 16
WIDTH = 8
START = 0


def signal(address):
    return tuple(j+1 for j in code(address,941))


def tokens(text):
    return text.split()[-12:]


def contexts(ids):
    if not ids:
        return (START,)
    last = ids[-1]
    if len(ids)==1:
        return (last,)
    pair = crc32(last.to_bytes(4,"little"),ids[-2])
    return (2**32+pair,last)


def sketch(ids):
    # Sparse binary projection of earlier words, independent of their roles.
    bits = 0
    for address in ids[-12:-2]:
        bits |= (1<<(address%256)) | (1<<(256+(address>>16)%256))
    return bits


class Speech:
    def __init__(self,seed):
        self.seed = seed
        self.banks = [Bank(1+(seed*31+i)%(2**64-1)) for i in range(ROWS//2)]
        self.rows = {}
        self.wide = True
        self.context = [[0]*WIDTH for _ in range(ROWS)]
        self.clock = 0
        self.cost = 0.
        self.enabled = True

    def _erase(self,x):
        # Clear both directions and V63 evidence before reusing a context.
        self.context[x] = [0]*WIDTH
        src = x%4
        for bank in self.banks[x//4*2:x//4*2+2]:
            for dest in range(4,8):
                for j in (src*8+dest,dest*8+src):
                    bank.links.edges[j//2] &= 15 if j%2 else 240
                    bank.evidence.stable[j] = bank.evidence.pending[j] = 0

    def learn(self,words,energy,depth,available,scale,previous=""):
        ids = [key(w) for w in words]
        magnitude = 0.
        gain = energy*(1-depth)
        if not ids or gain<=0 or available<=0:
            return 0.
        for i,dest in enumerate(ids+[0]):
            keys = contexts(ids[:i])
            if i==0 and previous:
                keys += (2**33+key(previous),)
            for ctx in keys:
                victim = None
                if ctx not in self.rows and len(self.rows)>=ROWS:
                    victim = min((k for k in self.rows if k!=START),
                                 key=lambda k:max(self.rows[k][2]))
                x,targets,row,trace,last = self.rows.get(ctx,
                    (len(self.rows),[],[1/WIDTH]*WIDTH,[0.]*WIDTH,None))
                if dest not in targets:
                    if len(targets)==WIDTH:
                        continue
                    targets = targets+[dest]
                j = targets.index(dest)
                updated = [v+.48*gain*((k==j)-v) for k,v in enumerate(row)]
                dw = dist(row,updated)
                if scale*(magnitude+dw)>available:
                    return magnitude
                if victim is not None:
                    x = self.rows.pop(victim)[0]
                    self._erase(x)
                magnitude += dw
                self.context[x][j] |= sketch(ids[:i])
                confirm(trace,last,j,"slow")
                self.banks[2*(x//4)+j//4].pair(x%4,j%4,gain)
                self.rows[ctx] = (x,targets,updated,trace,j)
        return magnitude

    def plan(self,ids,utterance=""):
        ids = list(ids)
        result = []
        confidence = 1.
        used = set()
        for _ in range(8):
            options = contexts(ids)
            if not result and utterance:
                # A complete previous utterance can cue the following turn.
                options = (2**33+key(normalize(utterance)),)+options
            ctx = next((k for k in options if k in self.rows),None)
            if ctx is None or ctx in used:
                break
            used.add(ctx)
            x,targets,weights,_,_ = self.rows[ctx]
            bits = sketch(ids)
            if self.wide and bits:
                weights = [w*(1+2*(bits & mask).bit_count()/(bits | mask).bit_count())
                           for w,mask in zip(weights,self.context[x])]
            winner = max(range(len(targets)),key=weights.__getitem__)
            best,runner = sorted(weights,reverse=True)[:2]
            address = targets[winner]
            if best<=runner or not address:
                break
            confidence = min(confidence,(best-runner)/best)
            result.append(signal(address))
            ids.append(address)
        return tuple(result),confidence

    def sleep(self,depths,energy,scale):
        spent = 0.
        for depth in depths:
            x = self.clock%ROWS
            self.banks[self.clock%len(self.banks)].age(depth)
            self.clock += 1
            if not self.enabled or x>=len(self.rows):
                continue
            _,_,row,trace,_ = next(v for v in self.rows.values() if v[0]==x)
            i = 2*(x//4)
            raw = self.banks[i].read(x%4)+self.banks[i+1].read(x%4)
            support = influence(raw,trace,"slow")
            a = .25*depth*max(0.,energy-spent)
            denom = 1+a*sum(support)
            updated = [(p+a*s)/denom for p,s in zip(row,support)]
            price = scale*dist(row,updated)
            if spent+price<=energy:
                spent += price
                row[:] = updated
        self.cost += spent
        return spent

    def dump(self):
        return dict(clock=self.clock,cost=self.cost,enabled=self.enabled,wide=self.wide,
                    context=[r.copy() for r in self.context],
                    rows=[[k,x,a.copy(),b.copy(),c.copy(),j] for k,(x,a,b,c,j) in self.rows.items()],
                    banks=[[b.links.state(),b.evidence.state()] for b in self.banks])

    @classmethod
    def restore(cls,data,seed):
        s = cls(seed)
        if (type(data)!=dict or data.keys()!=s.dump().keys()
                or type(data["enabled"])!=bool or type(data["clock"])!=int or data["clock"]<0
                or type(data["cost"]) not in (float,int) or not 0<=data["cost"]<float("inf")
                or type(data["rows"])!=list or len(data["rows"])>ROWS
                or type(data["banks"])!=list or len(data["banks"])!=len(s.banks)):
            raise ValueError("invalid speech state")
        masks = data["context"]
        if (type(data["wide"])!=bool or type(masks)!=list or len(masks)!=ROWS
                or any(type(r)!=list or len(r)!=WIDTH or
                       any(type(v)!=int or not 0<=v<2**512 for v in r) for r in masks)):
            raise ValueError("invalid speech context")
        s.wide = data["wide"]
        s.context = [r.copy() for r in masks]
        for item in data["rows"]:
            if type(item)!=list or len(item)!=6:
                raise ValueError("invalid speech row")
            k,x,a,b,c,j = item
            if (type(k)!=int or not 0<=k<3*2**32 or k in s.rows
                    or type(x)!=int or type(a)!=list or not 1<=len(a)<=WIDTH
                    or any(type(v)!=int or not 0<=v<2**32 for v in a) or len(set(a))!=len(a)
                    or type(j)!=int or not 0<=j<len(a)
                    or any(type(r)!=list or len(r)!=WIDTH for r in (b,c))
                    or any(type(v) not in (float,int) or not 0<=v<=1 for v in b+c)
                    or abs(sum(b)-1)>1e-6 or sum(c)>1.000001):
                raise ValueError("invalid speech weights")
            s.rows[k] = (x,a.copy(),b.copy(),c.copy(),j)
        if sorted(r[0] for r in s.rows.values())!=list(range(len(s.rows))):
            raise ValueError("invalid speech indices")
        for bank,pair in zip(s.banks,data["banks"]):
            if type(pair)!=list or len(pair)!=2:
                raise ValueError("invalid speech bank")
            bank.links.restore(pair[0])
            bank.evidence.restore(pair[1],bank.links)
        s.clock,s.cost,s.enabled = data["clock"],data["cost"],data["enabled"]
        return s
