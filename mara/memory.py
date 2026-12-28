"""One budget for protected priors, learned projections and speaker records."""
from dataclasses import dataclass, replace
from heapq import nsmallest
from dual_v9 import Cell as LegacyCell
from .slots import columnar, Columns, Rows

Cell = columnar(LegacyCell)
from .field import Trace

# Ordinary observations with support, never commands or patterns over raw text.
# V10–21 reserved four logical records for speech. Preserve the accounting
# for old snapshots even though actual constructions now have their own cap.
SPEECH_RESERVE = 4
SEEDS = {
    ('intent','request'):(.95,.02), ('intent','normal'):(.9,.02),
    ('tone','respectful'):(.9,.01), ('intent','respectful'):(.9,.02),
    ('pressure',1):(.05,.97), ('pressure','debt'):(.04,.98),
    ('pressure','guilt'):(.04,.98), ('pressure','duty'):(.04,.98),
    ('pressure','coercion'):(.02,.99), ('contradiction',1):(.03,.97),
    ('coercion',1):(.02,.99), ('intent','coercion'):(.02,.99),
    ('intent','pressure'):(.05,.97),
}


@dataclass(slots=True)
class Speaker:
    trust: float = .9
    contact: float | None = None
    channel_only: bool = False
    echo: str | None = None
    last_signal: tuple | None = None
    last_risk: float = 0.
    locked: bool = False
    cold: bool = False
    streak: int = 0
    harm: float = 0.
    benefit: float = .5
    fast_error: float = 0.
    archive_error: float = 0.
    surprise: float = 0.
    turns: int = 0
    last_context: str | None = None
    pending_turn: Trace | None = None
    recent_replies: tuple[str, ...] = ()
    pending: dict[str, tuple] | None = None

    @property
    def trace(self):
        """Read-only alias for V13 diagnostics."""
        return self.pending_turn


def projection(name,value):
    if not name or len(name)>64:
        return None
    if type(value) is str and 0<len(value)<=64:
        return name,value
    if type(value) in (int,float,bool) and -1e6<=value<=1e6:
        return name,int(value) if value in (0,1) else value
    return None


class DualMemory:
    def __init__(self, vocab_size, limit=200, seeds=None):
        priors = SEEDS if seeds is None else seeds
        if type(limit) is not int or not len(priors)+vocab_size+4<=limit<=200:
            raise ValueError('invalid memory limit')
        self.limit = limit
        self.vocab_size = vocab_size
        store = Columns(Cell,limit)
        self.priors = Rows(store)
        for k,(b,h) in priors.items():
            self.priors[k] = Cell(0,b,h,n=12)
        self.fast, self.archive, self.speakers = Rows(store),Rows(store),{}
        self.working = {}
        self.context_slots = 0
        self.clock = self.peak = self.scratch = 0
        self.check()

    @property
    def used(self):
        # Reserve a token slot per identity so simultaneous replies always fit.
        return (self.vocab_size+len(self.priors)+len(self.fast)+len(self.archive)
                +2*len(self.speakers)+len(self.working)
                +self.scratch+self.context_slots)

    def check(self):
        if self.used>self.limit:
            raise RuntimeError('memory overflow')
        self.peak = max(self.peak,self.used)

    def room(self, count, owner=None, optional=False):
        while self.used+count>self.limit:
            # Never discard identity, quarantine, reference observations or a token.
            candidates = ((d,k) for d in (self.fast,self.archive) for k in d
                          if (owner is None or k[0]==owner) and not self.speakers[k[0]].locked)
            if optional:
                return False
            victim = min(candidates,key=lambda p:p[0][p[1]].rank(self.clock),default=None)
            if not victim:
                return False
            del victim[0][victim[1]]
        return True

    def reset_fast(self,sid):
        for k in list(self.fast):
            if k[0]==sid:
                del self.fast[k]

    def project(self, sid, features):
        """Bound receipt payloads even when the input contains arbitrary noise."""
        known = []

        def novel():
            for name, value in features.items():
                if name in ('text', 'raw', 'raw_text'):
                    continue
                node = projection(name, value)
                if node is None:
                    continue
                if node in self.priors or (sid,node) in self.fast or (sid,node) in self.archive:
                    known.append(node)
                else:
                    yield node

        extra = nsmallest(12, novel())
        known.sort(key=lambda n: (n not in self.priors, n[0]))
        return tuple(known + extra)

    def learned(self,sid,node):
        # A novel category must discriminate two repeatedly observed values
        # of the same axis. Mere repetition of a constant tag is insufficient.
        c = self.fast.get((sid,node))
        if not c or c.n<8 or c.surprise>.12:
            return False
        return any(s==sid and other[0]==node[0] and other!=node and d.n>=8
                   and d.surprise<.12 and max(abs(c.harm-d.harm),abs(c.benefit-d.benefit))>=.5
                   for (s,other),d in self.fast.items())

    def select(self,sid,node):
        key = (sid,node)
        f,a = self.fast.get(key),self.archive.get(key)
        if not a:
            a = self.priors.get(node)
        if not a and not self.learned(sid,node):
            return None
        # Protected reference evidence is never trained globally by a speaker.
        valid = [c for c in (a,f) if c and (c.n<3 or c.surprise<=.6)]
        if not valid:
            return min((a,f),key=lambda c:c.surprise) if a and f else None
        return min(valid,key=lambda c:(c.surprise+.08/c.n,-c.harm))

    def update(self,sid,nodes,b,h):
        s = self.speakers[sid]
        if s.locked:
            return
        # Bounded exploration of novel scalar projections. Never evict for noise.
        unknown = sum(k[0]==sid and k[1] not in self.priors for k in self.fast)
        for node in nodes:
            key = sid,node
            c = self.fast.get(key)
            a = self.archive.get(key)
            if a:
                a.score(0,b,h)
            if c:
                err = c.score(0,b,h)
                c.learn(0,b,h,err)
                c.heat = min(12,c.heat*(1-.5*c.surprise)+1)
                c.last = self.clock
            else:
                novel = node not in self.priors
                if novel and unknown>=12:
                    continue
                if not self.room(1,owner=sid,optional=novel):
                    continue
                unknown += int(novel)
                c = self.fast[key] = Cell(0,b,h,last=self.clock)
                self.check()
            if (not a and c.n>=8 and c.surprise<.10 and s.archive_error<.35
                    and (node in self.priors or self.learned(sid,node))
                    and self.room(1,optional=True)):
                self.archive[key] = replace(c)
                self.check()
