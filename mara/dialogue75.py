"""Closed-loop exploration of anonymous sources using the V70 attention priorities."""
from .chunks57 import unit as vector
from .contracts import unit
from .dialogue65 import code
from .dialogue70 import Job, QUANTUM, SWITCH
from .dialogue74 import Core74


class Core75(Core74):
    """A preview never trains. Only an observation of an actual source is credited."""

    def _sensor(self,sid):
        if not self._available(sid) or sid not in self.banks:
            raise ValueError("need an active speaker with a prototype bank")
        return self.banks[sid]

    def prefer(self,offers,sid="A"):
        """Return the most salient source ID, without reserving or sampling it."""
        bank = self._sensor(sid)
        if not offers or len(offers)>8:
            raise ValueError("expected one to eight source previews")
        def priority(i):
            _,similarity = bank.respond(offers[code(i)],isolated=True)
            # Prediction mismatch recruits attention. V70 contributes separate
            # good/bad forecasts and surprise from previously visited sources.
            mismatch = 1-min(1.,max(0.,similarity))
            candidate = Job(self.serial+1,i,0,1,mismatch,self.ticks,[])
            return self._priority(candidate)
        return max(offers,key=priority)

    def experience_source(self,source,observation,benefit,harm,sid="A"):
        """Deliver one actual observation. Requires a dedicated free attention tick."""
        bank = self._sensor(sid)
        code(source)
        unit(benefit)
        unit(harm)
        x = vector(observation)
        if self.jobs or self._needs_dispatch() or self.energy<QUANTUM+SWITCH:
            raise RuntimeError("no free attention tick")
        key = self.signal(source,0,1,1.)
        if key is None:
            raise RuntimeError("no space for source observation")
        self.advance(.1)
        if not self.jobs[key].done:
            self.release(key)
            raise RuntimeError("source was not processed")
        winner,_ = bank.respond(x,True)
        self.resolve(key,benefit,harm)
        return winner
