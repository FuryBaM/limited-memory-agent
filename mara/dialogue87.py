"""Delayed credit for release, silence and recurrent perception."""
from itertools import product
from math import isfinite

from .contracts import ObservationInput
from .areas82 import spikes
from .language77 import spans, key
from .dialogue70 import QUANTUM
from .dialogue86 import Core86, LIMIT

SAY, THINK, WAIT = range(3)
# Overlapping receptive fields over internal activity, never over text.
GRID = (5, 4, 3, 3)
SIZE = 5*4*3*3


def tiles(values):
    axes = []
    for x,n in zip(values,GRID):
        pos = max(0.,min(1.,x))*(n-1)
        i = min(n-2,int(pos))
        axes.append(((i,1-(pos-i)),(i+1,pos-i)))
    result = []
    for combination in product(*axes):
        idx,weight = 0,1.
        for (i,w),n in zip(combination,GRID):
            idx = idx*n+i
            weight *= w
        if weight:
            result.append((idx,weight))
    return tuple(result)


class Policy:
    def __init__(self):
        # Accumulated eligibility, separate benefit, harm and remaining effort.
        self.rows = [[0.]*4 for _ in range(3*SIZE)]

    def value(self, action, active):
        samples,b,h,cost = (sum(w*self.rows[action*SIZE+i][k] for i,w in active)
                            for k in range(4))
        # Optimism falls as observations accumulate. Silence has zero payoff.
        prior = (.65,.65-QUANTUM,0.)[action]
        return (prior+b-1.2*h-cost)/(1+samples)

    def settle(self, trace, benefit, harm, cost):
        eligibility = 1.
        for action,active,spent in reversed(trace):
            target = (1.,benefit,harm,max(0.,cost-spent))
            for i,w in active:
                row = self.rows[action*SIZE+i]
                rate = eligibility*w
                retain = 1-rate/16
                row[:] = [old*retain+rate*v for old,v in zip(row,target)]
            eligibility *= .85

    def dump(self):
        return [row.copy() for row in self.rows]

    @classmethod
    def restore(cls,rows):
        if (type(rows)!=list or len(rows)!=3*SIZE or
                any(type(r)!=list or len(r)!=4 or
                    any(type(v) not in (float,int) or not 0<=v<=16 or not isfinite(v)
                        for v in r) or max(r[1:])>r[0] for r in rows)):
            raise ValueError("invalid V87 policy weights")
        policy = cls()
        policy.rows = [r.copy() for r in rows]
        return policy


class Core87(Core86):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.echo_policy = Policy()
        self._eligibility = None

    def unresolved(self,text):
        # Ignore forms without experience. Measure how much of familiar
        # input is still unsupported by a learned pair-to-motor projection.
        lang = self.language
        groups = lang.groups(spans(text)[-12:])
        known = list(dict.fromkeys(w.casefold() for w in groups
                                   if lang.familiar_span(key(w))))
        coverage = dict.fromkeys(known,0.)
        for i,left in enumerate(known):
            for right in known[i+1:]:
                cues = lang.features([left,right],False)
                response = self.areas.links["mb"].transmit(spikes(cues,521))
                strength = min(1.,max(response.values(),default=0.))
                for word in (left,right):
                    coverage[word] = max(coverage[word],strength)
        gap = sum(1-x for x in coverage.values())/max(1,len(coverage))
        return gap/(gap+.25)

    def rehearse(self,contest):
        cue,margin = contest.area_signal,contest.margin
        if not cue:
            return
        external = self.areas.state,self.areas.source
        gap = self.unresolved(contest.language_input)
        self.areas.state = self.areas.state.copy()
        available = max(0.,self.energy-contest.search_cost)
        visits = {}
        trace = []
        spent = 0.
        rounds = 0
        original = cue
        try:
            while True:
                novelty = 1-len(set(cue)&set(original))/len(original)
                active = tiles((gap,
                                contest.prediction80[1],margin,novelty))
                remaining = available-spent
                scores = [self.echo_policy.value(a,active) for a in (SAY,THINK,WAIT)]
                scores[THINK] -= spent/max(.001,available)
                choices = [WAIT]
                if cue and remaining>0:
                    choices.append(SAY)
                    if remaining>=QUANTUM and rounds<LIMIT:
                        choices.append(THINK)
                action = max(choices,key=scores.__getitem__)
                trace.append((action,active,spent))
                if action!=THINK:
                    break
                spent += QUANTUM
                word = self.motor.plan(cue)
                price = QUANTUM*(1+len(word)/8)
                if not word or spent+price>available:
                    action = WAIT
                    break
                spent += price
                visits[word] = visits.get(word,0)+1
                rounds += 1
                self.areas.echo(cue)
                stimulus = contest.language_input+" "+" ".join(visits)
                cue,margin = self.areas.excite(self.language,stimulus,available-spent,self.spread80)
                margin /= visits[word]
        finally:
            self.areas.state,self.areas.source = external
        contest.search_cost += spent
        contest.activations.clear()
        contest.area_signal,contest.margin = cue,margin
        if action==SAY:
            contest.offer("@motor",margin*self.motor.response(cue))
        contest.eligibility = tuple(trace)
        self.loop_event = dict(rounds=rounds,cost=spent,selected=rounds,
                               distinct=len(visits),choice=("say","think","wait")[action])

    def _process(self,packet,evidence):
        obs = ObservationInput(**packet) if isinstance(packet,dict) else packet
        result = super()._process(obs,evidence)
        if obs.speaker_id!=self.language_sid:
            return result
        pending,self._eligibility = self._eligibility,None
        if self.field.frozen or self.field.plastic_frozen or self.associative.frozen:
            return result
        if obs.channel=="feedback" and pending and obs.action_token==pending[0]:
            self._settle_policy(pending[1],pending[2],obs)
        trace = getattr(evidence,"eligibility",())
        if trace:
            cost = self.loop_event["cost"]+getattr(evidence,"emitted_cost",0.)
            if result.allow_speech:
                self._eligibility = (self.action_token(obs.speaker_id),trace,cost)
            else:
                # No speech receipt. Only attempted computation is charged.
                self._settle_policy(trace,cost)
        return result

    def _settle_policy(self,trace,cost,outcome=None):
        b,h = (outcome.benefit,outcome.harm) if outcome else (0.,0.)
        self.echo_policy.settle(trace,b,h,cost)

    def new_session(self,speaker_id):
        result = super().new_session(speaker_id)
        if speaker_id==self.language_sid:
            self._eligibility = None
        return result

    def dump_internal(self):
        return dict(version=87,base=super().dump_internal(),policy=self.echo_policy.dump())

    def restore_internal(self,data):
        self._eligibility = None
        self.echo_policy = Policy()
        if isinstance(data,dict) and data.get("version")==87:
            if (set(data)!={"version","base","policy"} or type(data["base"])!=dict
                    or data["base"].get("version")!=86):
                raise ValueError("invalid V87 snapshot")
            self.echo_policy = Policy.restore(data["policy"])
            data = data["base"]
        super().restore_internal(data)
