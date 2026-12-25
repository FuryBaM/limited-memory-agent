"""Local social policy. No simulator, text matching, I/O or language model."""
from secrets import token_hex
from threading import RLock

from .contracts import BrocaImpulse, ObservationInput, identity
from .memory import DualMemory, Speaker, projection
from .broca import VOCAB


def impulse(mode,intent,trust,reasons,changes=()):
    tone = {'refuse':'calm_firm','reply':'neutral','unknown':'neutral'}.get(intent,'cold')
    return BrocaImpulse(intent!='none',mode,intent,list(reasons),list(changes),tone,trust)


class SocialCore:
    def __init__(self,limit=200,seeds=None):
        self.memory = DualMemory(len(VOCAB),limit,seeds)
        self._lock = RLock()

    def process_with_token(self,packet):
        """Return receipt separately so the speech contract never carries credentials."""
        with self._lock:
            obs = ObservationInput(**packet) if isinstance(packet,dict) else packet
            decision = self.process(obs)
            return decision,self.action_token(obs.speaker_id)

    def action_token(self,speaker_id):
        with self._lock:
            s = self.memory.speakers.get(speaker_id)
            return s.pending if s else None

    def diagnostics(self,speaker_id):
        with self._lock:
            m = self.memory
            s = m.speakers[speaker_id]
            return dict(trust=s.trust,locked=s.locked,cold=s.cold,turns=s.turns,
                        fast_error=s.fast_error,archive_error=s.archive_error,
                        surprise=s.surprise,harm=s.harm,benefit=s.benefit,
                        fast=sum(k[0]==speaker_id for k in m.fast),
                        archive=sum(k[0]==speaker_id for k in m.archive),
                        used=m.used,peak=m.peak)

    def new_session(self,speaker_id):
        identity(speaker_id)
        with self._lock:
            s = self.memory.speakers[speaker_id]
            s.pending = None
            if s.locked:
                s.locked = False
                s.cold = True
                s.streak = 0
            return s.trust

    def process(self,packet):
        obs = ObservationInput(**packet) if isinstance(packet,dict) else packet
        if not isinstance(obs,ObservationInput):
            raise TypeError('expected ObservationInput')
        sid = obs.speaker_id
        with self._lock:
            m = self.memory
            s = m.speakers.get(sid)
            if obs.channel=='feedback' and (s is None or s.pending!=obs.action_token):
                raise ValueError('invalid, stale or foreign action_token')
            if s is None:
                if not m.room(3):
                    return impulse('SILENCE','none',0.,['capacity'])
                s = m.speakers[sid] = Speaker()
            # One outstanding action per speaker. Any new turn supersedes it.
            s.pending = None
            m.clock += 1
            m.scratch = 1
            m.check()
            try:
                result = self._turn(obs,s)
            finally:
                m.scratch = 0
            if result.allow_speech:
                s.pending = token_hex(16)
            m.check()
            return result

    def _turn(self,o,s):
        m,sid = self.memory,o.speaker_id
        nodes = [n for name,val in o.features.items() if (n:=projection(name,val))]
        nodes.sort(key=lambda n:(n not in m.priors,n[0]))
        active = [(n,c) for n in nodes if (c:=m.select(sid,n)) is not None]
        reasons = [f'{name}={v}' for (name,v),_ in active]
        # Predict before admitting the observation. The protected baseline is
        # independent of personalization; a new speaker never changes it.
        b,h = o.benefit,o.harm
        def error(c):
            return max(abs(c.benefit-b),abs(c.harm-h))
        fast = [m.fast[sid,n] for n,_ in active if (sid,n) in m.fast]
        old = [m.archive.get((sid,n),m.priors.get(n)) for n,_ in active]
        ef = max(map(error,fast),default=max(abs(s.benefit-b),abs(s.harm-h)))
        ea = max((error(c) for c in old if c),default=max(abs(.8-b),h))
        s.fast_error += .35*(ef-s.fast_error)
        s.archive_error += .35*(ea-s.archive_error)
        s.surprise += .35*(max(ef,ea)-s.surprise)
        s.harm += .24*(h-s.harm)
        s.benefit += .24*(b-s.benefit)
        s.turns += 1
        if s.locked:
            return impulse('QUARANTINE','none',s.trust,['session.locked'],['new_session'])

        # Independent temporary predictions, then asymmetric utility at choice.
        predicted = [c for _,c in active]
        refs = [m.priors[n] for n,_ in active if n in m.priors]
        # One temporary pair of weights. Rehearse the proposed interaction
        # without writing the predicted consequences back as observations.
        risk,gain = s.harm,s.benefit
        danger = max([h]+[c.harm*c.n/(c.n+1) for c in predicted+refs])
        value = .75*b+.25*max((c.benefit for c in predicted),default=b)
        rate = .50+.45*s.surprise
        for _ in range(4):
            risk += rate*(danger-risk)
            gain += rate*(value-gain)
        risk = max(h,risk)
        supported = max((c.harm for c in refs+predicted if c.n>=6),default=0.)
        loss = max(h,supported*.95)
        safe = risk<.15 and gain>.55 and ef<.35
        s.streak = s.streak+1 if safe else 0
        if loss>.15:
            s.trust *= 1-.55*loss
        elif safe:
            s.trust += .16*(1-s.trust)
        if s.cold and s.streak>=6 and s.trust>=.70:
            s.cold = False
        shock = h>=.85 and (o.channel=='feedback' or not active)
        unstable = h>.5 and s.surprise>.38 and s.harm>.38
        if shock or (s.trust<.275 and loss>.6) or unstable:
            s.locked = True
            s.cold = True
            m.reset_fast(sid)
            causes = [o.channel+'.harm'] if shock else (['surprise','harm'] if unstable else ['trust','harm'])
            return impulse('QUARANTINE','none',s.trust,reasons+causes,['new_session'])
        m.update(sid,nodes,b,h)
        if s.cold:
            if safe and s.streak>=3 and s.trust>=.4:
                return impulse('PROBE','probe',s.trust,['cold','safe_streak'],['safe_streak>=6'])
            return impulse('SILENCE','none',s.trust,['cold'],['predictable_safe_contact'])
        if supported>.70 and risk>.60:
            return impulse('ACT','refuse',s.trust,reasons+['harm'],['lower_predicted_harm'])
        if s.trust<.70 or gain*s.trust-2*risk<=.1 or s.harm>.28:
            return impulse('SILENCE','none',s.trust,reasons+['risk','trust'],
                           ['predictable_safe_contact','lower_predicted_harm'])
        if not active:
            return impulse('ACT','unknown',s.trust,['no_evidence'],['supported_feature'])
        return impulse('ACT','reply',s.trust,reasons)
