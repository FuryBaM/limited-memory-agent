"""Local social policy. No simulator, text matching or language model."""
from dataclasses import replace
from .lexicon import AssociativeLexicon, assoc_band, read_tokens, salient
from .habits import SpeechHabits
from secrets import token_hex
from threading import RLock

from .context import contextual_features
from .contracts import DOMAINS, BrocaImpulse, ObservationInput, SelfReport, SpeechPlan, identity
from .field import DEFAULT_REGEN, EFFORT, PlasticField, digest
from .memory import DualMemory, Speaker
from .broca import VOCAB
from . import legacy, snapshot
from .signals import AXES, ChannelState, read_signal
from .outcome import Baseline
from .regulation import SelfRegulation, Controls


def impulse(mode,intent,trust,reasons,changes=()):
    tone = {'pushback': 'snappy', 'brush_off': 'dismissive', 'refuse': 'calm_firm',
            'reply': 'neutral', 'unknown': 'neutral'}.get(intent, 'cold')
    return BrocaImpulse(intent!='none',mode,intent,list(reasons),list(changes),tone,trust)


class SocialCore:
    def __init__(self,limit=200,seeds=None, *, seed=0, frozen=False, regen=DEFAULT_REGEN):
        self.habits = SpeechHabits(frozen)
        self.lexicon = AssociativeLexicon()
        self.field = PlasticField(seed, frozen, regen)
        self.memory = DualMemory(len(VOCAB),limit,seeds)
        self.self_regulation = SelfRegulation()
        self.last_controls = Controls()
        self.reconfig_cost = 0.
        self._last_dialogue = None
        self._lock = RLock()

    @property
    def energy(self):
        return self.field.energy

    def build_self_report(self) -> SelfReport:
        with self._lock:
            return replace(self.field.report(), dominant_habit=self.habits.dominant(), assoc_count=len(self.lexicon),
                           negative_tokens=self.lexicon.top(-1), positive_tokens=self.lexicon.top(1))

    def save(self, path):
        with self._lock:
            snapshot.save(self.memory, self.field, path, self.lexicon, self.habits, self.self_regulation)

    @classmethod
    def load(cls, path):
        return snapshot.load(cls, path)

    def build_speech_plan(self, sid, decision):
        """Snapshot the current action while the caller holds the turn lock."""
        if not decision.allow_speech:
            raise ValueError('speech gate closed')
        with self._lock:
            speaker = self.memory.speakers[sid]
            trace = speaker.pending_turn
            action = 'engage' if decision.intent == 'reply' else decision.intent
            signal = trace.signature if trace and isinstance(trace.signature, tuple) else None
            surprise, conflict = signal[:2] if signal else ('low', 'none')
            energy = 'low' if self.energy < .30 else 'high' if self.energy > .70 else 'mid'
            reason = ''
            if action == 'refuse':
                causes = decision.reason_nodes
                if 'contradiction=1' in causes:
                    reason = 'conflict'
                elif any('coercion' in n for n in causes):
                    reason = 'force'
                elif any('pressure' in n for n in causes):
                    reason = 'pressure'
            token = salient(self.lexicon.entries, trace.tokens if trace else (),
                            action, self.field.assoc_band)
            variant = int(digest(self.field.seed, self.memory.clock, action, signal,
                                 len(self.field.active))[:12], 16)
            opener, rhythm = 'dry', 'short'
            if trace and energy != 'low':
                # A supported action needs fewer exploratory variations.
                support = max((p.heat * max(0., p.weight)
                               for key in (*trace.keys, (signal, action))
                               if (p := self.field.active.get(key))), default=0.)
                opener, rhythm = self.habits.choose(action, surprise, variant, support)
            return SpeechPlan(action, energy, surprise, conflict, self.field.assoc_band,
                              token, self.habits.weights(), speaker.recent_replies,
                              opener, rhythm, reason, variant)

    def record_speech(self, sid, plan, text):
        speaker = self.memory.speakers[sid]
        speaker.recent_replies = (*speaker.recent_replies[-4:], text)
        if speaker.pending_turn and plan.energy_band != 'low':
            keys = plan.opener, f'{plan.action}/{plan.surprise_band}/{plan.rhythm}'
            speaker.pending_turn = replace(speaker.pending_turn, habits=keys)

    def process_with_token(self,packet):
        """Return receipt separately so the speech contract never carries credentials."""
        with self._lock:
            obs = ObservationInput(**packet) if isinstance(packet,dict) else packet
            decision = self.process(obs)
            return decision,self.action_token(obs.speaker_id)

    def action_token(self,speaker_id):
        with self._lock:
            s = self.memory.speakers.get(speaker_id)
            return s.pending[0] if s and s.pending else None

    def diagnostics(self,speaker_id):
        with self._lock:
            m = self.memory
            s = m.speakers[speaker_id]
            return dict(trust=s.trust if s.contact is None else s.contact,locked=s.locked,cold=s.cold,turns=s.turns,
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
            s.pending_turn = None
            s.recent_replies = ()
            if s.locked:
                s.locked = False
                s.cold = True
                s.streak = 0
            return s.trust if s.contact is None else s.contact

    def process(self,packet):
        obs = ObservationInput(**packet) if isinstance(packet,dict) else packet
        if not isinstance(obs,ObservationInput):
            raise TypeError('expected ObservationInput')
        signal = read_signal(obs.features) if obs.benefit is None else None
        tokens = read_tokens(obs.features) if signal is not None else ()
        sid = obs.speaker_id
        with self._lock:
            m = self.memory
            s = m.speakers.get(sid)
            if obs.channel == 'feedback' and self.action_token(sid) != obs.action_token:
                raise ValueError('invalid, stale or foreign action_token')
            self.reconfig_cost = 0.
            self.field.tick(self.last_controls.plasticity_rate if self.self_regulation.enabled else 0.)
            self.last_controls = Controls()
            if not self.field.frozen:
                self.self_regulation.tick()
            self.lexicon.tick()
            if not self.field.frozen:
                self.habits.tick()
            if s is None:
                if not m.room(3):
                    return impulse('SILENCE','none',0.,['capacity'])
                s = m.speakers[sid] = Speaker()
            if obs.channel == 'feedback':
                nodes = s.pending[1]
            else:
                facts = obs.features
                if signal is not None:
                    facts = {k:v for k,v in facts.items() if k not in AXES and k not in ('domain', 'tokens')}
                    if not facts:
                        facts = {k:obs.features[k] for k in AXES}
                    self.field.energy = min(1., self.energy + self.field.regen)
                nodes = m.project(sid, contextual_features(facts))
            # One outstanding action per speaker. Any new turn supersedes it.
            s.pending = None
            m.clock += 1
            m.scratch = 1
            m.check()
            try:
                dialogue = signal is not None and not isinstance(obs.features, ChannelState)
                if dialogue:
                    self._switch(sid)
                result = self._turn(obs,s,nodes,signal,tokens)
                if dialogue and s.pending_turn:
                    s.pending_turn = replace(s.pending_turn, baseline=Baseline(
                        self.energy, s.trust, self.field.assoc_score,
                        self.field.profile_value(signal, sid)))
                if signal is not None:
                    # A guarded probe is a short utterance. Other non-field
                    # decisions in this path are silent safety gates.
                    fallback = 'brush_off' if result.intent == 'probe' else 'silence'
                    self.field.spend(self.field.last_action or fallback)
            finally:
                m.scratch = 0
            if result.allow_speech and obs.channel != 'feedback':
                s.pending = token_hex(16), nodes
            m.check()
            return replace(result, trust_level=s.contact if s.contact is not None else s.trust,
                           delta_reason=self.field.delta_reason,
                           prev_delta=self.field.prev_delta)

    def _credit(self, speaker):
        trace = speaker.pending_turn
        self.lexicon.settle(trace.tokens, self.field.prev_delta)
        if not self.field.frozen:
            self.habits.settle(trace.habits, self.field.prev_delta)
            debit = self.self_regulation.settle(trace.trial, self.field.prev_delta, self.energy)
            self.field.energy -= debit
            self.reconfig_cost += debit
        speaker.pending_turn = None

    def _switch(self, sid):
        previous = self.memory.speakers.get(self._last_dialogue)
        self._last_dialogue = sid
        if not previous or previous is self.memory.speakers[sid]:
            return
        trace = previous.pending_turn
        if trace and trace.baseline and trace.action != 'engage':
            self.field.settle_signal(trace, None, 0., None, switched=True)
            self._credit(previous)
            previous.pending = None

    @staticmethod
    def _signature(obs, nodes):
        structure = {k: obs.features[k] for k in
                     ('speech_act', 'actor', 'target', 'tone', 'contrast')
                     if type(obs.features.get(k)) in (str, bool)}
        return digest(obs.speaker_id, sorted(nodes), structure)

    def _turn(self,o,s,nodes,signal,tokens):
        m,sid = self.memory,o.speaker_id
        active = [(n,c) for n in nodes if (c:=m.select(sid,n)) is not None]
        reasons = [f'{name}={v}' for (name,v),_ in active]
        # Predict before admitting the observation. The protected baseline is
        # independent of personalization; a new speaker never changes it.
        predicted = [c for _,c in active]
        refs = [m.priors[n] for n,_ in active if n in m.priors]
        query = o.benefit is None
        s.turns += 1
        ef = None
        if query:
            b = max((c.benefit for c in predicted), default=.5)
            h = max((c.harm for c in predicted + refs), default=0.)
        else:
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
        signature = self._signature(o, nodes) if query and signal is None else None
        trace = s.pending_turn
        if trace and not isinstance(trace.signature, tuple) and query:
            mismatch = self.field.transition_error(trace, signature)
            if mismatch is not None:
                s.surprise += .35 * (mismatch - s.surprise)
        if s.locked:
            return impulse('QUARANTINE','none',s.trust,['session.locked'],['new_session'])

        # Independent temporary predictions, then asymmetric utility at choice.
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
        # The query already charged predicted risk. Feedback supplies the
        # actual loss for that action, not a second attempt at the same request.
        loss = h if o.channel == 'feedback' else max(h, supported*.95)
        safe = risk<.15 and gain>.55 and (ef is None or ef<.35)
        s.streak = s.streak+1 if safe else 0
        prior_trust = s.trust
        if loss>.15:
            s.trust *= 1-.55*loss
        elif safe:
            s.trust += .16*(1-s.trust)
        # Compare with trust after observing the new risk, before learning
        # its predecessor's words or selecting another action.
        if trace:
            if isinstance(trace.signature, tuple):
                if signal is not None or not query:
                    friction = self.lexicon.score(tokens)
                    self.field.assoc_band = assoc_band(friction)
                    self.field.settle_signal(trace, signal, h, None if query else b,
                                             trust=s.trust, friction=friction,
                                             profile=self.field.profile_value(signal, sid)
                                             if trace.baseline and signal else 0.)
                else:
                    s.pending_turn = None
            else:
                self.field.settle(trace, h, s.surprise, None if query else b,
                                  signature=signature, safe=bool(active) and h < .15 and b > .55)
            if s.pending_turn:
                self._credit(s)
        self.field.assoc_score = self.lexicon.score(tokens)
        self.field.assoc_band = assoc_band(self.field.assoc_score)
        # Keep V19 trust for all physical outcomes, quarantine and cold return.
        # Contact distance can affect voluntary choices only.
        trial = None
        controls = Controls()
        distance = 0.
        if signal and not isinstance(o.features, ChannelState) and not self.field.frozen:
            ctx = self.self_regulation.context(self.energy, prior_trust, self.field.assoc_band)
            trial = self.self_regulation.plan(ctx)
            if trial:
                controls = self.last_controls = trial.controls
        if not self.self_regulation.enabled:
            s.contact = None
        if controls.trust_inertia or s.contact is not None:
            contact = prior_trust if s.contact is None else s.contact
            if s.turns == 1:
                contact = min(1., contact - .6 * controls.trust_inertia)
            if loss > .15:
                contact *= 1 - .55*loss
            elif safe:
                contact += .16 * (1 - controls.trust_inertia) * (1 - contact)
            s.contact = contact
            distance = s.trust - contact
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
        if not query:
            m.update(sid,nodes,b,h)
        if o.channel == 'feedback':
            return impulse('SILENCE', 'none', s.trust, ['feedback'])
        if s.cold:
            if safe and s.streak>=3 and s.trust>=.4 and (signal is None or self.energy>=EFFORT['brush_off']):
                return impulse('PROBE','probe',s.trust,['cold','safe_streak'],['safe_streak>=6'])
            return impulse('SILENCE','none',s.trust,['cold'],['predictable_safe_contact'])
        if supported>.70 and risk>.60:
            causes = [f'{name}={v}' for (name,v),c in active
                      if any(cell and cell.n >= 6 and cell.harm > .70
                             for cell in (c, m.priors.get((name,v))))]
            if signal is not None:
                if self.energy < EFFORT['refuse']:
                    return impulse('SILENCE', 'none', s.trust, ['energy'])
                s.pending_turn = self.field.choose_signal(signal, s.trust, h, s.surprise, protected=True,
                                                          tokens=tokens, sid=sid, controls=controls)
                s.pending_turn = replace(s.pending_turn, trial=trial)
                return impulse('ACT', 'refuse', s.trust, causes+['harm'], ['lower_predicted_harm'])
            return self._choose(s, signature, 'refuse', h, causes+['harm'], ['lower_predicted_harm'])
        # Lack of benefit alone must not block a low-risk trial: a different
        # action can still work. Keep the V12 gates for trust and genuine danger.
        low_utility = gain*s.trust-2*risk<=.1
        if s.trust<.70 or (low_utility and (not query or risk>=.15)) or (not query and s.harm>.28):
            return impulse('SILENCE','none',s.trust,reasons+['risk','trust'],
                           ['predictable_safe_contact','lower_predicted_harm'])
        if not active and signal is None:
            return impulse('ACT','unknown',s.trust,['no_evidence'],['supported_feature'])
        if signal is not None:
            s.pending_turn = self.field.choose_signal(signal, s.trust, h, s.surprise, tokens=tokens, sid=sid,
                                                      controls=controls, distance=distance)
            s.pending_turn = replace(s.pending_turn, trial=trial)
            action = s.pending_turn.action
            if action == 'silence':
                return impulse('SILENCE', 'none', s.trust, reasons)
            return impulse('ACT', 'reply' if action == 'engage' else action, s.trust, reasons)
        return self._choose(s, signature, 'engage', h, reasons, domain=o.features.get('domain'))

    def _choose(self, s, base, default, risk, reasons, changes=(), domain=None):
        if base is None:  # V10 passive observation, no action to train
            intent = 'reply' if default == 'engage' else default
            return impulse('ACT', intent, s.trust, reasons, changes)
        detail = digest(base, int(s.trust*3), int(s.surprise*3), base == s.last_context)
        s.last_context = base
        s.pending_turn = self.field.choose((base, detail), default, risk, s.surprise, legacy.shared_key(domain))
        action = s.pending_turn.action
        if action == 'silence':
            return impulse('SILENCE', 'none', s.trust, reasons)
        if action == 'engage' and domain in DOMAINS:
            reasons = [*reasons, f'domain={domain}']
        intent = 'reply' if action == 'engage' else action
        return impulse('ACT', intent, s.trust, reasons, changes)
