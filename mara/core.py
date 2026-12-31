"""Local social policy. No simulator, text matching or language model."""
from dataclasses import replace
from .lexicon import AssociativeLexicon, assoc_band, is_word, read_tokens, salient
from .habits import SpeechHabits
from secrets import token_hex

from .context import contextual_features
from .contracts import DOMAINS, BrocaImpulse, ObservationInput, SelfReport, SpeechPlan, identity
from .field import DEFAULT_REGEN, EFFORT, PlasticField, digest
from .slots import BrainScale, scale_brain
from .tensor_backend import Backend
from .synaptic import SynapticTokenLayer
from .memory import DualMemory, Speaker, SPEECH_RESERVE
from .frames import BrocaFrames, SLOT
from . import legacy, snapshot, idle, broca, thought
from .associative import AssociativeMemoryLayer, D_ASSOC, _fold_norm as _assoc_fold_norm
from .metabolism import MetabolicConfig, MetabolicPlasticity, MetabolicReport
from .tactics import SpeakerTactics
from .signals import AXES, ChannelState, read_signal
from .outcome import Baseline
from .emission import Competition
from .regulation import SelfRegulation, Controls


def impulse(mode,intent,trust,reasons,changes=()):
    tone = {'pushback': 'snappy', 'brush_off': 'dismissive', 'refuse': 'calm_firm',
            'reply': 'neutral', 'unknown': 'neutral'}.get(intent, 'cold')
    return BrocaImpulse(intent!='none',mode,intent,list(reasons),list(changes),tone,trust)


class SocialCore:
    def __init__(self,limit=200,seeds=None, *, seed=0, frozen=False, regen=DEFAULT_REGEN, backend='auto', scale=BrainScale(), metabolic_energy=False):
        self.habits = SpeechHabits(frozen)
        self.lexicon = AssociativeLexicon()
        self.field = PlasticField(seed, frozen, regen)
        self.memory = DualMemory(SPEECH_RESERVE,limit,seeds)
        self.self_regulation = SelfRegulation()
        self.last_controls = Controls()
        self.reconfig_cost = 0.
        self._last_dialogue = None
        self.speaker_tactics = SpeakerTactics()
        self.idle = idle.IdleState()
        self.backend = Backend(backend)
        self.broca_frames = BrocaFrames(
            backend=self.backend, d_slot=scale.d_core, seed=seed, ctx_cap=scale.broca_ctx_cap
        )
        self.broca_frames.frozen = frozen
        self.synaptic = SynapticTokenLayer(backend=self.backend,seed=seed)
        self.associative = AssociativeMemoryLayer(capacity=scale.assoc_cap, frozen=frozen)
        self.metabolism = MetabolicPlasticity(metabolic_energy)
        self._last_cue = {}
        self.scale = BrainScale()
        for table in (self.memory.fast, self.field._zones['active'], self.lexicon._entries,
                      self.habits._entries, self.self_regulation._slots,
                      self.speaker_tactics._slots, self.broca_frames._frames):
            table.store.backend = self.backend
        scale_brain(self,scale)

    def ingest_text(self, text):
        return self.broca_frames.ingest_text(text)

    def enable_metabolic_energy(self, enabled: bool = True):
        self.metabolism.set_enabled(bool(enabled))
        return self

    def familiarity(self, sid: str) -> float:
        return self.metabolism.familiarity(sid)

    def metabolic_report(self, sid: str | None = None) -> MetabolicReport:
        if sid is None:
            return self.metabolism.last
        return replace(self.metabolism.last, familiarity=self.metabolism.familiarity(sid))

    def _voice(self, plan, extra_tokens=()):
        frame = self.broca_frames.select(plan, synaptic=self.synaptic, extra_tokens=extra_tokens)
        opener = frame.pattern[0] if frame and frame.pattern[0] != SLOT else 'dry'
        return replace(plan, frame=frame, opener=opener)

    @property
    def energy(self):
        return self.field.energy

    idle_gain = idle.REGEN

    def _fade_idle(self, row):
        row.activation *= .8

    def tick_idle(self, renderer=None, *, initiative=True):
        """Advance one silent step. No clock, threads or incoming observation."""
        from .working import age
        age(self.memory)
        if not self.field.frozen and not self.associative.frozen:
            for row in self.associative.semantic.rows:
                self._fade_idle(row)
        state = self.idle
        state.ticks += 1
        self.synaptic.decay()
        self.associative.decay()
        self.field.last_action = self.field.last_zone = self.field.prev_delta = None
        self.field.delta_reason = 'neutral'
        self.field.last_delta_w = 0.
        self.metabolism.tick_idle()
        self.reconfig_cost = 0.
        if state.previous_energy is None:
            state.previous_energy = self.energy
        self.field.energy = min(1., self.energy + self.idle_gain)
        reg = self.self_regulation
        reg.streak = max(0, reg.streak - 1)
        self.speaker_tactics.tick()
        state.cooldown = max(0, state.cooldown - 1)
        if state.waiting is not None:
            state.age += 1
            if state.age >= idle.TIMEOUT:
                sid = state.waiting
                self._close_initiative(-idle.COST, 'ignored')
                return idle.IdleResult(target_id=sid, prev_delta=-idle.COST, delta_reason='ignored')
            return idle.IdleResult()
        if not initiative or state.cooldown or reg.stress != 'calm' or self.energy < .7:
            return idle.IdleResult()
        threshold, sid = idle.target(self.memory.speakers, self.speaker_tactics, reg)
        if sid is None:
            return idle.IdleResult()
        state.pressure = min(1., state.pressure + (self.energy - .7)*.55)
        if state.pressure < threshold:
            return idle.IdleResult()
        s = self.memory.speakers[sid]
        variant = int(digest(self.field.seed, state.ticks, self.memory.clock)[:12], 16)
        opener, rhythm = self.habits.choose('engage', 'low', variant, 0., self.broca_frames.openers())
        plan = SpeechPlan('initiate', 'high' if self.energy - idle.COST > .7 else 'mid',
                          salient_token=s.echo, habit_weights=self.habits.weights(),
                          recent_replies=s.recent_replies, opener=opener, rhythm=rhythm,
                          variant=variant)
        plan = self._voice(plan)
        text = (renderer or broca.render)(plan)
        if text and (renderer is None or renderer is broca.render):
            state.frame_id = self.broca_frames.spoken(plan.frame, 'initiate')
        self.field.energy -= idle.COST
        state.pressure, state.cooldown = 0., idle.COOLDOWN
        state.waiting, state.age = sid, 0
        self.field.last_action = 'initiate'
        # One outstanding action for this contact. No fabricated verdict on
        # a previous turn superseded by our own initiative.
        s.pending = s.pending_turn = None
        s.recent_replies = (*s.recent_replies[-4:], text)
        return idle.IdleResult('initiate', sid, text)

    def _close_initiative(self, delta, reason):
        self.broca_frames.settle(self.idle.frame_id, 'initiate', delta)
        self.idle.frame_id = None
        self.speaker_tactics.settle(self.idle.waiting, 'initiate', delta)
        self.idle.waiting, self.idle.age = None, 0
        self.field.prev_delta = delta
        self.field.delta_reason = reason

    def build_self_report(self) -> SelfReport:
        return replace(self.field.report(), dominant_habit=self.habits.dominant(), plastic_limit=self.scale.plastic_cap, assoc_capacity=self.lexicon.capacity, assoc_count=len(self.lexicon),
                       negative_tokens=self.lexicon.top(-1), positive_tokens=self.lexicon.top(1))

    def thought_vector(self, sid, plan):
        return thought.build_thought_vector(self, sid, plan)

    def thought_packet(self, sid, plan):
        return thought.build_thought_packet(self, sid, plan)

    def brain_thought_packet(self, sid, plan):
        return thought.build_brain_thought_packet(self, sid, plan)

    def drive_thought_packet(self, sid, decision=None, *, initiative=False):
        return thought.build_drive_thought_packet(self, sid, decision, initiative=initiative)

    def save(self, path):
        if str(path).endswith('.safetensors'):
            return self.export_tensors(path)
        snapshot.save(self,path)

    @classmethod
    def load(cls, path, *, backend='auto'):
        if str(path).endswith('.safetensors'):
            return cls.import_tensors(path,backend=backend)
        return snapshot.load(cls, path, backend)

    def export_tensors(self,path):
        from .weights import export
        export(self,path)

    def export_broca(self, path):
        from .weights import export_broca
        export_broca(self.broca_frames, path)

    def attach_broca(self, source):
        from pathlib import Path
        from .weights import load_broca
        if isinstance(source, (str, Path)):
            adapter = load_broca(source, backend=self.backend.name)
        else:
            adapter = source
            adapter.backend = self.backend
            adapter._frames.store.backend = self.backend
        self.broca_frames = adapter
        self.scale = replace(
            self.scale,
            broca_cap=max(self.scale.broca_cap, adapter.capacity),
            broca_ctx_cap=max(self.scale.broca_ctx_cap, adapter.ctx_cap),
        )
        return self

    @classmethod
    def import_tensors(cls,path,*,backend='auto'):
        from .weights import restore
        return restore(cls,path,backend)

    def build_speech_plan(self, sid, decision):
        """Snapshot the current action in the synchronous turn loop."""
        if not decision.allow_speech:
            raise ValueError('speech gate closed')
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
            opener, rhythm = self.habits.choose(action, surprise, variant, support, self.broca_frames.openers())
        words = tuple(t for t in (trace.tokens if trace else ())
                      if is_word(t) and t != token)
        plan = SpeechPlan(action, energy, surprise, conflict, self.field.assoc_band,
                          token, self.habits.weights(), speaker.recent_replies,
                          opener, rhythm, reason, variant, tuple(sorted(words, key=len, reverse=True)[:2]))
        return self._voice(plan, extra_tokens=words)

    def record_speech(self, sid, plan, text):
        speaker = self.memory.speakers[sid]
        speaker.recent_replies = (*speaker.recent_replies[-4:], text)
        if speaker.pending_turn:
            fid = self.broca_frames.spoken(plan.frame, plan.action)
            ftoks = plan.frame.tokens if (fid and plan.frame) else ()
            keys = ()
            if plan.energy_band != 'low':
                rhythm = 'question' if text.endswith('?') else 'pause' if text.endswith('…') else 'short'
                keys = plan.opener, f'{plan.action}/{plan.surprise_band}/{rhythm}'
            speaker.pending_turn = replace(speaker.pending_turn, habits=keys, frame_id=fid, frame_tokens=ftoks)

    def process_with_token(self,packet):
        """Return receipt separately so the speech contract never carries credentials."""
        obs = ObservationInput(**packet) if isinstance(packet,dict) else packet
        decision = self.process(obs)
        return decision,self.action_token(obs.speaker_id)

    def action_token(self,speaker_id):
        s = self.memory.speakers.get(speaker_id)
        return next(iter(s.pending), None) if s and s.pending else None

    def diagnostics(self,speaker_id):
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
        self.memory.working.pop(speaker_id, None)
        for row in self.associative.semantic.rows:
            if row.speaker == speaker_id:
                row.activation = 0.
        self._last_cue.pop(speaker_id, None)
        s = self.memory.speakers[speaker_id]
        s.pending = None
        s.pending_turn = None
        s.recent_replies = ()
        was_locked = s.locked
        if s.locked:
            s.locked = False
            s.cold = True
            s.streak = 0
        self.metabolism.on_new_session(speaker_id, was_locked)
        return s.trust if s.contact is None else s.contact

    def consolidate_meanings(self):
        if self.field.frozen or self.associative.frozen:
            return 0
        return self.associative.semantic.consolidate()

    def process_meaning(self, observation, meaning, *, contextual=False, attention=None):
        """V35. Evaluate the normal gate, then retrieve or learn before speech."""
        from .semantic import Recall
        sid = observation.speaker_id
        evidence = 0.
        if contextual and observation.channel == "query":
            semantics = self.associative.semantic
            if meaning.roles:
                evidence = semantics.recall(sid, meaning.cue, meaning.roles).confidence
            elif meaning.observations:
                from .working import prediction
                evidence = prediction(semantics, sid, meaning)
        decision = self._process(observation, attention if attention is not None else evidence)
        layer = self.associative
        speaker = self.memory.speakers.get(sid)
        result = Recall()
        if speaker and not speaker.locked and observation.channel != "feedback":
            if meaning.roles:
                result = layer.semantic.recall(sid, meaning.cue, meaning.roles)
            elif (not self.field.frozen and decision.intent != "refuse"
                  and (attention is None or not speaker.cold)
                  and (not isinstance(attention, Competition) or attention.receptive)):
                result = layer.semantic.learn(sid, meaning, decision.trust_level, layer)
        return decision, result

    def process(self,packet):
        return self._process(packet, 0.)

    def _language_delta(self, sid, evidence):
        return 0.

    def _process(self, packet, evidence):
        obs = ObservationInput(**packet) if isinstance(packet,dict) else packet
        if not isinstance(obs,ObservationInput):
            raise TypeError('expected ObservationInput')
        signal = read_signal(obs.features) if obs.benefit is None else None
        tokens = read_tokens(obs.features) if signal is not None else ()
        sid = obs.speaker_id
        m = self.memory
        s = m.speakers.get(sid)
        if obs.channel == 'feedback':
            # Claim the single-use receipt in one operation.
            receipt = s.pending if s else None
            nodes = receipt.pop(obs.action_token, None) if receipt is not None else None
            if nodes is None:
                raise ValueError('invalid, stale or foreign action_token')
        if obs.channel == "query":
            m.working.pop(sid, None)
        self.speaker_tactics.tick()
        self.reconfig_cost = 0.
        self.field.tick(self.last_controls.plasticity_rate if self.self_regulation.enabled else 0.)
        self.last_controls = Controls()
        if not self.field.frozen:
            self.self_regulation.tick()
        self.lexicon.tick()
        self.synaptic.decay(.995,1.)
        self.associative.decay()
        if not self.field.frozen:
            self.habits.tick()
        if s is None:
            if not m.room(3):
                return impulse('SILENCE','none',0.,['capacity'])
            s = m.speakers[sid] = Speaker()
        if obs.channel != 'feedback':
            facts = obs.features
            if isinstance(facts, dict) and facts.get('neural_perception') is True:
                p_scores = {
                    k: float(facts.get(k, 0.0))
                    for k in ('p_coercion', 'p_pressure', 'p_contradiction', 'p_warmth', 'p_friction', 'p_surprise')
                }
                self.field.receive_perception(facts.get('perception_vec'), p_scores)
            if signal is not None:
                facts = {k:v for k,v in facts.items() if k not in AXES and k not in ('domain', 'tokens', 'language', 'perception_vec')}
                if not facts:
                    facts = {k:obs.features[k] for k in AXES}
                self.field.energy = min(1., self.energy + self.field.regen)
            elif isinstance(facts, dict) and 'perception_vec' in facts:
                facts = {k: v for k, v in facts.items() if k != 'perception_vec'}
            nodes = m.project(sid, contextual_features(facts))
        # One outstanding action per speaker. Any new turn supersedes it.
        s.pending = None
        m.clock += 1
        m.scratch = 1
        m.check()
        try:
            dialogue = signal is not None and not isinstance(obs.features, ChannelState)
            if obs.benefit is None and not isinstance(obs.features, ChannelState):
                self.idle.pressure = 0.
            if dialogue:
                self.broca_frames.tick()
                self._switch(sid)
            if signal:
                s.channel_only = not dialogue
            elif legacy.is_world_id(sid):
                s.channel_only = True
            result = self._turn(obs,s,nodes,signal,tokens,evidence)
            if s.locked or s.cold:
                m.working.pop(sid, None)
            if obs.channel != 'feedback' and not s.locked:
                p_vec = self.field.perception_vec
                tok_vec = self.field.token_vector
                if p_vec is not None and any(p_vec):
                    cur_vec = _assoc_fold_norm(p_vec, D_ASSOC)
                elif tok_vec is not None and any(tok_vec.data):
                    cur_vec = _assoc_fold_norm(tok_vec.data, D_ASSOC)
                else:
                    cur_vec = None
                if cur_vec is not None and any(cur_vec):
                    self.field.last_recall = self.associative.recall(cur_vec, top_k=2)
                    prev_cue = self._last_cue.get(sid)
                    if prev_cue is not None:
                        p_scores = self.field.perception_scores
                        if self.field.prev_delta is not None:
                            a_delta = self.field.prev_delta
                        elif isinstance(p_scores, dict):
                            a_delta = float(p_scores.get('p_warmth', 0.0)) - max(
                                float(p_scores.get('p_coercion', 0.0)),
                                float(p_scores.get('p_pressure', 0.0)),
                                float(p_scores.get('p_friction', 0.0)),
                            )
                        else:
                            a_delta = 0.15 if (result.allow_speech and result.intent != 'refuse') else -0.25
                        self.associative.bind(prev_cue, cur_vec, a_delta, trust=s.trust, energy=self.energy)
                    self._last_cue[sid] = cur_vec
            if self.idle.waiting == sid and (s.locked or s.cold or s.channel_only):
                self.idle.waiting, self.idle.age, self.idle.frame_id = None, 0, None
            if dialogue:
                if not s.locked:
                    self.broca_frames.hear(obs.features.get('language', ()))
                s.last_signal = signal
                if s.pending_turn:
                    s.last_risk = s.pending_turn.risk
                    s.echo = salient(self.lexicon.entries, tokens, 'engage', self.field.assoc_band)
            if dialogue and s.pending_turn:
                s.pending_turn = replace(s.pending_turn, baseline=Baseline(
                    self.energy, s.trust, self.field.assoc_score,
                    self.field.profile_value(signal, sid)))
            action = self.field.last_action or ('brush_off' if result.intent == 'probe' else 'silence')
            rep = self.metabolism.observe(
                sid,
                action,
                familiarity=getattr(evidence, "familiarity", None),
                dw_field=self.field.last_delta_w,
                dw_assoc=self.associative.last_delta_w,
                dw_syn=self.synaptic.last_delta_w,
                dw_language=self._language_delta(sid, evidence) if dialogue else 0.,
                search_cost=getattr(evidence, "search_cost", 0.) if dialogue else 0.,
                w_field=self.field.weight_norm_mean(),
                w_assoc=self.associative.weight_norm_mean(),
                w_syn=self.synaptic.weight_norm_mean(),
                resonance=self.field.last_recall.resonance if self.field.last_recall else 0.0,
                frozen=self.field.frozen,
            )
            if signal is not None:
                factor = getattr(evidence, "effort_factor", 1.)
                if not self.metabolism.enabled and hasattr(evidence, "effort_factor"):
                    cost = EFFORT[action]*factor
                    rep = replace(rep, action_cost=cost, total_cost=cost,
                                  maint_burn=0., plastic_burn=0.)
                    self.metabolism.last = rep
                elif factor != 1.:
                    action_cost = rep.action_cost*factor
                    rep = replace(rep, action_cost=action_cost,
                                  total_cost=rep.total_cost-rep.action_cost+action_cost)
                    self.metabolism.last = rep
                motor_cost = getattr(evidence, "emitted_cost", None)
                if motor_cost is not None:
                    rep = replace(rep, action_cost=motor_cost,
                                  total_cost=rep.total_cost-rep.action_cost+motor_cost)
                    self.metabolism.last = rep
                self.idle.previous_energy = None
                # A guarded probe is a short utterance. Other non-field
                # decisions in this path are silent safety gates.
                if self.metabolism.enabled or hasattr(evidence, "effort_factor"):
                    self.field.spend(action, cost_override=rep.total_cost)
                    if s.pending_turn and action != 'silence':
                        s.pending_turn = replace(s.pending_turn, cost_override=rep.total_cost)
                else:
                    self.field.spend(action)
        finally:
            m.scratch = 0
        if result.allow_speech and obs.channel != 'feedback':
            s.pending = {token_hex(16): nodes}
        m.check()
        return replace(result, trust_level=s.contact if s.contact is not None else s.trust,
                       delta_reason=self.field.delta_reason,
                       prev_delta=self.field.prev_delta)

    def _credit(self, sid, speaker):
        trace = speaker.pending_turn
        if not speaker.channel_only:
            self.speaker_tactics.settle(sid, trace.action, self.field.prev_delta)
        self.broca_frames.settle(trace.frame_id, trace.action, self.field.prev_delta, trace.frame_tokens)
        delta = self.field.prev_delta
        context = [1., self.energy, self.self_regulation.streak/8,
                   (delta>0)-(delta<0), float(trace.action=='engage'),
                   float(trace.action=='silence'), trace.risk, trace.surprise]
        context.extend([0.]*(self.synaptic.d_plast-len(context)))
        self.lexicon.settle(trace.tokens, delta, context)
        if not self.field.frozen:
            self.habits.settle(trace.habits, self.field.prev_delta)
            debit = self.self_regulation.settle(trace.trial, self.field.prev_delta, self.energy)
            self.field.energy -= debit
            self.reconfig_cost += debit
        speaker.pending_turn = None

    def _switch(self, sid):
        previous_id = self._last_dialogue
        previous = self.memory.speakers.get(previous_id)
        self._last_dialogue = sid
        if not previous or previous is self.memory.speakers[sid]:
            return
        trace = previous.pending_turn
        if trace and trace.baseline and trace.action != 'engage':
            self.field.settle_signal(trace, None, 0., None, switched=True)
            self._credit(previous_id, previous)
            previous.pending = None

    @staticmethod
    def _signature(obs, nodes):
        structure = {k: obs.features[k] for k in
                     ('speech_act', 'actor', 'target', 'tone', 'contrast')
                     if type(obs.features.get(k)) in (str, bool)}
        return digest(obs.speaker_id, sorted(nodes), structure)

    def _turn(self,o,s,nodes,signal,tokens,evidence=0.):
        m,sid = self.memory,o.speaker_id
        cost_scale = self.metabolism.effort_scale(sid, getattr(evidence, "familiarity", None))
        cost_scale *= getattr(evidence, "effort_factor", 1.)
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
                self._credit(sid, s)
        self.field.receive_tokens(self.synaptic, tokens)
        self.field.assoc_score = self.lexicon.score(tokens)
        self.field.assoc_band = assoc_band(self.field.assoc_score)
        if query and self.idle.waiting == sid and not isinstance(o.features, ChannelState):
            profile = self.field.profile_value(signal, sid) if signal else 0.
            net = idle.answer_return(s, signal, h, self.field.assoc_score, profile, prior_trust)
            self._close_initiative(net, 'payoff' if net > 0 else 'drain')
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
        if isinstance(evidence, Competition):
            # No scripted probe, refusal, reply selector or speech planner.
            # Keep the existing trust, quarantine and resource boundaries.
            if s.cold or s.trust < .70 or (supported > .70 and risk > .60) or (
                    gain*s.trust - 2*risk <= .1 and risk >= .15):
                return impulse("SILENCE", "none", s.trust, reasons)
            trace = evidence.choose(self.field, signal, sid, tokens, s.trust, risk,
                                    s.surprise, cost_scale)
            s.pending_turn = replace(trace, trial=trial)
            if not evidence.output:
                return impulse("SILENCE", "none", s.trust, reasons)
            return impulse("ACT", "reply", s.trust, reasons)
        if s.cold:
            if safe and s.streak>=3 and s.trust>=.4 and (signal is None or self.energy>=EFFORT['brush_off']):
                return impulse('PROBE','probe',s.trust,['cold','safe_streak'],['safe_streak>=6'])
            return impulse('SILENCE','none',s.trust,['cold'],['predictable_safe_contact'])
        if supported>.70 and risk>.60:
            causes = [f'{name}={v}' for (name,v),c in active
                      if any(cell and cell.n >= 6 and cell.harm > .70
                             for cell in (c, m.priors.get((name,v))))]
            if signal is not None:
                if self.energy < EFFORT['refuse'] * cost_scale:
                    return impulse('SILENCE', 'none', s.trust, ['energy'])
                s.pending_turn = self.field.choose_signal(signal, s.trust, h, s.surprise, protected=True,
                                                          tokens=tokens, sid=sid, controls=controls,
                                                          action_cost_scale=cost_scale)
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
            from .attention import Evidence
            if isinstance(evidence, Evidence):
                pressure = max((cell.harm for (axis, value), cell in active
                                if axis in ("pressure", "coercion") or
                                (axis == "intent" and value in ("pressure", "coercion"))), default=0.)
                evidence = replace(evidence, pressure=pressure)
            votes = None if s.channel_only else self.speaker_tactics.votes(sid)
            s.pending_turn = self.field.choose_signal(
                signal, s.trust, h, s.surprise, tokens=tokens, sid=sid,
                controls=controls, distance=distance, tactics=votes, evidence=evidence,
                action_cost_scale=cost_scale)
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
