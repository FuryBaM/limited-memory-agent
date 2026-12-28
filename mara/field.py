"""Bounded, local action values. No dialogue text or speaker table lives here."""
from dataclasses import dataclass
from hashlib import blake2s
import json
from types import MappingProxyType

from .slots import columnar, Columns, Rows
from .legacy import domain_key  # V15 import compatibility
from .signals import projections
from .regulation import Controls, Trial
from .outcome import Baseline, dialogue_return
from .contracts import SelfReport, unit

EFFORT = MappingProxyType(dict(engage=.16, pushback=.05, brush_off=.05, refuse=.10, silence=0.))
ACTIVE_LIMIT = 800
TOTAL_LIMIT = 1000
DEFAULT_REGEN = .041
REST = .018


def digest(*values):
    payload = json.dumps(values, sort_keys=True, separators=(',', ':')).encode()
    return blake2s(payload, digest_size=16).hexdigest()


@columnar
@dataclass(slots=True)
class Parameter:
    weight: float
    heat: float = 0.
    zone: str = 'plastic'
    age: int = 0
    observations: int = 0


@dataclass(frozen=True, slots=True)
class Trace:
    keys: tuple
    action: str
    risk: float
    surprise: float
    recovery: float = 0.
    tokens: tuple[str, ...] = ()
    habits: tuple[str, ...] = ()
    frame_id: str | None = None
    frame_tokens: tuple[str, ...] = ()
    baseline: Baseline | None = None
    trial: Trial | None = None
    cost_override: float | None = None

    @property
    def signature(self):
        return self.keys[0][0][:4] if self.tokens else self.keys[0][0]

    @property
    def effort_cost(self):
        return self.cost_override if self.cost_override is not None else EFFORT[self.action]


class PlasticField:
    rest_gain = REST

    def __init__(self, seed=0, frozen=False, regen=DEFAULT_REGEN):
        if type(seed) is not int or not 0 <= seed < 2**63 or type(frozen) is not bool:
            raise ValueError('invalid field configuration')
        self.seed = seed
        self.frozen = frozen
        self.plastic_frozen = False
        self.capacity, self.active_limit = TOTAL_LIMIT, ACTIVE_LIMIT
        store = Columns(Parameter,self.capacity)
        self._zones = {'active': Rows(store), 'plastic': Rows(store)}
        self.pruned = 0
        self.energy = 1.
        self.encounters = self.skipped = 0
        self.energy_sum = 0.
        unit(regen)
        self.regen = regen
        self.last_action = self.last_zone = self.prev_delta = None
        self.delta_reason = 'neutral'
        self.token_cosine = 0.
        self.token_vector = None
        self.perception_vec = None
        self.perception_scores = None
        self.last_recall = None
        self.assoc_score = 0.
        self.assoc_band = 'neutral'
        self.last_delta_w = 0.

    @property
    def active(self):
        return MappingProxyType(self._zones['active'])

    @property
    def plastic(self):
        return MappingProxyType(self._zones['plastic'])

    @property
    def plastic_capacity(self):
        return self.capacity - len(self._zones['active'])

    def bind_synaptic(self,layer):
        self.token_vector = None
        self.token_cosine = 0.
        # Unit prototype for the learned valence coordinate, independent of D_core.
        self._prototype = layer.backend.tensor((1,layer.d_out))
        self._prototype.data[layer.d_core] = 1.

    def receive_perception(self, vec, scores=None):
        if vec is not None:
            vals = tuple(float(x) for x in vec)
            norm = sum(x * x for x in vals) ** 0.5
            self.perception_vec = tuple(x / norm for x in vals) if norm >= 1e-8 else (0.,) * len(vals)
        else:
            self.perception_vec = None
        self.perception_scores = dict(scores) if isinstance(scores, dict) else None

    def receive_tokens(self,layer,tokens):
        self.token_cosine = 0.
        self.token_vector = None
        if tokens:
            ids = [layer.alloc(t) for t in tokens
                   if t in layer.slots or len(layer.slots) < layer.capacity]
            self.token_vector = layer.forward(ids)
            self.token_cosine = layer.backend.matvec(self._prototype,self.token_vector).data[0]

    def diagnostics(self):
        return dict(delta_reason=self.delta_reason, assoc_score=self.assoc_score, assoc_band=self.assoc_band,
                    energy=self.energy, active=len(self.active), plastic=len(self.plastic), pruned=self.pruned,
                    plastic_capacity=self.plastic_capacity, prev_delta=self.prev_delta,
                    action=self.last_action, zone=self.last_zone)

    def tick(self, plasticity=0.):
        self.last_action = self.last_zone = self.prev_delta = None
        self.delta_reason = 'neutral'
        self.assoc_score = 0.
        self.assoc_band = 'neutral'
        self.last_delta_w = 0.
        self.perception_vec = None
        self.perception_scores = None
        self.last_recall = None
        self.last_delta_w = 0.
        self._zones['active'].store.tick(.995 ** (1 + plasticity))

    @staticmethod
    def _rank(param):
        return param.heat, -param.age

    def _prune(self, table, challenger):
        victim = min(table, key=lambda k: self._rank(table[k]))
        if table[victim].heat >= challenger.heat:
            return False
        del table[victim]
        self.pruned += 1
        return True

    def _grow(self, keys, initial):
        table = self._zones['plastic']
        missing = [key for key in keys if self._get(key) is None]
        # Make room first so a new detail cannot immediately evict its own base.
        while len(table) + len(missing) > self.plastic_capacity:
            # Free the globally coldest slot. Keep a voted link if its partner is new.
            zone, victim = min(
                ((zone, k) for zone, params in self._zones.items() for k in params if k not in keys),
                key=lambda item: self._rank(self._zones[item[0]][item[1]]))
            del self._zones[zone][victim]
            self.pruned += 1
        for key in missing:
            table[key] = Parameter(initial)
            self.last_delta_w += abs(initial) + .15

    def _promote(self, key, param):
        active = self._zones['active']
        if len(active) == self.active_limit and not self._prune(active, param):
            return
        # Promotion transfers the key without relocating its numeric row.
        dict.__delitem__(self._zones['plastic'], key)
        param.zone = 'active'
        dict.__setitem__(active, key, param)

    def _get(self, key):
        return self._zones['active'].get(key) or self._zones['plastic'].get(key)

    def choose(self, contexts, default, risk, surprise, shared_key=None):
        """Blend personal and situation-specific votes. Grow only the winner."""
        votes = {}
        shares = (.75, .25)
        if shared_key is not None:
            contexts = (*contexts, shared_key)
            shares = (.15, .05, .80)
        for action, cost in EFFORT.items():
            if default == 'refuse' and action == 'engage':
                continue  # No assent across a protected refusal.
            # Optimistic starting estimates for untried responses. Stable tie breaks.
            initial = .22 if action == default else (.04 - .2*cost if cost else 0.)
            parts = []
            shared = self._get((contexts[-1], action)) if len(contexts) == 3 else None
            if shared:
                initial = shared.weight
            for context, share in zip(contexts, shares):
                key = (context, action)
                param = self._get(key)
                zone = param.zone if param else 'plastic'
                weight = param.weight if param else initial
                # Old, cold estimates become uncertain. Bounded optimism allows
                # revisiting a previously unproductive action after a regime change.
                if param and param is not shared:
                    weight += .22 * param.age / (param.age + 24) / (1 + param.heat)
                vote = share * weight * (1. if zone == 'active' else .7)
                parts.append((vote, key, zone))
            votes[action] = sum(v for v, _, _ in parts), initial, parts

        action = max(votes, key=lambda a: (votes[a][0], digest(self.seed, contexts, a)))
        _, initial, parts = votes[action]
        self.last_action = action
        self.last_zone = max(parts, key=lambda part: abs(part[0]))[2]
        keys = tuple(key for _, key, _ in parts)
        if not self.frozen and not self.plastic_frozen:
            self._grow(keys, initial)
        return Trace(keys, action, risk, surprise)

    def settle(self, trace, risk, surprise, benefit=None, *, signature=None, safe=False):
        """Credit the previous choice once, using an outcome or a dialogue transition."""
        delta = trace.risk - risk
        if benefit is not None:
            delta += benefit - risk + .25*(trace.surprise - surprise)
            rate = .55
        else:
            # Absence of change is weak evidence. A new supported, safe
            # situation or a marked change in risk is more informative.
            if safe and trace.risk < .15 and signature != trace.signature:
                delta += .5
            rate = .4 if abs(delta) >= .15 else .032
        net = self._net(trace, delta)
        if self.frozen:
            return
        for key in trace.keys:
            p = self._get(key)
            if p is None or (self.plastic_frozen and p.zone == 'plastic'):
                continue
            p.observations += 1
            w_before = p.weight
            self._zones['active'].store.backend.update64(p,net,rate,0.,.5)
            self.last_delta_w += abs(p.weight - w_before)
            if p.zone == 'plastic' and p.heat >= 2.5:
                self._promote(key, p)

    def transition_error(self, trace, signature):
        """Estimate mismatch between expected and observed structural movement."""
        if len(trace.keys) != 3:
            return None
        shared = self._get(trace.keys[-1])
        if shared is None:
            return None
        # A safe change pays 0.5 before effort in settle().
        expected = min(1., max(0., (shared.weight + trace.effort_cost) / .5))
        return abs(expected - float(signature != trace.signature))

    def weight_norm_mean(self):
        total = 0.
        count = 0
        for zone in self._zones.values():
            for p in zone.values():
                total += abs(p.weight)
                count += 1
        return total / count if count else 0.

    def spend(self, action, *, cost_override=None):
        if cost_override is None:
            if EFFORT[action] > self.energy:
                raise ValueError('insufficient energy')
            self.energy -= EFFORT[action]
            if action == 'silence':
                self.energy = min(1., self.energy + self.rest_gain)
        else:
            cost = max(0., min(self.energy, float(cost_override)))
            self.energy -= cost
            if action == 'silence':
                self.energy = min(1., self.energy + self.rest_gain)
            self.energy = max(0., min(1., self.energy))
        self.encounters += 1
        self.skipped += int(action in ('silence', 'brush_off'))
        self.energy_sum += self.energy

    def choose_signal(self, signal, trust, risk, surprise, protected=False, *, tokens=(), sid=None, controls=Controls(), distance=0., tactics=None, action_cost_scale=1., evidence=0.):
        from .attention import Evidence
        attentive = isinstance(evidence, Evidence)
        parts = projections(signal, self.energy, trust)
        votes = {}
        candidates = (('engage', .38), ('brush_off', .10), ('silence', .02))
        if tokens:
            if not attentive or evidence.pressure > 0:
                candidates = (('pushback', .10), *candidates)
            personal = (*signal, digest(sid), self.assoc_band)
        if protected:
            candidates = (('refuse', .38),)
        for action, initial in candidates:
            cost = EFFORT[action] * action_cost_scale
            if cost > self.energy:
                continue
            votes_by_zone = {'plastic': 0., 'active': 0.}
            keys = []
            unseen = 0.
            for context, share in parts:
                key = context, action
                keys.append(key)
                p = self._get(key)
                if p:
                    # Unused estimates gradually become worth retesting.
                    bonus = .55 * p.age / (p.age + 110) / (1 + p.heat)
                    votes_by_zone[p.zone] += share * (p.weight + bonus)
                else:
                    unseen += share
                    votes_by_zone['plastic'] += share * initial
            if tokens:
                # Inherit the world prediction. Personal updates never rewrite it.
                key = personal, action
                keys = [key]
                initial = sum(votes_by_zone.values())
                p = self._get(key)
                if p:
                    votes_by_zone = {p.zone: p.weight + .3 * p.age / (p.age + 80) / (1 + p.heat)}
            # Scarcity raises the opportunity cost of acting now.
            score = sum(votes_by_zone.values()) - cost * 2.5 * (1 - self.energy)
            # Learned friction discounts resource-intensive actions. The cost
            # of one short response is the reference point.
            if cost:
                # Modulate only evidence that passed V23's reliability gate.
                score += self.assoc_score * (6 + .25*self.token_cosine) * (cost - EFFORT['brush_off'] * action_cost_scale)
            # Under friction explore untried, inexpensive responses. Once
            # tried, only their measured return competes with resting.
            if tokens and p is None and cost:
                score += max(0., -self.assoc_score) * unseen * (EFFORT['engage'] * action_cost_scale - cost)
            if not protected:
                if cost:
                    score -= controls.energy_guard * (1 - self.energy) + distance
                if action == 'silence':
                    score -= 2 * controls.stress_shift
                elif action != 'engage':
                    score += controls.stress_shift / (1 + (p.heat if p else 0.))
            # Generalize across situations for this speaker only. An exact
            # personal weight already includes the same observed returns.
            if tactics and not protected and (not tokens or p is None):
                score += tactics.get(action, 0.)
            if action == "engage" and evidence and not protected:
                # Intrinsic benefit competes with learned preferences and energy cost.
                if attentive:
                    score += evidence.utility(trust, self.energy, risk)
                else:
                    score += .55 * evidence * trust * self.energy * max(0., 1 - 2*risk)
            votes[action] = score, tuple(keys), initial, max(votes_by_zone, key=votes_by_zone.get)
        best = self._zones['active'].store.backend.extreme64([v[0] for v in votes.values()],True)
        action = list(votes)[best]
        _, keys, initial, self.last_zone = votes[action]
        self.last_action = action
        if not self.frozen and not self.plastic_frozen:
            self._grow(keys, initial)
        recovery = min(1. - self.energy, self.rest_gain + self.regen) if action == 'silence' else 0.
        return Trace(keys, action, risk, surprise, recovery, tokens)

    def profile_value(self, signal, sid):
        # Only exact active support counts. Cold vestiges and broad wildcard
        # projections cannot pay for a turn. Personal weights stay personal.
        contexts = (signal, (*signal, digest(sid), self.assoc_band))
        return max((p.weight * p.heat / (1 + p.heat)
                    for k in contexts if (p := self.active.get((k, 'engage')))
                    and p.weight > 0), default=0.)

    def _net(self, trace, change):
        net = self.prev_delta = change - trace.effort_cost
        if trace.action == 'engage':
            self.delta_reason = 'payoff' if net > 0 else 'drain'
        else:
            self.delta_reason = 'load_drop' if net > 0 else 'boundary_fail'
        return net

    def settle_signal(self, trace, signal, risk, benefit, *, trust=1., friction=0.,
                      profile=0., switched=False):
        if switched:
            # Another speaker occupies the next turn instead of continued load.
            change = EFFORT['engage']
        elif benefit is not None:
            change = benefit - risk
        elif trace.baseline is not None:
            change = dialogue_return(trace, signal, risk, trust, friction, profile, self.energy)
        elif trace.action == 'silence':
            change = trace.recovery
        else:
            # V16 physical channels advance only on successful intervention.
            change = .7 * (signal != trace.signature) + trace.risk - risk
        net = self._net(trace, change)
        if self.frozen:
            return
        for key in trace.keys:
            p = self._get(key)
            if p is None or (p.zone == 'plastic' and self.plastic_frozen):
                continue
            # An established active prior takes more than one miss to unlearn.
            support = trace.baseline.profile if trace.baseline and trace.action == 'engage' else 0.
            rate = 1 + trace.trial.controls.plasticity_rate if trace.trial else 1.
            rate = .23 * rate / (1 + support / EFFORT['engage'])
            p.observations += 1
            w_before = p.weight
            self._zones['active'].store.backend.update64(p,net,rate,.55,.72)
            self.last_delta_w += abs(p.weight - w_before)
            if p.zone == 'plastic' and p.heat >= 2.2 and p.weight > 0:
                self._promote(key, p)

    def report(self):
        if not self.encounters:
            from .legacy import report
            return report(self)
        return self._signal_report()

    def _signal_report(self):
        totals = {}
        for (context, action), param in self.active.items():
            if action == 'pushback' or not isinstance(context, tuple) or '*' in context:
                continue
            scores = totals.setdefault(context[:4], [0., 0.])
            group = int(action in ('silence', 'brush_off'))
            scores[group] += param.heat * max(0., param.weight)

        def ranked(index):
            ordered = sorted(totals, key=lambda k: (-totals[k][index], k))
            return tuple(k for k in ordered if totals[k][index] > totals[k][1-index])

        return SelfReport((), (), len(self.active), len(self.plastic), self.pruned,
                          engaged_profile=ranked(0), dropped_profile=ranked(1),
                          selectivity_ratio=self.skipped / self.encounters,
                          avg_energy=self.energy_sum / self.encounters,
                          encounters=self.encounters)
