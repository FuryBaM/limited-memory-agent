"""Bounded acquisition of short constructions, separate from dialogue policy."""
from collections import Counter
from ctypes import memmove
from .slots import columnar, Columns, Rows
from dataclasses import asdict, dataclass, field
from hashlib import blake2b
from io import StringIO
from math import isfinite, log1p
from random import Random
import re
from types import MappingProxyType

from .broca import BAND_LIMIT, SLOT, anchors, realize
from .contracts import FrameChoice, SpeechPlan
from .lexicon import is_word
from .tensor_backend import Backend, slot_fit_floor

ACTIONS = ('engage', 'refuse', 'pushback', 'brush_off', 'initiate')
SIGNS = ('.', '?', '!', '…')
LIMIT = 512
MAX_SLOTS = 2
MAX_FRAME_LEN = 14
MAX_SUPPORT_LEN = 6
BAND_EFFORT = {'low': (2, 0.06), 'mid': (6, 0.02), 'high': (12, 0.0)}
ALPHA_POS = 0.08
W_ACT = 1.0
W_FIT = 0.35
W_GAIN = 0.05
WORD = re.compile(r'[^\W\d_]+(?:-[^\W\d_]+)*')
BREAK = re.compile(r'([^.!?…\r\n]+)([.!?…]*)')
_LETTER = re.compile(r'[^\W\d_]')
_WRAP_END = re.compile(r'[^\W\d_]-\r?\n?$')


def clean_text(text):
    text = text.replace('\u00ad', '')
    text = re.sub(r'([^\W\d_])-\r?\n([^\W\d_])', r'\1\2', text)
    text = re.sub(r'^[ \t]*[—–][ \t]+', '', text, flags=re.M)
    text = re.sub(r'[ \t]+[—–][ \t]+', '\n', text)
    return text


def _iter_clean_lines(stream):
    carry = ''
    for raw in stream:
        line = raw.replace('\u00ad', '')
        if carry:
            if line and _LETTER.match(line[0]):
                carry = carry[:-1] + line
            else:
                yield carry
                carry = line
        else:
            carry = line
        if _WRAP_END.search(carry):
            carry = re.sub(r'\r?\n$', '', carry)
            continue
        yield carry
        carry = ''
    if carry:
        yield carry


def phrases(text):
    cleaned = clean_text(text)
    for match in BREAK.finditer(cleaned):
        words = tuple(WORD.findall(match[1].casefold()))
        if 2 <= len(words) <= MAX_FRAME_LEN and all(len(w) <= 64 for w in words):
            yield words, '…' if match[2].startswith('...') else match[2][:1] or '.'


def fingerprint(value):
    return int.from_bytes(blake2b(repr(value).encode(), digest_size=8).digest(), 'big')


@dataclass(frozen=True)
class IngestReport:
    processed: int
    accepted: int
    pruned: int
    retained: int


@columnar
@dataclass(slots=True)
class Frame:
    actions = ACTIONS
    frame_id: str
    pattern: tuple[str, ...]
    punct: str
    corpus_freq: int = 1
    action_scores: dict = field(default_factory=lambda: dict.fromkeys(ACTIONS, 0.))
    heat: float = 0.
    uses: int = 0
    tried: int = 0

    @property
    def length_band(self):
        return 'short' if len(self.pattern) <= 3 else 'mid' if len(self.pattern) <= 7 else 'long'

    def utility(self):
        return self.heat + max(self.action_scores.values()) + .01 * log1p(self.corpus_freq)


class BrocaFrames:
    capacity = LIMIT

    def __init__(self, backend=None, d_slot=32, seed=0):
        self.capacity = LIMIT
        self.backend = backend if isinstance(backend, Backend) else Backend(backend or 'py')
        self.d_slot = d_slot
        self.seed = seed
        self._frames = Rows(Columns(Frame, self.capacity, self.backend))
        self._index = {}
        self.serial = 0
        self.frozen = False
        # Fixed numeric cells only. No raw conversation fragments or book words.
        self.stats = [0] * 256
        self._alloc_profiles()

    def _alloc_profiles(self):
        self.slot_proto = self.backend.tensor((self.capacity, MAX_SLOTS, self.d_slot), dtype='F32')
        self.slot_tightness = self.backend.tensor((self.capacity, MAX_SLOTS), dtype='F32')
        self.slot_obs = self.backend.tensor((self.capacity, MAX_SLOTS), dtype='I32')

    def resize(self, new_cap, new_d_slot=None, backend=None):
        new_d = self.d_slot if new_d_slot is None else new_d_slot
        if new_cap < self.capacity or new_d < self.d_slot:
            raise ValueError('broca resize only supports growth')
        if backend is not None and backend is not self.backend:
            self.backend = backend
            self._frames.store.backend = backend
        if new_cap == self.capacity and new_d == self.d_slot:
            self._frames.store.grow(new_cap)
            return
        old_d = self.d_slot
        old_proto = self.slot_proto
        old_tight = self.slot_tightness
        old_obs = self.slot_obs
        n_rows = len(self._frames)
        self._frames.store.grow(new_cap)
        self.capacity = new_cap
        self.d_slot = new_d
        self._alloc_profiles()
        if n_rows:
            if new_d == old_d:
                memmove(self.slot_proto.raw.data, old_proto.raw.data, n_rows * MAX_SLOTS * old_d * 4)
            else:
                for i in range(n_rows):
                    for s in range(MAX_SLOTS):
                        src_base = (i * MAX_SLOTS + s) * old_d
                        dst_base = (i * MAX_SLOTS + s) * new_d
                        self.slot_proto.data[dst_base : dst_base + old_d] = old_proto.data[src_base : src_base + old_d]
            memmove(self.slot_tightness.raw.data, old_tight.raw.data, n_rows * MAX_SLOTS * 4)
            memmove(self.slot_obs.raw.data, old_obs.raw.data, n_rows * MAX_SLOTS * 4)

    def _swap_zero_profile(self, idx, last_idx):
        d = self.d_slot
        if idx != last_idx:
            src_p = last_idx * MAX_SLOTS * d
            dst_p = idx * MAX_SLOTS * d
            self.slot_proto.data[dst_p : dst_p + MAX_SLOTS * d] = self.slot_proto.data[src_p : src_p + MAX_SLOTS * d]
            src_s = last_idx * MAX_SLOTS
            dst_s = idx * MAX_SLOTS
            self.slot_tightness.data[dst_s : dst_s + MAX_SLOTS] = self.slot_tightness.data[src_s : src_s + MAX_SLOTS]
            self.slot_obs.data[dst_s : dst_s + MAX_SLOTS] = self.slot_obs.data[src_s : src_s + MAX_SLOTS]
        end_p = last_idx * MAX_SLOTS * d
        self.slot_proto.data[end_p : end_p + MAX_SLOTS * d] = [0.0] * (MAX_SLOTS * d)
        end_s = last_idx * MAX_SLOTS
        self.slot_tightness.data[end_s : end_s + MAX_SLOTS] = [0.0] * MAX_SLOTS
        self.slot_obs.data[end_s : end_s + MAX_SLOTS] = [0] * MAX_SLOTS

    def _update_slot_profile(self, row_idx, fillers, alpha=0.0):
        for s, filler in enumerate(fillers[:MAX_SLOTS]):
            vec = self.backend.token_project_form(filler, self.d_slot, self.seed)
            self.backend.broca_slot_update(
                self.slot_proto, self.slot_obs, self.slot_tightness, row_idx, s, vec, alpha=alpha
            )

    def slot_stats(self, frame_id):
        f = self._frames[frame_id]
        idx = f._binding[1]
        base = idx * MAX_SLOTS
        return (
            tuple(self.slot_obs.data[base : base + MAX_SLOTS]),
            tuple(self.slot_tightness.data[base : base + MAX_SLOTS]),
        )

    def probe(self, word):
        slotted = [f for f in self._frames.values() if SLOT in f.pattern]
        if not slotted:
            return []
        vec = self.backend.token_project_form(word, self.d_slot, self.seed)
        row_ids = [f._binding[1] for f in slotted]
        tok_vecs = self.backend.tensor((1, self.d_slot), vec.data[:], dtype='F32')
        out_fit, out_pass = self.backend.broca_slot_score(
            self.slot_proto, self.slot_obs, self.slot_tightness, row_ids, tok_vecs, slots=1
        )
        rows = []
        for fi, f in enumerate(slotted):
            idx = row_ids[fi] * MAX_SLOTS
            obs = int(self.slot_obs.data[idx])
            tight = float(self.slot_tightness.data[idx])
            fl = slot_fit_floor(tight, obs)
            rows.append((f, float(out_fit.data[fi]), fl, bool(out_pass.data[fi]), obs, tight))
        rows.sort(key=lambda r: r[1], reverse=True)
        return rows

    def __len__(self):
        return len(self._frames)

    @property
    def entries(self):
        return MappingProxyType(self._frames)

    def openers(self):
        return tuple(dict.fromkeys(f.pattern[0] for f in self._frames.values()
                                   if f.pattern[0] != SLOT))

    def supports(self):
        counts = Counter()
        for f in self._frames.values():
            for w in f.pattern:
                if w != SLOT:
                    counts[w] += f.corpus_freq
        return counts

    def _add(self, pattern, punct, words=()):
        key = pattern, punct
        fillers = [w for p, w in zip(pattern, words) if p == SLOT][:MAX_SLOTS] if words else []
        if key in self._index:
            f = self._frames[self._index[key]]
            f.corpus_freq += 1
            if fillers:
                self._update_slot_profile(f._binding[1], fillers, alpha=0.0)
            return 0
        full = len(self) == self.capacity
        if full:
            victim = min(self._frames.values(), key=Frame.utility)
            v_idx = victim._binding[1]
            last_idx = len(self._frames) - 1
            del self._frames[victim.frame_id]
            del self._index[victim.pattern, victim.punct]
            self._swap_zero_profile(v_idx, last_idx)
        # A reintroduced pattern cannot inherit an evicted turn's credit.
        self.serial += 1
        fid = f'{self.serial:x}'
        f = Frame(fid, pattern, punct)
        self._frames[fid] = f
        self._index[key] = fid
        if fillers:
            self._update_slot_profile(f._binding[1], fillers, alpha=0.0)
        return int(full)

    @staticmethod
    def _pattern(words, supports, frequent):
        pattern = tuple(w if w in supports else SLOT for w in words)
        n = pattern.count(SLOT)
        if (0 < n <= 2 and n < len(pattern)) or (not n and frequent and len(words) <= 2):
            return pattern

    def ingest_text(self, text: str) -> IngestReport:
        return self.ingest_stream(StringIO(text))

    def ingest_stream(self, stream):
        # Bounded candidate counts. Dropping a candidate underestimates its
        # frequency; no rare word can be elevated by somebody else's count.
        counts, diversity, pairs = Counter(), {}, Counter()
        total = accepted = pruned = 0
        for line in _iter_clean_lines(stream):
            for words, punct in phrases(line):
                total += 1
                for word in dict.fromkeys(words):
                    if len(word) > MAX_SUPPORT_LEN:
                        continue
                    if word not in counts and len(counts) == 256:
                        victim = min(counts, key=counts.get)
                        del counts[victim], diversity[victim]
                    counts[word] += 1
                    i = words.index(word)
                    context = words[max(0,i-1):i] + words[i+1:i+2]
                    diversity.setdefault(word, set())
                    if len(diversity[word]) < 3:
                        diversity[word].add(context)
                if len(words) == 2:
                    key = words, punct
                    if key not in pairs and len(pairs) == 256:
                        del pairs[min(pairs, key=pairs.get)]
                    pairs[key] += 1
        support = [w for w,n in counts.most_common() if n >= 8 and len(diversity[w]) >= 2][:64]
        stream.seek(0)
        for line in _iter_clean_lines(stream):
            for words, punct in phrases(line):
                pattern = self._pattern(words, support, pairs[words, punct] >= 16)
                if pattern:
                    accepted += 1
                    pruned += self._add(pattern, punct, words)
        return IngestReport(total, accepted, pruned, len(self))

    def hear(self, samples):
        if self.frozen:
            return
        if type(samples) not in (list, tuple):
            return
        for item in samples[:16]:
            if type(item) not in (tuple, list) or len(item) != 2:
                continue
            words, punct = item
            if (type(words) not in (tuple, list) or not 2 <= len(words) <= MAX_FRAME_LEN or punct not in SIGNS
                    or not all(is_word(w, 64) and w == w.casefold()
                               for w in words)):
                continue
            words = tuple(words)
            supports = set()
            for w in dict.fromkeys(words):
                if len(w) > MAX_SUPPORT_LEN:
                    continue
                # A 64-bit tag, saturating count and context bitmap per cell.
                tag = fingerprint(w)
                idx = tag % len(self.stats)
                cell = self.stats[idx]
                if cell >> 24 != tag:
                    cell = tag << 24
                count = min(255, ((cell >> 16) & 255) + 1)
                mask = (cell & 65535) | (1 << (fingerprint(words) % 16))
                self.stats[idx] = (tag << 24) | (count << 16) | mask
                if count >= 8 and mask.bit_count() >= 3:
                    supports.add(w)
            pattern = self._pattern(words, supports, False)
            if pattern:
                self._add(pattern, punct, words)

    def select(self, plan: SpeechPlan, synaptic=None, extra_tokens=()) -> FrameChoice | None:
        if plan.action not in ACTIONS or not self:
            return None
        msg_tokens = list(dict.fromkeys(
            t for t in (plan.salient_token, *plan.anchors, *extra_tokens)
            if is_word(t)
        ))
        msg_set = set(msg_tokens)
        cand_tokens = list(msg_tokens)
        if synaptic is not None and (msg_tokens or plan.action == 'initiate'):
            hot = []
            for t, i in synaptic.slots.items():
                if (
                    t not in msg_set
                    and is_word(t)
                    and synaptic.gain.data[i] > 1.15
                    and synaptic.heat.data[i] > 1.0
                    and synaptic.obs.data[i] >= 2
                ):
                    hot.append((-(synaptic.gain.data[i] * synaptic.heat.data[i]), t))
            hot.sort()
            cand_tokens.extend(t for _, t in hot[:4])
        tok_gains = [
            float(synaptic.gain.data[synaptic.slots[t]]) if (synaptic is not None and t in synaptic.slots) else 1.0
            for t in cand_tokens
        ]
        n_toks = len(cand_tokens)
        limit = BAND_LIMIT[plan.energy_band]
        target_len, len_pen = BAND_EFFORT[plan.energy_band]
        rng = Random(plan.variant)
        slotless = []
        slotted = []
        jitters = {}
        for f in self._frames.values():
            if len(f.pattern) > limit:
                continue
            n_slots = f.pattern.count(SLOT)
            if n_slots > n_toks:
                continue
            jitters[f.frame_id] = rng.random() * .03
            if n_slots == 0:
                slotless.append(f)
            else:
                slotted.append((f, n_slots))

        choices = []
        for f in slotless:
            rhythm = {'short': len(f.pattern) <= 2, 'pause': f.punct == '…',
                      'question': f.punct == '?'}.get(plan.rhythm, False)
            effort_cost = len_pen * max(0, len(f.pattern) - target_len)
            fresh = realize(f.pattern, f.punct, ()) not in plan.recent_replies
            score = (
                W_ACT * f.action_scores[plan.action]
                + W_FIT * 0.0
                + W_GAIN * (1.0 - 1.0)
                + 0.15 * 0.15
                + .02 * min(f.heat, 2.)
                + .025 * rhythm
                + .04 * (plan.opener == f.pattern[0])
                + jitters[f.frame_id]
                - effort_cost
            )
            choices.append((fresh, score, f, ()))

        if slotted and n_toks:
            flat = []
            for t in cand_tokens:
                flat.extend(self.backend.token_project_form(t, self.d_slot, self.seed).data[:])
            tok_vecs = self.backend.tensor((n_toks, self.d_slot), flat, dtype='F32')
            row_ids = [f._binding[1] for f, _ in slotted]
            out_fit, out_pass = self.backend.broca_slot_score(
                self.slot_proto, self.slot_obs, self.slot_tightness,
                row_ids, tok_vecs, slots=MAX_SLOTS,
            )
            fit_d = out_fit.data
            pass_d = out_pass.data
            for fi, (f, n_slots) in enumerate(slotted):
                rhythm = {'short': len(f.pattern) <= 2, 'pause': f.punct == '…',
                          'question': f.punct == '?'}.get(plan.rhythm, False)
                effort_cost = len_pen * max(0, len(f.pattern) - target_len)
                base_score = (
                    W_ACT * f.action_scores[plan.action]
                    + .02 * min(f.heat, 2.)
                    + .025 * rhythm
                    + .04 * (plan.opener == f.pattern[0])
                    + jitters[f.frame_id]
                    - effort_cost
                )
                s0 = (fi * MAX_SLOTS) * n_toks
                if n_slots == 1:
                    best = None
                    for ti in range(n_toks):
                        if not pass_d[s0 + ti]:
                            continue
                        fit = float(fit_d[s0 + ti])
                        gain = tok_gains[ti]
                        in_msg = 1.0 if cand_tokens[ti] in msg_set else 0.0
                        toks = (cand_tokens[ti],)
                        fresh = realize(f.pattern, f.punct, toks) not in plan.recent_replies
                        score = base_score + W_FIT * fit + W_GAIN * (gain - 1.0) + 0.15 * in_msg
                        cand = (fresh, score, f, toks)
                        if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                            best = cand
                    if best is not None:
                        choices.append(best)
                else:
                    s1 = (fi * MAX_SLOTS + 1) * n_toks
                    best = None
                    for t0 in range(n_toks):
                        if not pass_d[s0 + t0]:
                            continue
                        fit0 = float(fit_d[s0 + t0])
                        g0 = tok_gains[t0]
                        m0 = 1.0 if cand_tokens[t0] in msg_set else 0.0
                        for t1 in range(n_toks):
                            if t1 == t0 or not pass_d[s1 + t1]:
                                continue
                            fit = 0.5 * (fit0 + float(fit_d[s1 + t1]))
                            gain = 0.5 * (g0 + tok_gains[t1])
                            in_msg = 0.5 * (m0 + (1.0 if cand_tokens[t1] in msg_set else 0.0))
                            toks = (cand_tokens[t0], cand_tokens[t1])
                            fresh = realize(f.pattern, f.punct, toks) not in plan.recent_replies
                            score = base_score + W_FIT * fit + W_GAIN * (gain - 1.0) + 0.15 * in_msg
                            cand = (fresh, score, f, toks)
                            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                                best = cand
                    if best is not None:
                        choices.append(best)

        if not choices:
            return None
        if any(c[0] for c in choices):
            choices = [c for c in choices if c[0]]
        if rng.random() < .1:
            bit = 1 << ACTIONS.index(plan.action)
            untried = [c for c in choices if not c[2].tried & bit]
            chosen = rng.choice(untried or choices)
        else:
            chosen = max(choices, key=lambda c: c[1])
        return FrameChoice(chosen[2].frame_id, chosen[2].pattern, chosen[2].punct, chosen[3])

    def spoken(self, choice, action):
        if not self.frozen and choice and choice.frame_id in self._frames:
            f = self._frames[choice.frame_id]
            f.uses += 1
            f.tried |= 1 << ACTIONS.index(action)
            return f.frame_id

    def tick(self):
        if not self.frozen:
            self._frames.store.tick(.995)

    def settle(self, frame_id, action, delta, tokens=()):
        f = self._frames.get(frame_id)
        if self.frozen or f is None or not delta:
            return
        f.action_scores[action] += .25*(delta - f.action_scores[action])
        f.heat = min(20., f.heat + delta) if delta > 0 else f.heat * .65
        if delta > 0 and tokens:
            self._update_slot_profile(f._binding[1], tokens, alpha=ALPHA_POS)

    def dump(self, include_profiles=True):
        frames = list(self._frames.values())
        data = dict(
            version=25,
            serial=self.serial,
            frozen=self.frozen,
            stats=self.stats.copy(),
            frames=[asdict(f) for f in frames],
        )
        if include_profiles:
            d = self.d_slot
            profiles = []
            for f in frames:
                idx = f._binding[1]
                pbase = idx * MAX_SLOTS * d
                sbase = idx * MAX_SLOTS
                protos = [
                    list(self.slot_proto.data[pbase + s * d : pbase + (s + 1) * d])
                    for s in range(MAX_SLOTS)
                ]
                tight = list(self.slot_tightness.data[sbase : sbase + MAX_SLOTS])
                obs = list(self.slot_obs.data[sbase : sbase + MAX_SLOTS])
                profiles.append([protos, tight, obs])
            data['profiles'] = profiles
        return data

    def restore(self, data, tensors=None):
        def check(ok):
            if not ok:
                raise ValueError('invalid BrocaFrames')
        def integer(n, maximum=2**63-1):
            return type(n) is int and 0 <= n <= maximum
        def number(x, lo, hi):
            return type(x) in (int,float) and isfinite(x) and lo <= x <= hi
        check(type(data) is dict and integer(data.get('version')))
        version = data['version']
        check(version in (22, 25))
        expected_keys = {'version', 'serial', 'frozen', 'stats', 'frames'}
        if version == 25 and tensors is None:
            expected_keys.add('profiles')
        check(set(data) == expected_keys and integer(data['serial']))
        check(type(data['frozen']) is bool and type(data['frames']) is list and len(data['frames']) <= self.capacity)
        check(type(data['stats']) is list and len(data['stats']) == 256
              and all(integer(v, 2**88-1) for v in data['stats']))
        self.serial, self.stats, self.frozen = data['serial'], data['stats'], data['frozen']
        for row in data['frames']:
            check(type(row) is dict and set(row) == set(Frame.__dataclass_fields__))
            f = Frame(**row)
            check(type(f.frame_id) is str and re.fullmatch('[1-9a-f][0-9a-f]{0,15}', f.frame_id)
                  and int(f.frame_id,16) <= self.serial and f.frame_id not in self._frames)
            check(type(f.pattern) is list and 2 <= len(f.pattern) <= MAX_FRAME_LEN and f.punct in SIGNS)
            f.pattern = tuple(f.pattern)
            check(all(w == SLOT or (is_word(w, MAX_SUPPORT_LEN) and w == w.casefold()) for w in f.pattern))
            n = f.pattern.count(SLOT)
            check(n < len(f.pattern) and n <= 2 and (n or len(f.pattern) == 2))
            check((f.pattern,f.punct) not in self._index)
            check(integer(f.corpus_freq) and f.corpus_freq and integer(f.uses)
                  and integer(f.tried,31) and number(f.heat,0,20))
            check(type(f.action_scores) is dict and set(f.action_scores) == set(ACTIONS)
                  and all(number(x,-4,4) for x in f.action_scores.values()))
            self._frames[f.frame_id] = f
            self._index[f.pattern,f.punct] = f.frame_id
        self._alloc_profiles()
        if version == 25:
            count = len(self._frames)
            d = self.d_slot
            if tensors is None:
                profiles = data['profiles']
                check(type(profiles) is list and len(profiles) == count)
                for f, prof in zip(self._frames.values(), profiles):
                    check(type(prof) is list and len(prof) == 3)
                    protos, tight, obs = prof
                    check(type(protos) is list and len(protos) == MAX_SLOTS)
                    check(type(tight) is list and len(tight) == MAX_SLOTS)
                    check(type(obs) is list and len(obs) == MAX_SLOTS)
                    idx = f._binding[1]
                    pbase = idx * MAX_SLOTS * d
                    sbase = idx * MAX_SLOTS
                    for s in range(MAX_SLOTS):
                        vec = protos[s]
                        check(type(vec) is list and len(vec) == d and all(type(x) in (int, float) and isfinite(x) for x in vec))
                        check(type(tight[s]) in (int, float) and isfinite(tight[s]) and -1.01 <= tight[s] <= 1.01)
                        check(integer(obs[s], 2**31 - 1))
                        self.slot_proto.data[pbase + s * d : pbase + (s + 1) * d] = vec
                        self.slot_tightness.data[sbase + s] = tight[s]
                        self.slot_obs.data[sbase + s] = obs[s]
            else:
                for key, dst in (
                    ('broca.slot_proto', self.slot_proto),
                    ('broca.slot_tightness', self.slot_tightness),
                    ('broca.slot_obs', self.slot_obs),
                ):
                    check(key in tensors)
                    src = tensors.pop(key)
                    check(src.shape == dst.shape and src.dtype == dst.dtype)
                    start = count * (MAX_SLOTS * d if key.endswith('proto') else MAX_SLOTS) * 4
                    check(not any(src.bytes()[start:]))
                    memmove(dst.raw.data, src.raw.data, src.size * 4)
                for i in range(count):
                    pbase = i * MAX_SLOTS * d
                    sbase = i * MAX_SLOTS
                    for s in range(MAX_SLOTS):
                        check(all(isfinite(x) for x in self.slot_proto.data[pbase + s * d : pbase + (s + 1) * d]))
                        tval = self.slot_tightness.data[sbase + s]
                        check(isfinite(tval) and -1.01 <= tval <= 1.01)
                        check(self.slot_obs.data[sbase + s] >= 0)
