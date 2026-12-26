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
DEFAULT_CTX_CAP = 1024
ZONE_BONUS = 0.08
CONSOLIDATE_OBS = 5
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


def _phrases_with_case(text):
    cleaned = clean_text(text)
    for match in BREAK.finditer(cleaned):
        raw_words = tuple(WORD.findall(match[1]))
        lower_words = tuple(w.casefold() for w in raw_words)
        if 2 <= len(lower_words) <= MAX_FRAME_LEN and all(len(w) <= 64 for w in lower_words):
            yield lower_words, raw_words, '…' if match[2].startswith('...') else match[2][:1] or '.'


def phrases(text):
    for lower_words, _, punct in _phrases_with_case(text):
        yield lower_words, punct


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
    zone: str = 'plastic'

    @property
    def length_band(self):
        return 'short' if len(self.pattern) <= 3 else 'mid' if len(self.pattern) <= 7 else 'long'

    def utility(self):
        return self.heat + max(self.action_scores.values()) + .01 * log1p(self.corpus_freq)


class BrocaFrames:
    capacity = LIMIT

    def __init__(self, backend=None, d_slot=32, seed=0, capacity=LIMIT, ctx_cap=DEFAULT_CTX_CAP):
        self.capacity = capacity
        self.ctx_cap = ctx_cap
        self.active_limit = self.capacity * 4 // 5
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
        self.slot_ctx_proto = self.backend.tensor((self.capacity, MAX_SLOTS, self.d_slot), dtype='F32')
        self.slot_ctx_tightness = self.backend.tensor((self.capacity, MAX_SLOTS), dtype='F32')
        self.slot_ctx_obs = self.backend.tensor((self.capacity, MAX_SLOTS), dtype='I32')
        self.ctx_vecs = self.backend.tensor((self.ctx_cap, self.d_slot), dtype='F32')
        self.ctx_obs = self.backend.tensor((self.ctx_cap,), dtype='I32')

    def resize(self, new_cap, new_d_slot=None, new_ctx_cap=None, backend=None):
        new_d = self.d_slot if new_d_slot is None else new_d_slot
        new_ctx = self.ctx_cap if new_ctx_cap is None else new_ctx_cap
        if new_cap < self.capacity or new_d < self.d_slot or new_ctx < self.ctx_cap:
            raise ValueError('broca resize only supports growth')
        if backend is not None and backend is not self.backend:
            self.backend = backend
            self._frames.store.backend = backend
        if new_cap == self.capacity and new_d == self.d_slot and new_ctx == self.ctx_cap:
            self._frames.store.grow(new_cap)
            return
        old_d = self.d_slot
        old_ctx = self.ctx_cap
        old_proto, old_tight, old_obs = self.slot_proto, self.slot_tightness, self.slot_obs
        old_cproto, old_ctight, old_cobs = self.slot_ctx_proto, self.slot_ctx_tightness, self.slot_ctx_obs
        old_cv, old_co = self.ctx_vecs, self.ctx_obs
        n_rows = len(self._frames)
        self._frames.store.grow(new_cap)
        self.capacity = new_cap
        self.active_limit = self.capacity * 4 // 5
        self.d_slot = new_d
        self.ctx_cap = new_ctx
        self._alloc_profiles()
        if n_rows:
            for src_p, dst_p in ((old_proto, self.slot_proto), (old_cproto, self.slot_ctx_proto)):
                if new_d == old_d:
                    memmove(dst_p.raw.data, src_p.raw.data, n_rows * MAX_SLOTS * old_d * 4)
                else:
                    for i in range(n_rows):
                        for s in range(MAX_SLOTS):
                            src_base = (i * MAX_SLOTS + s) * old_d
                            dst_base = (i * MAX_SLOTS + s) * new_d
                            dst_p.data[dst_base : dst_base + old_d] = src_p.data[src_base : src_base + old_d]
            for src_t, dst_t in (
                (old_tight, self.slot_tightness),
                (old_obs, self.slot_obs),
                (old_ctight, self.slot_ctx_tightness),
                (old_cobs, self.slot_ctx_obs),
            ):
                memmove(dst_t.raw.data, src_t.raw.data, n_rows * MAX_SLOTS * 4)
        if new_d == old_d:
            memmove(self.ctx_vecs.raw.data, old_cv.raw.data, old_ctx * old_d * 4)
        else:
            for b in range(old_ctx):
                if old_co.data[b] > 0:
                    self.ctx_vecs.data[b * new_d : b * new_d + old_d] = old_cv.data[b * old_d : b * old_d + old_d]
        memmove(self.ctx_obs.raw.data, old_co.raw.data, old_ctx * 4)

    def _swap_zero_profile(self, idx, last_idx):
        d = self.d_slot
        if idx != last_idx:
            src_p = last_idx * MAX_SLOTS * d
            dst_p = idx * MAX_SLOTS * d
            src_s = last_idx * MAX_SLOTS
            dst_s = idx * MAX_SLOTS
            for buf in (self.slot_proto, self.slot_ctx_proto):
                buf.data[dst_p : dst_p + MAX_SLOTS * d] = buf.data[src_p : src_p + MAX_SLOTS * d]
            for buf in (self.slot_tightness, self.slot_obs, self.slot_ctx_tightness, self.slot_ctx_obs):
                buf.data[dst_s : dst_s + MAX_SLOTS] = buf.data[src_s : src_s + MAX_SLOTS]
        end_p = last_idx * MAX_SLOTS * d
        end_s = last_idx * MAX_SLOTS
        zero_p = [0.0] * (MAX_SLOTS * d)
        for buf in (self.slot_proto, self.slot_ctx_proto):
            buf.data[end_p : end_p + MAX_SLOTS * d] = zero_p
        for buf in (self.slot_tightness, self.slot_ctx_tightness):
            buf.data[end_s : end_s + MAX_SLOTS] = [0.0] * MAX_SLOTS
        for buf in (self.slot_obs, self.slot_ctx_obs):
            buf.data[end_s : end_s + MAX_SLOTS] = [0] * MAX_SLOTS

    def _ctx_row(self, token):
        bucket = self.backend.broca_ctx_hash(token, self.ctx_cap, self.seed)
        obs = int(self.ctx_obs.data[bucket])
        return bucket, obs

    def _update_slot_profile(self, row_idx, fillers, alpha=0.0):
        d = self.d_slot
        for s, filler in enumerate(fillers[:MAX_SLOTS]):
            vec = self.backend.token_project_form(filler, d, self.seed)
            self.backend.broca_slot_update(
                self.slot_proto, self.slot_obs, self.slot_tightness, row_idx, s, vec, alpha=alpha
            )
            bucket, c_obs = self._ctx_row(filler)
            if c_obs >= 2:
                cvec = self.backend.tensor(
                    (d,), self.ctx_vecs.data[bucket * d : (bucket + 1) * d], dtype='F32'
                )
                self.backend.broca_slot_update(
                    self.slot_ctx_proto,
                    self.slot_ctx_obs,
                    self.slot_ctx_tightness,
                    row_idx,
                    s,
                    cvec,
                    alpha=alpha,
                )

    def _maybe_consolidate(self, f, force=False):
        if f.zone == 'active':
            return
        idx = f._binding[1]
        has_slots = SLOT in f.pattern
        obs0 = int(self.slot_obs.data[idx * MAX_SLOTS]) if has_slots else f.corpus_freq
        if not force and not (f.corpus_freq >= CONSOLIDATE_OBS and (not has_slots or obs0 >= CONSOLIDATE_OBS)):
            return
        active = [x for x in self._frames.values() if x.zone == 'active']
        if len(active) < self.active_limit:
            f.zone = 'active'
        elif active:
            weakest = min(active, key=Frame.utility)
            if f.utility() > weakest.utility():
                weakest.zone = 'plastic'
                f.zone = 'active'

    def active_count(self):
        return sum(1 for f in self._frames.values() if f.zone == 'active')

    def plastic_count(self):
        return sum(1 for f in self._frames.values() if f.zone != 'active')

    def ctx_filled(self):
        return sum(1 for x in self.ctx_obs.data if x > 0)

    def slot_stats(self, frame_id):
        f = self._frames[frame_id]
        idx = f._binding[1]
        base = idx * MAX_SLOTS
        return (
            tuple(self.slot_obs.data[base : base + MAX_SLOTS]),
            tuple(self.slot_tightness.data[base : base + MAX_SLOTS]),
        )

    def slot_ctx_stats(self, frame_id):
        f = self._frames[frame_id]
        idx = f._binding[1]
        base = idx * MAX_SLOTS
        return (
            tuple(self.slot_ctx_obs.data[base : base + MAX_SLOTS]),
            tuple(self.slot_ctx_tightness.data[base : base + MAX_SLOTS]),
        )

    def score_slot_tokens(self, row_ids, tokens, slots=1):
        """Combined form + distributive context scoring in batch C ABI calls."""
        n_frames = len(row_ids)
        n_toks = len(tokens)
        d = self.d_slot
        if not n_frames or not n_toks:
            shape = (n_frames, n_toks) if slots == 1 else (n_frames, MAX_SLOTS, n_toks)
            return ([0.0] * (n_frames * slots * n_toks)), ([1] * (n_frames * slots * n_toks))
        f_flat = []
        c_flat = []
        tok_ctx_obs = []
        any_ctx = False
        for t in tokens:
            f_flat.extend(self.backend.token_project_form(t, d, self.seed).data[:])
            bucket, c_obs = self._ctx_row(t)
            tok_ctx_obs.append(c_obs)
            if c_obs >= 2:
                any_ctx = True
                c_flat.extend(self.ctx_vecs.data[bucket * d : (bucket + 1) * d])
            else:
                c_flat.extend([0.0] * d)
        f_vecs = self.backend.tensor((n_toks, d), f_flat, dtype='F32')
        f_fit, f_pass = self.backend.broca_slot_score(
            self.slot_proto, self.slot_obs, self.slot_tightness, row_ids, f_vecs, slots=slots
        )
        if not any_ctx:
            return list(f_fit.data), list(f_pass.data)
        c_vecs = self.backend.tensor((n_toks, d), c_flat, dtype='F32')
        c_fit, c_pass = self.backend.broca_slot_score(
            self.slot_ctx_proto, self.slot_ctx_obs, self.slot_ctx_tightness, row_ids, c_vecs, slots=slots
        )
        fd, fp = f_fit.data, f_pass.data
        cd, cp = c_fit.data, c_pass.data
        cobs_d = self.slot_ctx_obs.data
        out_fit = [0.0] * len(fd)
        out_pass = [0] * len(fp)
        for fi, fid in enumerate(row_ids):
            for s in range(slots):
                sc_obs = int(cobs_d[fid * MAX_SLOTS + s])
                base = (fi * slots + s) * n_toks
                for ti in range(n_toks):
                    t_cobs = tok_ctx_obs[ti]
                    k = base + ti
                    if t_cobs >= 2 and sc_obs >= 3:
                        out_fit[k] = 0.55 * float(fd[k]) + 0.45 * float(cd[k])
                        ok = bool(fp[k])
                        if ok and t_cobs >= 3 and sc_obs >= 5 and not cp[k] and float(cd[k]) < -0.15:
                            ok = False
                        out_pass[k] = 1 if ok else 0
                    else:
                        out_fit[k] = float(fd[k])
                        out_pass[k] = int(fp[k])
        return out_fit, out_pass

    def probe(self, word):
        slotted = [f for f in self._frames.values() if SLOT in f.pattern]
        if not slotted:
            return []
        row_ids = [f._binding[1] for f in slotted]
        fit_d, pass_d = self.score_slot_tokens(row_ids, [word], slots=1)
        rows = []
        for fi, f in enumerate(slotted):
            idx = row_ids[fi] * MAX_SLOTS
            obs = int(self.slot_obs.data[idx])
            tight = float(self.slot_tightness.data[idx])
            fl = slot_fit_floor(tight, obs)
            rows.append((f, float(fit_d[fi]), fl, bool(pass_d[fi]), obs, tight))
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
            self._maybe_consolidate(f)
            return 0
        full = len(self) == self.capacity
        if full:
            plastic_pool = [x for x in self._frames.values() if x.zone == 'plastic']
            victim = min(plastic_pool or self._frames.values(), key=Frame.utility)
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
        self._maybe_consolidate(f)
        return int(full)

    @staticmethod
    def _pattern(words, supports, frequent):
        pattern = tuple(w if w in supports else SLOT for w in words)
        n = pattern.count(SLOT)
        if (0 < n <= 2 and n < len(pattern)) or (not n and frequent and len(words) <= 2):
            return pattern

    def ingest_text(self, text: str) -> IngestReport:
        return self.ingest_stream(StringIO(text))

    def _update_context_window(self, words):
        n = len(words)
        for i, w in enumerate(words):
            left = words[i - 1] if i > 0 else ''
            right = words[i + 1] if i + 1 < n else ''
            bucket = self.backend.broca_ctx_hash(w, self.ctx_cap, self.seed)
            self.backend.broca_ctx_update(self.ctx_vecs, self.ctx_obs, bucket, left, right, self.seed)

    def ingest_stream(self, stream):
        # Bounded candidate counts. Dropping a candidate underestimates its
        # frequency; no rare word can be elevated by somebody else's count.
        counts, diversity, pairs = Counter(), {}, Counter()
        noninit_total, noninit_cap = Counter(), Counter()
        total = accepted = pruned = 0
        for line in _iter_clean_lines(stream):
            for words, raw_words, punct in _phrases_with_case(line):
                total += 1
                self._update_context_window(words)
                for pos, (w, rw) in enumerate(zip(words, raw_words)):
                    if pos > 0 and len(w) <= MAX_SUPPORT_LEN:
                        if w not in noninit_total and len(noninit_total) >= 1024:
                            victim_n = min(noninit_total, key=noninit_total.get)
                            del noninit_total[victim_n]
                            noninit_cap.pop(victim_n, None)
                        noninit_total[w] += 1
                        if rw[0].isupper() and any(ch.islower() for ch in rw):
                            noninit_cap[w] += 1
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
        support = [
            w for w, n in counts.most_common()
            if n >= 8
            and len(diversity[w]) >= 2
            and not (noninit_total.get(w, 0) >= 3 and noninit_cap.get(w, 0) / noninit_total[w] >= 0.7)
        ][:64]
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
            self._update_context_window(words)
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
            zone_bonus = ZONE_BONUS if f.zone == 'active' else 0.0
            fresh = realize(f.pattern, f.punct, ()) not in plan.recent_replies
            score = (
                W_ACT * f.action_scores[plan.action]
                + W_FIT * 0.0
                + W_GAIN * (1.0 - 1.0)
                + 0.15 * 0.15
                + .02 * min(f.heat, 2.)
                + .025 * rhythm
                + .04 * (plan.opener == f.pattern[0])
                + zone_bonus
                + jitters[f.frame_id]
                - effort_cost
            )
            choices.append((fresh, score, f, ()))

        if slotted and n_toks:
            row_ids = [f._binding[1] for f, _ in slotted]
            fit_d, pass_d = self.score_slot_tokens(row_ids, cand_tokens, slots=MAX_SLOTS)
            obs_d = self.slot_obs.data
            for fi, (f, n_slots) in enumerate(slotted):
                rhythm = {'short': len(f.pattern) <= 2, 'pause': f.punct == '…',
                          'question': f.punct == '?'}.get(plan.rhythm, False)
                effort_cost = len_pen * max(0, len(f.pattern) - target_len)
                zone_bonus = ZONE_BONUS if f.zone == 'active' else 0.0
                base_score = (
                    W_ACT * f.action_scores[plan.action]
                    + .02 * min(f.heat, 2.)
                    + .025 * rhythm
                    + .04 * (plan.opener == f.pattern[0])
                    + zone_bonus
                    + jitters[f.frame_id]
                    - effort_cost
                )
                row_idx = row_ids[fi]
                conf0 = min(1.0, int(obs_d[row_idx * MAX_SLOTS]) / 5.0)
                s0 = (fi * MAX_SLOTS) * n_toks
                if n_slots == 1:
                    best = None
                    for ti in range(n_toks):
                        if not pass_d[s0 + ti]:
                            continue
                        fit = float(fit_d[s0 + ti]) * conf0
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
                    conf1 = min(1.0, int(obs_d[row_idx * MAX_SLOTS + 1]) / 5.0)
                    s1 = (fi * MAX_SLOTS + 1) * n_toks
                    best = None
                    for t0 in range(n_toks):
                        if not pass_d[s0 + t0]:
                            continue
                        fit0 = float(fit_d[s0 + t0]) * conf0
                        g0 = tok_gains[t0]
                        m0 = 1.0 if cand_tokens[t0] in msg_set else 0.0
                        for t1 in range(n_toks):
                            if t1 == t0 or not pass_d[s1 + t1]:
                                continue
                            fit = 0.5 * (fit0 + float(fit_d[s1 + t1]) * conf1)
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
        if delta > 0:
            if tokens:
                self._update_slot_profile(f._binding[1], tokens, alpha=ALPHA_POS)
            self._maybe_consolidate(f, force=True)

    def dump(self, include_profiles=True):
        frames = list(self._frames.values())
        data = dict(
            version=26,
            serial=self.serial,
            frozen=self.frozen,
            d_slot=self.d_slot,
            ctx_cap=self.ctx_cap,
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
                cprotos = [
                    list(self.slot_ctx_proto.data[pbase + s * d : pbase + (s + 1) * d])
                    for s in range(MAX_SLOTS)
                ]
                ctight = list(self.slot_ctx_tightness.data[sbase : sbase + MAX_SLOTS])
                cobs = list(self.slot_ctx_obs.data[sbase : sbase + MAX_SLOTS])
                profiles.append([protos, tight, obs, cprotos, ctight, cobs])
            data['profiles'] = profiles
            data['ctx'] = [
                [b, int(self.ctx_obs.data[b]), list(self.ctx_vecs.data[b * d : (b + 1) * d])]
                for b in range(self.ctx_cap)
                if self.ctx_obs.data[b] > 0
            ]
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
        check(version in (22, 25, 26))
        expected_keys = {'version', 'serial', 'frozen', 'stats', 'frames'}
        if version == 26:
            expected_keys.update(('d_slot', 'ctx_cap'))
        if version in (25, 26) and tensors is None:
            expected_keys.add('profiles')
        if version == 26 and tensors is None:
            expected_keys.add('ctx')
        check(set(data) == expected_keys and integer(data['serial']))
        if version == 26:
            check(integer(data['d_slot'], 4096) and data['d_slot'] >= 1)
            check(integer(data['ctx_cap'], 1_000_000) and data['ctx_cap'] >= 1)
            self.d_slot = data['d_slot']
            self.ctx_cap = data['ctx_cap']
        check(type(data['frozen']) is bool and type(data['frames']) is list and len(data['frames']) <= self.capacity)
        check(type(data['stats']) is list and len(data['stats']) == 256
              and all(integer(v, 2**88-1) for v in data['stats']))
        self.serial, self.stats, self.frozen = data['serial'], data['stats'], data['frozen']
        frame_fields = set(Frame.__dataclass_fields__) - ({'zone'} if version < 26 else set())
        for row in data['frames']:
            check(type(row) is dict and set(row) == frame_fields)
            f = Frame(**row)
            check(f.zone in ('plastic', 'active'))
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
        if version in (25, 26):
            count = len(self._frames)
            d = self.d_slot
            if tensors is None:
                profiles = data['profiles']
                check(type(profiles) is list and len(profiles) == count)
                expected_prof_len = 6 if version == 26 else 3
                for f, prof in zip(self._frames.values(), profiles):
                    check(type(prof) is list and len(prof) == expected_prof_len)
                    protos, tight, obs = prof[:3]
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
                    if version == 26:
                        cprotos, ctight, cobs = prof[3:6]
                        check(type(cprotos) is list and len(cprotos) == MAX_SLOTS)
                        check(type(ctight) is list and len(ctight) == MAX_SLOTS)
                        check(type(cobs) is list and len(cobs) == MAX_SLOTS)
                        for s in range(MAX_SLOTS):
                            vec = cprotos[s]
                            check(type(vec) is list and len(vec) == d and all(type(x) in (int, float) and isfinite(x) for x in vec))
                            check(type(ctight[s]) in (int, float) and isfinite(ctight[s]) and -1.01 <= ctight[s] <= 1.01)
                            check(integer(cobs[s], 2**31 - 1))
                            self.slot_ctx_proto.data[pbase + s * d : pbase + (s + 1) * d] = vec
                            self.slot_ctx_tightness.data[sbase + s] = ctight[s]
                            self.slot_ctx_obs.data[sbase + s] = cobs[s]
                if version == 26:
                    ctx_rows = data['ctx']
                    check(type(ctx_rows) is list and len(ctx_rows) <= self.ctx_cap)
                    seen_b = set()
                    for entry in ctx_rows:
                        check(type(entry) is list and len(entry) == 3)
                        b, c_obs, cvec = entry
                        check(integer(b, self.ctx_cap - 1) and b not in seen_b)
                        seen_b.add(b)
                        check(integer(c_obs, 2**31 - 1) and c_obs > 0)
                        check(type(cvec) is list and len(cvec) == d and all(type(x) in (int, float) and isfinite(x) for x in cvec))
                        self.ctx_obs.data[b] = c_obs
                        self.ctx_vecs.data[b * d : (b + 1) * d] = cvec
            else:
                pairs_to_load = [
                    ('broca.slot_proto', self.slot_proto, count * MAX_SLOTS * d * 4),
                    ('broca.slot_tightness', self.slot_tightness, count * MAX_SLOTS * 4),
                    ('broca.slot_obs', self.slot_obs, count * MAX_SLOTS * 4),
                ]
                if version == 26:
                    pairs_to_load.extend((
                        ('broca.slot_ctx_proto', self.slot_ctx_proto, count * MAX_SLOTS * d * 4),
                        ('broca.slot_ctx_tightness', self.slot_ctx_tightness, count * MAX_SLOTS * 4),
                        ('broca.slot_ctx_obs', self.slot_ctx_obs, count * MAX_SLOTS * 4),
                        ('broca.ctx_vecs', self.ctx_vecs, None),
                        ('broca.ctx_obs', self.ctx_obs, None),
                    ))
                for key, dst, tail_start in pairs_to_load:
                    check(key in tensors)
                    src = tensors.pop(key)
                    check(src.shape == dst.shape and src.dtype == dst.dtype)
                    if tail_start is not None:
                        check(not any(src.bytes()[tail_start:]))
                    memmove(dst.raw.data, src.raw.data, src.size * 4)
                for i in range(count):
                    pbase = i * MAX_SLOTS * d
                    sbase = i * MAX_SLOTS
                    for s in range(MAX_SLOTS):
                        check(all(isfinite(x) for x in self.slot_proto.data[pbase + s * d : pbase + (s + 1) * d]))
                        tval = self.slot_tightness.data[sbase + s]
                        check(isfinite(tval) and -1.01 <= tval <= 1.01)
                        check(self.slot_obs.data[sbase + s] >= 0)
                        if version == 26:
                            check(all(isfinite(x) for x in self.slot_ctx_proto.data[pbase + s * d : pbase + (s + 1) * d]))
                            ctval = self.slot_ctx_tightness.data[sbase + s]
                            check(isfinite(ctval) and -1.01 <= ctval <= 1.01)
                            check(self.slot_ctx_obs.data[sbase + s] >= 0)
                if version == 26:
                    for b in range(self.ctx_cap):
                        check(self.ctx_obs.data[b] >= 0)
                        if self.ctx_obs.data[b] > 0:
                            check(all(isfinite(x) for x in self.ctx_vecs.data[b * d : (b + 1) * d]))
