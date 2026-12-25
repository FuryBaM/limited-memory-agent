"""Versioned local snapshots. Receipts never cross the process boundary."""
import json
import os
import re
from dataclasses import asdict, fields
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from dual_v9 import Cell
from .broca import VOCAB
from .contracts import identity, unit
from .field import ACTIVE_LIMIT, DEFAULT_REGEN, EFFORT, TOTAL_LIMIT, Parameter
from .memory import Speaker, projection

from . import legacy, regulation
from .signals import valid_context
from .lexicon import Association, CAPACITY, BANDS, valid_token
from .habits import LIMIT, Habit, valid_key

VERSION = 18


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def save(m, field, path, lexicon, habits, regulator):
    path = Path(path)
    def layer(table):
        # Preserve insertion order for ties during eviction.
        return [[sid, *node, asdict(c)] for (sid, node), c in table.items()]

    has_voice = bool(habits) or habits.frozen != field.frozen
    data = dict(version=VERSION, limit=m.limit, clock=m.clock, peak=m.peak,
                seeds=[[*node, c.benefit, c.harm] for node, c in m.priors.items()],
                speakers={sid: {f.name: getattr(s, f.name) for f in fields(Speaker)
                                if f.name not in ('pending', 'pending_turn', 'recent_replies', 'contact')} for sid, s in m.speakers.items()},
                fast=layer(m.fast), archive=layer(m.archive))
    data['field'] = dict(seed=field.seed, frozen=field.frozen, plastic_frozen=field.plastic_frozen, parameters=[
        [context, action, asdict(param)]
        for table in (field.active, field.plastic)
        for (context, action), param in table.items()])
    # Keep writing the compatible V14 representation if no new metadata is needed.
    if has_voice or field.encounters or field.energy != 1. or field.regen != DEFAULT_REGEN:
        data['field'].update(pruned=field.pruned, energy=field.energy, regen=field.regen,
                             encounters=field.encounters, skipped=field.skipped, energy_sum=field.energy_sum)
    elif field.pruned or legacy.report(field).scores:
        data['version'] = 15
        data['field']['pruned'] = field.pruned
    else:
        data['version'] = 14
    if has_voice:
        data['habits'] = [[key, asdict(h)] for key, h in habits.entries.items()]
        data['habits_frozen'] = habits.frozen
    if data['version'] == VERSION:
        if has_voice or lexicon or any(isinstance(k, tuple) and k[-1] in BANDS
                                      for k, _, _ in data['field']['parameters']):
            data['version'] = VERSION if has_voice else 17
            data['assoc'] = [[token, asdict(entry)] for token, entry in lexicon.entries.items()]
        else:
            data['version'] = 16
    # Version the independent extension without renumbering memory/field formats.
    if regulator or regulator.changes or not regulator.enabled:
        data['self_regulation'] = dict(
            version=20, enabled=regulator.enabled, streak=regulator.streak,
            changes=regulator.changes,
            slots=[[ctx, axis, asdict(slot)] for (ctx, axis), slot in regulator.slots.items()])
        for sid, speaker in m.speakers.items():
            if speaker.contact is not None:
                data['speakers'][sid]['contact'] = speaker.contact
    data['checksum'] = sha256(encode(data)).hexdigest()
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(encode(data))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def require(ok):
    if not ok:
        raise ValueError('invalid snapshot')


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs))
    return obj


def integer(x, low=0, high=2**63-1):
    require(type(x) is int and low <= x <= high)


def node(name, value):
    require(type(name) is str and projection(name, value) is not None)
    return projection(name, value)


def load(cls, path):
    try:
        data = json.loads(Path(path).read_bytes(), object_pairs_hook=unique)
        return restore(cls, data)
    except (TypeError, KeyError, OverflowError, RecursionError, ValueError) as exc:
        raise ValueError(f'invalid SocialCore snapshot ({exc})') from exc


def restore(cls, data):
    require(type(data) is dict)
    version = data['version']
    integer(version, 11, VERSION)
    extra = {'field'} if version >= 13 else set()
    if 'self_regulation' in data:
        extra.add('self_regulation')
        block = data['self_regulation']
        require(type(block) is dict and set(block) == {'version','enabled','streak','changes','slots'})
        integer(block['version'], 20, 20)
        require(type(block['enabled']) is bool)
        integer(block['streak'], 0, 8)
        integer(block['changes'], 0, data['clock'])
        require(type(block['slots']) is list and len(block['slots']) <= regulation.LIMIT)
    if version >= 18:
        extra.update(('habits', 'habits_frozen'))
        require(type(data['habits']) is list and len(data['habits']) <= LIMIT)
        require(type(data['habits_frozen']) is bool)
    if version >= 17:
        extra.add('assoc')
        require(type(data['assoc']) is list and len(data['assoc']) <= CAPACITY)
    require(set(data) == extra | {
        'version', 'limit', 'clock', 'peak', 'seeds', 'speakers', 'fast', 'archive', 'checksum'})
    integer(data['limit'], 1, 200)
    integer(data['clock'])
    require(type(data['speakers']) is dict)
    used = len(VOCAB) + 2 * len(data['speakers'])
    for key in ('seeds', 'fast', 'archive'):
        require(type(data[key]) is list)
        used += len(data[key])
    # Reserve the scratch slot before constructing any live records.
    integer(data['peak'], used + bool(data['speakers']), data['limit'])
    require(data.pop('checksum') == sha256(encode(data)).hexdigest())

    seeds = {}
    for row in data['seeds']:
        require(type(row) is list)
        name, value, b, h = row
        unit(b)
        unit(h)
        seeds[node(name, value)] = b, h
    require(len(seeds) == len(data['seeds']))
    core = cls(limit=data['limit'], seeds=seeds)
    m = core.memory
    m.clock, m.peak = data['clock'], data['peak']
    for sid, state in data['speakers'].items():
        identity(sid)
        excluded = {'pending', 'pending_turn', 'recent_replies'}
        if 'self_regulation' not in data or 'contact' not in state:
            excluded.add('contact')
        else:
            unit(state['contact'])
        if version < 13:
            excluded.add('last_context')
        require(type(state) is dict and set(state) == {f.name for f in fields(Speaker)} - excluded)
        s = Speaker(**state)
        require(s.last_context is None or re.fullmatch('[0-9a-f]{32}', s.last_context))
        for x in (s.trust, s.harm, s.benefit, s.fast_error, s.archive_error, s.surprise):
            unit(x)
        integer(s.turns, 1, m.clock)
        integer(s.streak, 0, s.turns)
        require(type(s.locked) is bool and type(s.cold) is bool and (not s.locked or s.cold))
        m.speakers[sid] = s
    require(sum(s.turns for s in m.speakers.values()) == m.clock)
    for key, table in [('fast', m.fast), ('archive', m.archive)]:
        for row in data[key]:
            require(type(row) is list)
            sid, name, value, state = row
            owner = m.speakers[sid]
            require(key != 'fast' or not owner.locked)
            require(type(state) is dict and set(state) == {f.name for f in fields(Cell)})
            c = Cell(**state)
            integer(c.outcome, 0, 0)
            integer(c.n, 8 if key == 'archive' else 1, owner.turns)
            integer(c.last, 1, m.clock)
            require(type(c.heat) in (float, int) and 1 <= c.heat <= 12)
            for x in (c.benefit, c.harm, c.surprise):
                unit(x)
            table[sid, node(name, value)] = c
        require(len(table) == len(data[key]))
    m.check()
    if version >= 13:
        restore_field(core.field, data['field'], version)
        require(core.field.encounters <= m.clock)
    if version >= 17:
        for token, state in data['assoc']:
            require(valid_token(token) and token not in core.lexicon.entries)
            require(type(state) is dict and set(state) == {f.name for f in fields(Association)})
            entry = Association(**state)
            integer(entry.hits, 1, m.clock)
            integer(entry.signed_hits, 0, entry.hits)
            for value, lo, hi in ((entry.heat, 0, 100), (entry.expected_delta, -2, 2),
                                  (entry.variance, 0, 4), (entry.consistency, -1, 1)):
                require(type(value) in (int, float) and lo <= value <= hi)
            core.lexicon._entries[token] = entry
    core.habits.frozen = data.get('habits_frozen', core.field.frozen)
    if version >= 18:
        for key, state in data['habits']:
            require(valid_key(key) and key not in core.habits.entries)
            require(type(state) is dict and set(state) == {'score', 'heat', 'hits'})
            habit = Habit(**state)
            integer(habit.hits, 1, m.clock)
            require(type(habit.score) in (int, float) and -4 <= habit.score <= 4)
            require(type(habit.heat) in (int, float) and 0 <= habit.heat <= 20)
            core.habits._entries[key] = habit
    if 'self_regulation' in data:
        restore_regulation(core.self_regulation, data['self_regulation'], m.clock)
    return core


def restore_regulation(regulator, block, clock):
    regulator.streak = block['streak']
    regulator.enabled = block['enabled']
    regulator.changes = block['changes']
    bands = regulation.BANDS, regulation.STRESS, regulation.BANDS, regulation.ASSOC
    for ctx, axis, row in block['slots']:
        require(type(ctx) is list and len(ctx) == 4 and all(x in b for x,b in zip(ctx, bands)))
        key = tuple(ctx), axis
        require(axis in regulation.BOUNDS and key not in regulator.slots)
        require(type(row) is dict and set(row) == {f.name for f in fields(regulation.Slot)})
        slot = regulation.Slot(**row)
        integer(slot.observations, 1, clock)
        integer(slot.last_probe, -1, 1)
        integer(slot.evidence, -1, 1)
        lo, hi = regulation.BOUNDS[axis]
        require(type(slot.offset) in (int,float) and lo <= slot.offset <= hi)
        require(type(slot.heat) in (int,float) and 0 <= slot.heat <= 20)
        regulator._slots[key] = slot


def restore_field(field, data, version):
    keys = {'seed', 'frozen', 'plastic_frozen', 'parameters'}
    if version >= 15:
        keys.add('pruned')
    if version >= 16:
        keys.update(('energy', 'regen', 'encounters', 'skipped', 'energy_sum'))
    require(type(data) is dict and set(data) == keys)
    if version >= 16:
        unit(data['energy'])
        unit(data['regen'])
        integer(data['encounters'])
        integer(data['skipped'], 0, data['encounters'])
        require(type(data['energy_sum']) in (int, float) and
                0 <= data['energy_sum'] <= data['encounters'])
        if data['encounters']:
            require(data['energy'] <= data['energy_sum'] <= data['encounters'] - 1 + data['energy'])
        for name in ('energy', 'regen', 'encounters', 'skipped', 'energy_sum'):
            setattr(field, name, data[name])
    if version >= 15:
        integer(data['pruned'])
        field.pruned = data['pruned']
    integer(data['seed'])
    require(type(data['frozen']) is bool)
    require(type(data['plastic_frozen']) is bool)
    field.plastic_frozen = data['plastic_frozen']
    field.seed, field.frozen = data['seed'], data['frozen']
    rows = data['parameters']
    require(type(rows) is list and len(rows) <= TOTAL_LIMIT)
    for row in rows:
        require(type(row) is list and len(row) == 3)
        context, action, state = row
        require(action in EFFORT)
        if version >= 16 and type(context) is list:
            if version >= 17 and len(context) == 6 and context[-1] in BANDS:
                require('*' not in context and valid_context(context[:4])
                        and re.fullmatch('[0-9a-f]{32}', context[4]))
            else:
                require(valid_context(context))
            context = tuple(context)
        else:
            require(re.fullmatch('[0-9a-f]{32}', context))
        require(type(state) is dict and set(state) == {'weight', 'heat', 'zone', 'age'})
        p = Parameter(**state)
        integer(p.age)
        require(type(p.weight) in (int, float) and -4 <= p.weight <= 4)
        require(type(p.heat) in (int, float) and 0 <= p.heat <= 12)
        require(p.zone in field._zones)
        if p.zone == 'active':
            require(len(field.active) < ACTIVE_LIMIT)
        elif version == 13:
            require(len(field.plastic) < 200)
        key = context, action
        require(field._get(key) is None)
        field._zones[p.zone][key] = p
