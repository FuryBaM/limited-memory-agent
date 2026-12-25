"""Versioned local snapshots. Receipts never cross the process boundary."""
import json
import os
from dataclasses import asdict, fields
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from dual_v9 import Cell
from .broca import VOCAB
from .contracts import identity, unit
from .memory import Speaker, projection

VERSION = 11


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def save(m, path):
    path = Path(path)
    def layer(table):
        # Preserve insertion order for ties during eviction.
        return [[sid, *node, asdict(c)] for (sid, node), c in table.items()]

    data = dict(version=VERSION, limit=m.limit, clock=m.clock, peak=m.peak,
                seeds=[[*node, c.benefit, c.harm] for node, c in m.priors.items()],
                speakers={sid: {f.name: getattr(s, f.name) for f in fields(Speaker)
                                if f.name != 'pending'} for sid, s in m.speakers.items()},
                fast=layer(m.fast), archive=layer(m.archive))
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
    require(type(data) is dict and set(data) == {
        'version', 'limit', 'clock', 'peak', 'seeds', 'speakers', 'fast', 'archive', 'checksum'})
    integer(data['version'], VERSION, VERSION)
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
        require(type(state) is dict and set(state) == {f.name for f in fields(Speaker)} - {'pending'})
        s = Speaker(**state)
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
    return core
