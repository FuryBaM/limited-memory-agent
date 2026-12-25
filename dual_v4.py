"""ABA comparison: arbitration during joint toxicity and archive impact."""
import argparse
import csv
import random
from dataclasses import dataclass
from math import sqrt
from multiprocessing import Pool
from pathlib import Path

from adaptation import rates, PHASES
from adaptive import INTERVAL, probe, retention, snapshot
from dual_v2 import Archive
from dual_v3 import DualV3, rank
from experiment import Cell, canonical, moves, train_game


@dataclass(slots=True)
class Evidence(Cell):
    updates: int = 0
    impact: float = 0.0


def priority(cell):
    return cell.impact, *rank(cell)


class ImpactArchive(Archive):
    cell_type = Evidence

    def refresh(self, state):
        # Count physical moves (including symmetric ones) under uniform play.
        mapping = canonical(state)[1]
        options = [self.index.get((state, mapping[a])) for a in moves(state)]
        values = [c.value if c else 0.0 for c in options]
        mean = sum(values) / len(values)
        for cell in options:
            if cell is not None:
                advantage = max(0.0, cell.value - mean)
                cell.impact = advantage * sqrt(cell.updates / (cell.updates + 2))

    def eviction_index(self):
        return min(range(len(self.slots)), key=lambda j: priority(self.slots[j]))

    def learn(self, board, action, reward):
        key = self.key(board, action)
        old_state = None
        if key not in self.index and len(self.index) == len(self.slots):
            old_state = self.slots[self.eviction_index()].state
        super().learn(board, action, reward)
        self.index[key].updates += 1
        if old_state is not None and old_state != key[0]:
            self.refresh(old_state)
        self.refresh(key[0])


def joint(mem):
    return mem.toxic(mem.fast) and mem.toxic(mem.long)


class AntiDeadlock(DualV3):
    def source(self, state, mapping, actions):
        if joint(self):
            # Only the less surprising layer gets a vote. No second fallback.
            layer = self.short if self.fast.surprise <= self.long.surprise else self.long.index
            return layer if any((state, mapping[a]) in layer for a in actions) else {}
        return super().source(state, mapping, actions)


class ValueMemory(AntiDeadlock):
    archive_type = ImpactArchive

    def expand_fast(self):
        size = len(self.long.slots)
        full = len(self.long.index) == size
        super().expand_fast()
        if full and len(self.long.slots) < size:
            self.long.refresh(self.removed_state)

    def compression_index(self):
        i = self.long.eviction_index()
        self.removed_state = self.long.slots[i].state
        return i


class AdaptiveFloor(ValueMemory):
    threshold = 0.42

    def update_floor(self):
        keep = sum(c.impact >= self.threshold for c in self.long.index.values())
        self.min_archive = max(40, min(100, keep))

    def promote(self, key, value):
        super().promote(key, value)
        self.update_floor()

    def expand_fast(self):
        size = len(self.long.slots)
        super().expand_fast()
        if len(self.long.slots) != size:
            self.update_floor()


CONFIGS = {
    'v4_antideadlock_core60': (AntiDeadlock, 60),
    'v4_value_core60': (ValueMemory, 60),
    'v4_value_core80': (ValueMemory, 80),
    'v4_adaptive_floor': (AdaptiveFloor, 60),
    'v3_elastic_core60': (DualV3, 60),
    'v3_elastic_core80': (DualV3, 80),
}


def build(policy, seed):
    cls, floor = CONFIGS[policy]
    mem = cls(seed, 60, floor)
    if isinstance(mem, AdaptiveFloor):
        mem.update_floor()
    return mem


def core_snapshot(mem, cohort):
    order = priority if isinstance(mem, ValueMemory) else rank
    records = [r for r in cohort if r[0] == 'long']
    return sorted(records, key=lambda r: order(r[2]), reverse=True)[:mem.min_archive]


def run(config):
    policy, seed, length = config
    rng = random.Random(seed)
    mem = build(policy, seed + 1000000)
    rows, trace, probes, episodes = [], [], [], []
    cohort, core = [], []
    meta = dict(policy=policy, seed=seed)
    for i, phase in enumerate(PHASES):
        if phase == 'B':
            cohort = snapshot(mem)
            core = core_snapshot(mem, cohort)
        for t in range(length + 1):
            games = i * length + t
            if t:
                active = phase == 'A2' and joint(mem)
                if active:
                    if not episodes or episodes[-1]['end'] != t-1:
                        episodes.append(dict(**meta, start=t, end=t, duration=0, moves=0,
                                             fast=0, archive=0, unknown=0, explore=0))
                    before = mem.counts.copy()
                train_game(mem, rng, 1 if games % 2 else -1, misere=phase == 'B')
                if active:
                    event = episodes[-1]
                    event['end'] = t
                    event['duration'] += 1
                    event['moves'] += mem.counts['total'] - before['total']
                    for k in ('fast','archive','unknown'):
                        event[k] += mem.counts[k] - before[k]
                    event['explore'] = event['moves'] - sum(event[k] for k in ('fast','archive','unknown'))
            if t % 25 and t != length:
                continue
            info = dict(**meta, phase=phase, games=games, elapsed=t)
            trace.append(dict(**info, fast=len(mem.short), archive=len(mem.long.index),
                              cap_fast=len(mem.fast.slots), cap_archive=len(mem.long.slots),
                              floor=mem.min_archive, joint=int(joint(mem)), **mem.interval()))
            if t % INTERVAL and t != length and not (phase == 'A2' and t in (25,50,100)):
                continue
            w,d,l = rates(mem, phase == 'B')
            stats = retention(mem, cohort)
            hot = retention(mem, core)
            rows.append(dict(**info, win_pct=w, draw_pct=d, loss_pct=l, joint=int(joint(mem)),
                             floor=mem.min_archive, archive_n=stats['long_a_count'],
                             archive_pct=stats['long_survival_pct'],
                             archive_same_pct=stats['long_same_value_pct'], core_n=hot['long_a_count'],
                             core_pct=hot['long_survival_pct'], core_same_pct=hot['long_same_value_pct']))
        if phase == 'B':
            probes = [dict(policy=policy, **r) for r in probe(mem, phase, seed)]
    return rows, trace, probes, episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--length', type=int, default=10000)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=Path('v4'))
    args = parser.parse_args()
    if min(args.length, args.seeds, args.workers) < 1:
        parser.error('positive values required')
    args.output.mkdir(exist_ok=True, parents=True)
    jobs = [(p, seed, args.length) for seed in range(args.seeds) for p in CONFIGS]
    tables = {'games': [], 'trace': [], 'probe': [], 'episodes': []}
    with Pool(args.workers) as pool:
        for result in pool.imap(run, jobs):
            for table, records in zip(tables.values(), result):
                table.extend(records)
    for name, rows in tables.items():
        with (args.output / (name+'.csv')).open('w', newline='') as stream:
            fields = rows[0].keys() if rows else 'policy seed start end duration moves fast archive unknown explore'.split()
            out = csv.DictWriter(stream, fields, lineterminator='\n')
            out.writeheader()
            for row in rows:
                out.writerow({k: round(v, 6) if isinstance(v, float) else v for k,v in row.items()})


if __name__ == '__main__':
    main()
