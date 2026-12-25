"""Toxicity filtering and elastic capacity in a symmetry-only ABA experiment."""
import argparse
import csv
import random
from multiprocessing import Pool
from pathlib import Path

from adaptation import PHASES, rates
from adaptive import INTERVAL, create, probe, retention, snapshot
from dual_v2 import DualV2
from experiment import canonical, moves, train_game

CONFIGS = {
    'v3_nofallback_80_120': (80, None),
    'v3_nofallback_100_100': (100, None),
    'v3_elastic_core80': (60, 80),
    'v3_elastic_core60': (60, 60),
}
POLICIES = (*CONFIGS, 'v2_80_120', 'surprise_adaptive')


def rank(cell):
    # Stable tie break independent of the physical order of slots.
    return cell.heat, cell.state, cell.action


class DualV3(DualV2):
    fast_sizes = (60, 80, 100)
    toxic_threshold = 0.90

    def __init__(self, seed, fast_size, min_archive=None):
        super().__init__(seed, fast_size)
        if (fast_size, min_archive) not in CONFIGS.values():
            raise ValueError('unsupported split')
        self.min_archive = min_archive
        self.min_fast = fast_size
        self.expanded = False

    def toxic(self, layer):
        return len(layer.errors) >= 50 and layer.surprise > self.toxic_threshold

    def source(self, state, mapping, actions):
        layers = (self.fast, self.long)
        if self.long.surprise < self.fast.surprise:
            layers = layers[::-1]
        for layer in layers:
            if not self.toxic(layer) and any((state, mapping[a]) in layer.index for a in actions):
                return layer.index
        return {}

    def touch(self, board, action):
        super().touch(board, action)
        state, mapping = canonical(board)
        if (not self.source(state, mapping, moves(board)) and
                super().source(state, mapping, moves(board))):
            self.counts['blocked'] += 1

    def check_budget(self):
        f, a = len(self.fast.slots), len(self.long.slots)
        if (f + a != 200 or f < self.min_fast or a < (self.min_archive or 200-self.min_fast)
                or len(self.short) > f or len(self.long.index) > a):
            raise RuntimeError('memory budget exceeded')

    def compression_index(self):
        slots = self.long.slots
        return min(range(len(slots)), key=lambda j: rank(slots[j]))

    def expand_fast(self):
        if (not self.min_archive or self.expanded or len(self.short) < len(self.fast.slots)
                or len(self.long.slots) <= self.min_archive or not self.toxic(self.long)
                or self.long.surprise <= self.fast.surprise + 0.10):
            return
        slots = self.long.slots
        if len(self.long.index) == len(slots):
            i = self.compression_index()
            cell = slots[i]
            del self.long.index[cell.state, cell.action]
            slots[i] = slots[-1]
            self.long.evictions += 1
        # Release capacity before allocating it. No transient 201st cell.
        slots.pop()
        self.fast.slots.append(None)
        self.expanded = True
        self.check_budget()

    def learn_key(self, key, reward):
        if self.min_archive and key not in self.short:
            self.expand_fast()
        super().learn_key(key, reward)
        self.check_budget()

    def promote(self, key, value):
        self.fast.remove(key)
        if (self.min_archive and self.long.surprise < self.fast.surprise
                and len(self.fast.slots) > self.min_fast and key not in self.long.index
                and len(self.long.index) == len(self.long.slots)):
            # The just-consolidated fast entry freed a slot.
            self.fast.slots.pop()
            self.long.slots.append(None)
            self.check_budget()
        self.long.learn(*key, value)
        self.promotions += 1
        self.check_budget()

    def finish_game(self):
        super().finish_game()
        self.expanded = False

    def interval(self):
        blocked = self.counts['blocked']
        return dict(**super().interval(), blocked_moves=blocked)


def build(policy, seed):
    if policy == 'v2_80_120':
        return DualV2(seed, 80)
    if policy == 'surprise_adaptive':
        return create(policy, seed)
    return DualV3(seed, *CONFIGS[policy])


def hot_core(mem, cohort):
    # Observer only. No key list or phase information goes to the agent.
    if not getattr(mem, 'min_archive', None):
        return []
    archive = [r for r in cohort if r[0] == 'long']
    return sorted(archive, key=lambda r: rank(r[2]), reverse=True)[:mem.min_archive]


def run(config):
    policy, seed, length = config
    rng = random.Random(seed)
    mem = build(policy, seed + 1000000)
    dual = isinstance(mem, DualV2)
    rows, trace, probes, cohort, core = [], [], [], [], []
    for i, phase in enumerate(PHASES):
        if phase == 'B':
            cohort = snapshot(mem)
            core = hot_core(mem, cohort)
        for t in range(length + 1):
            games = length*i + t
            if t:
                train_game(mem, rng, 1 if games % 2 else -1, misere=phase == 'B')
            if t % 25 and t != length:
                continue
            meta = dict(policy=policy, seed=seed, phase=phase, games=games, elapsed=t)
            if dual:
                interval = mem.interval()
                interval.setdefault('blocked_moves', 0)
                trace.append(dict(**meta, fast=len(mem.short), archive=len(mem.long.index),
                                  cap_fast=len(mem.fast.slots), cap_archive=len(mem.long.slots),
                                  **interval))
            if t % INTERVAL and t != length and not (phase == 'A2' and t in (25, 50, 100)):
                continue
            w, d, l = rates(mem, phase == 'B')
            stats = retention(mem, cohort)
            hot = retention(mem, core)
            rows.append(dict(**meta, win_pct=w, draw_pct=d, loss_pct=l,
                             archive_n=stats['long_a_count'], archive_pct=stats['long_survival_pct'],
                             archive_same_pct=stats['long_same_value_pct'], core_n=hot['long_a_count'],
                             core_pct=hot['long_survival_pct'], core_same_pct=hot['long_same_value_pct']))
        if phase == 'B' and dual:
            probes = [dict(policy=policy, **r) for r in probe(mem, phase, seed)]
    return rows, trace, probes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--length', type=int, default=10000)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=Path('v3'))
    args = parser.parse_args()
    if min(args.length, args.seeds, args.workers) < 1:
        parser.error('positive values required')
    args.output.mkdir(exist_ok=True, parents=True)
    configs = [(p, seed, args.length) for seed in range(args.seeds) for p in POLICIES]
    tables = {'games': [], 'trace': [], 'probe': []}
    with Pool(args.workers) as pool:
        for result in pool.imap(run, configs):
            for table, records in zip(tables.values(), result):
                table.extend(records)
    for name, rows in tables.items():
        with (args.output / (name + '.csv')).open('w', newline='') as stream:
            out = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
            out.writeheader()
            for row in rows:
                out.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == '__main__':
    main()
