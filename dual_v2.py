"""Trust arbitration in a symmetry-only, fixed-budget A/B/A experiment."""
import argparse
import csv
import random
from collections import ChainMap, Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from adaptation import PHASES, rates
from adaptive import (Dual, Recent, Surprise, INTERVAL, probe, retention,
                      run_with_probes, snapshot)
from experiment import canonical, moves, train_game

SPLITS = {'v2_80_120': 80, 'v2_100_100': 100}
POLICIES = (*SPLITS, 'surprise_adaptive', 'oracle_reset', 'dual_memory')


class Fast(Surprise):
    cell_type = Recent

    def remove(self, key):
        # Memory.learn expects a densely packed prefix of live cells.
        cell = self.index.pop(key)
        last = len(self.index)
        self.slots[self.slots.index(cell)] = self.slots[last]
        self.slots[last] = None


class Archive(Surprise):
    def cooling_factor(self):
        return 0.95


class DualV2(Dual):
    fast_sizes = (80, 100)
    archive_type = Archive

    def __init__(self, seed, fast_size, *, fill_empty=True):
        self.fill_empty = fill_empty
        if fast_size not in self.fast_sizes:
            raise ValueError(f'expected fast slots in {self.fast_sizes}')
        self.fast = Fast(seed, True, fast_size)
        self.long = self.archive_type(seed + 1, False, 200 - fast_size)
        # Canonicalize once outside both layers.
        self.fast.symmetry = self.long.symmetry = False
        self.short = self.fast.index
        self.index = ChainMap(self.short, self.long.index)
        self.promotions = 0
        self.counts = Counter()

    @property
    def explore(self):
        return self.fast.explore

    @property
    def locked(self):
        return len(self.long.errors) >= 50 and (
            self.long.surprise > 0.50 or self.long.surprise > self.fast.surprise + 0.10)

    def source(self, state, mapping, actions):
        first, second = self.short, self.long.index
        if self.long.surprise < self.fast.surprise:
            first, second = second, first
        for layer in (first, second):
            if any((state, mapping[a]) in layer for a in actions):
                return layer
        return {}

    def touch(self, board, action):
        # Only training calls touch. An unknown action can still be a deliberate
        # choice when the selected layer predicts losses for other moves.
        state, mapping = canonical(board)
        layer = self.source(state, mapping, moves(board))
        if not layer:
            self.counts['unknown'] += 1
            return
        self.counts['fast' if layer is self.short else 'archive'] += 1
        cell = layer.get((state, mapping[action]))
        if cell is not None:
            cell.heat += 1

    def update_game(self, trajectory, reward):
        keys = [self.key(board, action) for board, action in trajectory]
        self.counts['total'] += len(keys)
        for layer in (self.fast, self.long):
            layer.observe(keys, reward)
        self.counts['locked'] += int(self.locked)
        self.counts['games'] += 1
        for key in keys:
            self.learn_key(key, reward)

    def learn_key(self, key, reward):
        cell = self.short.get(key)
        if cell is not None:
            err = abs(reward - cell.value)
            cell.confirmations = cell.confirmations + 1 if err <= 0.35 else 0
        self.fast.learn(*key, reward)
        # Cold start: a vacant slot can accept a new key without overwriting
        # any protected archive record, even if a few keys dominate the sample.
        vacant = (self.fill_empty and len(self.long.index) < len(self.long.slots)
                  and key not in self.long.index)
        if cell is not None and cell.confirmations >= 2 and (not self.locked or vacant):
            self.promote(key, cell.value)

    def promote(self, key, value):
        self.fast.remove(key)
        self.long.learn(*key, value)
        self.promotions += 1

    def learn(self, board, action, reward):
        self.learn_key(self.key(board, action), reward)

    def finish_game(self):
        self.fast.finish_game()
        self.long.finish_game()

    def interval(self):
        c = self.counts
        c['explore'] = c['total'] - c['fast'] - c['archive'] - c['unknown']
        stats = dict(surprise_fast=self.fast.surprise, surprise_archive=self.long.surprise,
                     fast_window=len(self.fast.errors), archive_window=len(self.long.errors),
                     moves=c['total'], locked_pct=100*c['locked']/c['games'] if c['games'] else None)
        for name in ('fast', 'archive', 'unknown', 'explore'):
            stats[name + '_moves'] = c[name]
            stats[name + '_pct'] = 100*c[name]/c['total'] if c['total'] else None
        c.clear()
        return stats


def run(config, *, fill_empty=True):
    policy, seed, length = config
    if policy not in SPLITS:
        rows, probes = run_with_probes(config)
        return rows, [], [dict(policy=policy, **r) for r in probes if r['phase'] == 'B']
    mem = DualV2(seed + 1000000, SPLITS[policy], fill_empty=fill_empty)
    rng = random.Random(seed)
    rows, trace, probes, cohort = [], [], [], []
    for i, phase in enumerate(PHASES):
        if phase == 'B':
            cohort = snapshot(mem)
        for elapsed in range(length + 1):
            games = i * length + elapsed
            if elapsed:
                train_game(mem, rng, 1 if games % 2 else -1, misere=phase == 'B')
            if elapsed % 25 and elapsed != length:
                continue
            info = dict(policy=policy, seed=seed, phase=phase, games=games, elapsed=elapsed)
            # Extra frozen checks resolve changes inside the first 500 games.
            early = rates(mem, phase == 'B')[0] if elapsed <= 500 else None
            trace.append(dict(**info, early_win_pct=early, **mem.interval()))
            if elapsed % INTERVAL and elapsed != length:
                continue
            w, d, l = rates(mem, phase == 'B')
            rows.append(dict(**info, win_pct=w, draw_pct=d, loss_pct=l, explore=mem.explore,
                             short_used=len(mem.short), long_used=len(mem.long.index),
                             used=len(mem.short) + len(mem.long.index),
                             promotions=mem.promotions, **retention(mem, cohort)))
        if phase == 'B':
            probes = [dict(policy=policy, **r) for r in probe(mem, phase, seed)]
    return rows, trace, probes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--length', type=int, default=10000)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=Path('v2'))
    parser.add_argument('--pilot', action='store_true', help='use only the 50-observation exception')
    args = parser.parse_args()
    if min(args.length, args.seeds, args.workers) < 1:
        parser.error('positive values required')
    args.output.mkdir(exist_ok=True, parents=True)
    configs = [(p, seed, args.length) for seed in range(args.seeds) for p in POLICIES]
    tables = {'games': [], 'trust': [], 'probe': []}
    with Pool(args.workers) as pool:
        runner = partial(run, fill_empty=not args.pilot)
        for result in pool.imap(runner, configs):
            for table, records in zip(tables.values(), result):
                table.extend(records)
    for name, rows in tables.items():
        with (args.output / (name + '.csv')).open('w', newline='') as stream:
            out = csv.DictWriter(stream, rows[0].keys(), extrasaction='ignore', lineterminator='\n')
            out.writeheader()
            for row in rows:
                out.writerow({k: round(v, 6) if isinstance(v, float) else v for k,v in row.items()})


if __name__ == '__main__':
    main()
