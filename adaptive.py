"""Symmetry-only A/B/A comparison, 200 experience slots per agent."""
import argparse
import csv
import random
import sys
from collections import ChainMap, OrderedDict, deque
from dataclasses import dataclass
from multiprocessing import Pool

from adaptation import PHASES, rates
from experiment import Cell, Memory, canonical, moves, train_game

POLICIES = ('decay', 'oracle_reset', 'surprise_decay', 'surprise_adaptive', 'dual_memory')
INTERVAL = 500


class Surprise(Memory):
    def __init__(self, seed, adaptive, size=200):
        super().__init__(size, 'decay', seed)
        self.symmetry = True
        self.adaptive = adaptive
        self.errors = deque(maxlen=100)
        self.surprise = 0.0
        self.error_count = 0
        self.error_sum = 0.0

    @property
    def explore(self):
        return 0.05 + 0.30 * self.surprise / 2 if self.adaptive else 0.1

    def cooling_factor(self):
        return 1 - 0.05 * (1 + self.surprise)

    def observe(self, trajectory, reward):
        # Read every prediction before any insertion can evict it.
        for board, action in trajectory:
            cell = self.index.get(self.key(board, action))
            if cell is not None:
                err = abs(reward - cell.value)
                self.errors.append(err)
                self.error_sum += err
                self.error_count += 1
        if self.errors:
            self.surprise = sum(self.errors) / len(self.errors)

    def update_game(self, trajectory, reward):
        self.observe(trajectory, reward)
        super().update_game(trajectory, reward)


@dataclass(slots=True)
class Recent(Cell):
    confirmations: int = 0


class Dual:
    symmetry = True
    explore = 0.1
    key = Memory.key
    coordinates = Memory.coordinates
    update_game = Memory.update_game

    def __init__(self, seed):
        self.short = OrderedDict()
        self.long = Memory(150, 'decay', seed)
        # Inputs to long.learn are already canonical.
        self.index = ChainMap(self.short, self.long.index)
        self.promotions = 0

    def source(self, state, mapping, actions):
        if any((state, mapping[a]) in self.short for a in actions):
            return self.short
        return self.long.index

    def best(self, board):
        state, mapping = canonical(board)
        actions = moves(board)
        source = self.source(state, mapping, actions)
        values = [cell.value if (cell := source.get((state, mapping[a]))) else 0
                  for a in actions]
        top = max(values)
        return [a for a, v in zip(actions, values) if v == top]

    def touch(self, board, action):
        state, mapping = canonical(board)
        source = self.source(state, mapping, moves(board))
        cell = source.get((state, mapping[action]))
        if cell is not None:
            cell.heat += 1

    def learn(self, board, action, reward):
        key = self.key(board, action)
        if key not in self.short:
            if len(self.short) == 50:
                self.short.popitem(last=False)
            self.short[key] = Recent(*key, float(reward))
            return
        cell = self.short[key]
        error = abs(reward - cell.value)
        cell.value += 0.2 * (reward - cell.value)
        cell.confirmations = cell.confirmations + 1 if error <= 0.35 else 0
        if cell.confirmations >= 2:
            del self.short[key]
            self.long.learn(*key, cell.value)
            self.promotions += 1

    def finish_game(self):
        self.long.finish_game()


def create(policy, seed):
    if policy == 'dual_memory':
        return Dual(seed)
    if policy.startswith('surprise_'):
        return Surprise(seed, policy == 'surprise_adaptive')
    if policy not in POLICIES:
        raise ValueError(policy)
    mem = Memory(200, 'decay', seed)
    mem.symmetry = True
    return mem


def stores(mem):
    if isinstance(mem, Dual):
        return {'short': mem.short, 'long': mem.long.index}
    return {'main': mem.index}


def snapshot(mem):
    # Observer only. Retain object identities so a reinserted key cannot count.
    return [(layer, key, cell, cell.value)
            for layer, store in stores(mem).items() for key, cell in store.items()]


def retention(mem, cohort):
    current = stores(mem)
    stats = {}
    for label in ('all', 'short', 'long'):
        records = [r for r in cohort if label == 'all' or r[0] == label]
        live = [(c, v) for layer, key, c, v in records if current[layer].get(key) is c]
        n = len(records)
        stats[label + '_a_count'] = n
        stats[label + '_survival_pct'] = 100 * len(live) / n if n else None
        same = sum(c.value == v for c, v in live)
        stats[label + '_same_value_pct'] = 100 * same / n if n else None
    return stats


def probe(mem, phase, seed):
    """Frozen evaluation of each tier. Never feed these results into training."""
    views = {'both': mem}
    for name, layer in stores(mem).items():
        view = Memory(0, 'fifo', 0)
        view.symmetry = True
        view.index = layer
        views[name] = view
    return [dict(seed=seed, phase=phase, layer=name, normal_win_pct=w,
                 misere_win_pct=l, draw_pct=d)
            for name, view in views.items() for w, d, l in [rates(view, False)]]


def run(config, probes=None):
    policy, seed, length = config
    rng = random.Random(seed)
    mem = create(policy, seed + 1000000)
    cohort = []
    rows = []
    for i, phase in enumerate(PHASES):
        if phase == 'B':
            cohort = snapshot(mem)
        if i and policy == 'oracle_reset':
            mem = create(policy, seed + 1000000)
        for elapsed in range(length + 1):
            games = i * length + elapsed
            if elapsed:
                train_game(mem, rng, 1 if games % 2 else -1, misere=phase == 'B')
            if elapsed % INTERVAL and elapsed != length:
                continue
            w, d, l = rates(mem, phase == 'B')
            dual = isinstance(mem, Dual)
            surprise = isinstance(mem, Surprise)
            count = mem.error_count if surprise else 0
            row = dict(policy=policy, seed=seed, phase=phase, games=games, elapsed=elapsed,
                       win_pct=w, draw_pct=d, loss_pct=l, explore=mem.explore,
                       mean_surprise=mem.error_sum / count if count else None,
                       known_updates=count if surprise else None,
                       rolling_surprise=mem.surprise if surprise else None,
                       short_used=len(mem.short) if dual else None,
                       long_used=len(mem.long.index) if dual else None,
                       used=sum(map(len, stores(mem).values())),
                       promotions=mem.promotions if dual else None,
                       **retention(mem, cohort))
            rows.append({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
            if surprise:
                mem.error_sum = 0.0
                mem.error_count = 0
        if probes is not None and isinstance(mem, Dual):
            probes.extend(probe(mem, phase, seed))
    return rows


def run_with_probes(config):
    probes = []
    return run(config, probes), probes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probes', help='optional CSV path for dual-memory diagnostics')
    parser.add_argument('--length', type=int, default=10000)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if min(args.length, args.seeds, args.workers) < 1:
        parser.error('positive values required')
    configs = [(p, seed, args.length) for seed in range(args.seeds) for p in POLICIES]
    probes = []
    writer = None
    with Pool(args.workers) as pool:
        for rows, extra in pool.imap(run_with_probes, configs):
            probes.extend(extra)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, rows[0].keys(), lineterminator='\n')
                writer.writeheader()
            writer.writerows(rows)
            sys.stdout.flush()
    if args.probes:
        with open(args.probes, 'w', newline='') as stream:
            out = csv.DictWriter(stream, probes[0].keys(), lineterminator='\n')
            out.writeheader()
            out.writerows(probes)


if __name__ == '__main__':
    main()
