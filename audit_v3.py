"""Replay the default elastic runs through B and log first changes to A1's core."""
import csv
import random
from multiprocessing import Pool
from pathlib import Path

from dual_v3 import CONFIGS, build, hot_core
from adaptive import snapshot
from experiment import train_game


def audit(config):
    policy, seed = config
    mem = build(policy, 1000000 + seed)
    rng = random.Random(seed)
    for game in range(10000):
        train_game(mem, rng, 1 if game % 2 == 0 else -1)
    core = hot_core(mem, snapshot(mem))
    pending = {key: (cell, value) for _, key, cell, value in core}
    events = []
    for game in range(10000):
        train_game(mem, rng, 1 if game % 2 == 0 else -1, misere=True)
        for key, (cell, value) in list(pending.items()):
            evicted = mem.long.index.get(key) is not cell
            if evicted or value != cell.value:
                events.append((policy, seed, game+1, *key, 'eviction' if evicted else 'value',
                               len(mem.long.index), int(mem.locked)))
                del pending[key]
    return events


if __name__ == '__main__':
    jobs = [(p, seed) for p, (_, floor) in CONFIGS.items() if floor for seed in range(5)]
    with Pool(2) as pool:
        results = pool.map(audit, jobs)
    Path('v3').mkdir(exist_ok=True)
    with open('v3/core_events.csv', 'w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('policy seed B_game state action first_change archive_size locked'.split())
        for rows in results:
            out.writerows(rows)
