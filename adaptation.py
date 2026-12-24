"""Exact A/B/A evaluation. Only the terminal training reward changes."""
import argparse
import csv
import random
import sys
from functools import cache
from multiprocessing import Pool

from experiment import START, Memory, canonical, moves, play, result, train_game

POLICIES = ('fifo', 'heat', 'negative', 'decay', 'decay_negative')
PHASES = ('A1', 'B', 'A2')
FIELDS = ('policy symmetry seed phase games elapsed win_pct draw_pct loss_pct '
          'evictions replaced_slots old_slots').split()


@cache
def node(board, symmetry):
    # Test-only graph, independent of the agent and its experience.
    score = result(board)
    if score is not None:
        side = 1 if board.count('.') % 2 else -1
        return score * side, ()
    edges = []
    for action in moves(board):
        child = play(board, action)
        if symmetry:
            child = canonical(child)[0]
        edges.append((action, child))
    return None, edges


def rates(mem, misere):
    # Symmetric policies give identical rates on equivalent boards.
    # Keep every edge, including multiple moves to the same representative.
    known = {cell.state for cell in mem.index.values()}

    @cache
    def visit(board, turn):
        score, edges = node(board, mem.symmetry)
        if score is not None:
            reward = score if turn else -score
            return (reward == 1, reward == -1)
        if turn and board in known:
            best = mem.best(board)
            edges = [(a, b) for a, b in edges if a in best]
        w = l = 0
        for _, child in edges:
            x, y = visit(child, not turn)
            w += x
            l += y
        return w / len(edges), l / len(edges)

    x, o = visit(START, True), visit(START, False)
    visit.cache_clear()
    w, l = [(a + b) / 2 for a, b in zip(x, o)]
    if misere:
        w, l = l, w
    return tuple(round(100 * v, 5) for v in (w, 1 - w - l, l))


def run(config):
    policy, symmetry, seed, length, size = config
    mem = Memory(size, 'decay' if policy == 'decay_negative' else policy, seed + 1000000)
    mem.symmetry = symmetry
    mem.negative = policy in ('negative', 'decay_negative')
    rng = random.Random(seed)
    rows = []
    for phase in PHASES:
        misere = phase == 'B'
        surviving = set(range(len(mem.index)))
        for elapsed in range(length + 1):
            if elapsed:
                train_game(mem, rng, 1 if mem.games % 2 == 0 else -1, misere=misere)
            if elapsed % 500 and elapsed != length:
                continue
            surviving.difference_update(mem.replaced)
            rows.append((policy, int(symmetry), seed, phase, mem.games, elapsed,
                         *rates(mem, misere), mem.evictions, len(mem.replaced),
                         len(surviving)))
            mem.replaced.clear()
            mem.evictions = 0
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--length', type=int, default=10000)
    parser.add_argument('--size', type=int, default=200)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if min(vars(args).values()) < 1:
        parser.error('positive values required')
    configs = [(p, sym, seed, args.length, args.size)
               for seed in range(args.seeds) for p in POLICIES for sym in (False, True)]
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(FIELDS)
    with Pool(args.workers) as pool:
        for rows in pool.imap(run, configs):
            out.writerows(rows)
            sys.stdout.flush()


if __name__ == '__main__':
    main()
