"""Bounded Monte Carlo memory. The solver is used only for evaluation."""
import argparse
import csv
import random
from operator import itemgetter
import sys
from dataclasses import dataclass
from functools import cache

START = '.' * 9
LINES = ('012', '345', '678', '036', '147', '258', '048', '246')
LINES = [tuple(map(int, line)) for line in LINES]


def result(board):
    for a, b, c in LINES:
        if board[a] != '.' and board[a] == board[b] == board[c]:
            return 1 if board[a] == 'X' else -1
    return None if '.' in board else 0


def moves(board):
    return [i for i, mark in enumerate(board) if mark == '.']


def play(board, action):
    mark = 'X' if board.count('.') % 2 else 'O'
    return board[:action] + mark + board[action + 1:]


# Each permutation lists the original indices in transformed board order.
D4 = tuple(tuple(map(int, order)) for order in (
    '012345678', '630741852', '876543210', '258147036',
    '210543876', '678345012', '036147258', '852741630'))
TRANSFORMS = [(itemgetter(*p), tuple(p.index(i) for i in range(9))) for p in D4]
VARIANTS = ('heat', 'decay', 'negative', 'symmetry', 'combined')


def canonical(board):
    # Keep all ties so equivalent actions on a symmetric board share a cell.
    forms = [(''.join(transform(board)), mapping) for transform, mapping in TRANSFORMS]
    state = min(form for form, _ in forms)
    maps = [mapping for form, mapping in forms if form == state]
    if len(maps) == 1:
        return state, maps[0]
    return state, tuple(map(min, zip(*maps)))


@dataclass(slots=True)
class Cell:
    state: str
    action: int
    value: float
    heat: float = 0.0


class Memory:
    explore = 0.1
    cell_type = Cell

    def __init__(self, size, policy, seed):
        if size < 0 or policy not in ('random', 'fifo', *VARIANTS):
            raise ValueError('invalid memory configuration')
        self.slots = [None] * size
        self.index = {}
        self.cursor = 0
        self.policy = policy
        self.rng = random.Random(seed)

        self.symmetry = policy in ('symmetry', 'combined')
        self.decay = policy in ('decay', 'combined')
        self.negative = policy in ('negative', 'combined')
        self.games = 0
        self.replaced = set()
        self.evictions = 0

    def coordinates(self, board):
        return canonical(board) if self.symmetry else (board, range(9))

    def key(self, board, action):
        state, mapping = self.coordinates(board)
        return state, mapping[action]

    def best(self, board):
        actions = moves(board)
        state, mapping = self.coordinates(board)
        values = [cell.value if (cell := self.index.get((state, mapping[a]))) else 0
                  for a in actions]
        top = max(values)
        return [a for a, v in zip(actions, values) if v == top]

    def touch(self, board, action):
        state, mapping = self.coordinates(board)
        keys = {(state, mapping[action])}
        if self.negative:
            for a in moves(board):
                key = state, mapping[a]
                if key in self.index and self.index[key].value < 0:
                    keys.add(key)
        for key in keys:
            if key in self.index:
                self.index[key].heat += 1

    def finish_game(self):
        self.games += 1
        if self.decay and self.games % 100 == 0:
            for cell in self.index.values():
                cell.heat *= self.cooling_factor()

    def cooling_factor(self):
        return 0.95

    def update_game(self, trajectory, reward):
        for state, action in trajectory:
            self.learn(state, action, reward)

    def eviction_index(self):
        cold = min(c.heat for c in self.slots)
        return self.rng.choice([j for j, c in enumerate(self.slots) if c.heat == cold])

    def learn(self, board, action, reward):
        if not self.slots:
            return
        key = self.key(board, action)
        if key in self.index:
            cell = self.index[key]
            cell.value += 0.2 * (reward - cell.value)
            return
        i = len(self.index)
        if i == len(self.slots):
            if self.policy == 'fifo':
                i = self.cursor
                self.cursor = (i + 1) % len(self.slots)
            elif self.policy == 'random':
                i = self.rng.randrange(len(self.slots))
            else:
                i = self.eviction_index()
            self.evictions += 1
            self.replaced.add(i)
            old = self.slots[i]
            del self.index[old.state, old.action]
        initial_heat = 1.0 if self.decay else 0.0
        self.slots[i] = self.index[key] = self.cell_type(*key, float(reward), initial_heat)


def train_game(mem, rng, side, *, misere=False):
    board = START
    trajectory = []
    turn = 1
    while (score := result(board)) is None:
        if turn == side:
            explore = rng.random() < mem.explore
            action = rng.choice(moves(board) if explore else mem.best(board))
            if not explore:
                mem.touch(board, action)
            trajectory.append((board, action))
        else:
            action = rng.choice(moves(board))
        board = play(board, action)
        turn = -turn
    if misere:
        score = -score
    mem.update_game(trajectory, score * side)
    mem.finish_game()


def key_positions():
    """Nontrivial boards with exactly one move that avoids defeat."""
    keys = {}

    @cache
    def solve(board):
        side = 1 if board.count('.') % 2 else -1
        if (score := result(board)) is not None:
            return side * score
        scores = {a: -solve(play(board, a)) for a in moves(board)}
        safe = [a for a, v in scores.items() if v >= 0]
        if len(scores) > 1 and len(safe) == 1:
            keys[board] = safe[0]
        return max(scores.values())

    assert_value = solve(START)
    assert assert_value == 0 and solve.cache_info().currsize == 5478
    solve.cache_clear()
    return keys


def evaluate(mem, keys):
    # Average over all possible random choices, with the agent on either side.
    @cache
    def outcomes(board, agent_turn):
        if (score := result(board)) is not None:
            side = 1 if board.count('.') % 2 else -1
            reward = score * (side if agent_turn else -side)
            return (reward == 1, reward == 0, reward == -1)
        actions = mem.best(board) if agent_turn else moves(board)
        children = [outcomes(play(board, a), not agent_turn) for a in actions]
        return tuple(sum(col) / len(actions) for col in zip(*children))

    rates = [(x + o) / 2 for x, o in zip(outcomes(START, True), outcomes(START, False))]
    outcomes.cache_clear()
    stored = sum(mem.key(*pair) in mem.index for pair in keys.items())
    correct = 0
    for board, action in keys.items():
        best = mem.best(board)
        if action in best:
            correct += 1 / len(best)
    return [round(100 * v, 5) for v in (*rates, stored / len(keys), correct / len(keys))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', nargs='+', type=int, default=[50, 100, 200])
    parser.add_argument('--games', type=int, default=10000)
    parser.add_argument('--every', type=int, default=1000)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--compare', action='store_true', help='compare heat variants')
    args = parser.parse_args()
    if min(*args.sizes, args.games, args.every, args.seeds) < 1:
        parser.error('all arguments must be positive')
    keys = key_positions()
    out = csv.writer(sys.stdout, lineterminator='\n')
    policies = VARIANTS if args.compare else ('random', 'fifo', 'heat')
    extra = ['replaced_slots'] if args.compare else []
    out.writerow('policy,size,seed,games,win_pct,draw_pct,loss_pct,stored_pct,safe_pct'.split(',') + extra)
    out.writerow(['no_memory', 0, 0, 0, *evaluate(Memory(0, 'fifo', 0), keys), *([0] if args.compare else [])])
    for size in args.sizes:
        for seed in range(args.seeds):
            for policy in policies:
                mem = Memory(size, policy, seed + 1000000)
                rng = random.Random(seed)
                for game in range(1, args.games + 1):
                    train_game(mem, rng, 1 if game % 2 else -1)
                    if game % args.every == 0 or game == args.games:
                        stats = [len(mem.replaced)] if args.compare else []
                        out.writerow([policy, size, seed, game, *evaluate(mem, keys), *stats])
                        mem.replaced.clear()
                        sys.stdout.flush()


if __name__ == '__main__':
    main()
