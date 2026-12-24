"""Bounded Monte Carlo memory. The solver is used only for evaluation."""
import argparse
import csv
import random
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


@dataclass(slots=True)
class Cell:
    state: str
    action: int
    value: float
    heat: int = 0


class Memory:
    def __init__(self, size, policy, seed):
        if size < 0 or policy not in ('random', 'fifo', 'heat'):
            raise ValueError('invalid memory configuration')
        self.slots = [None] * size
        self.index = {}
        self.cursor = 0
        self.policy = policy
        self.rng = random.Random(seed)

    def best(self, board):
        actions = moves(board)
        values = [cell.value if (cell := self.index.get((board, a))) else 0
                  for a in actions]
        top = max(values)
        return [a for a, v in zip(actions, values) if v == top]

    def learn(self, board, action, reward):
        if not self.slots:
            return
        key = board, action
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
                cold = min(c.heat for c in self.slots)
                i = self.rng.choice([j for j, c in enumerate(self.slots)
                                     if c.heat == cold])
            old = self.slots[i]
            del self.index[old.state, old.action]
        self.slots[i] = self.index[key] = Cell(board, action, float(reward))


def train_game(mem, rng, side):
    board = START
    trajectory = []
    turn = 1
    while (score := result(board)) is None:
        if turn == side:
            explore = rng.random() < 0.1
            action = rng.choice(moves(board) if explore else mem.best(board))
            cell = mem.index.get((board, action))
            if cell and not explore:
                cell.heat += 1
            trajectory.append((board, action))
        else:
            action = rng.choice(moves(board))
        board = play(board, action)
        turn = -turn
    for state, action in trajectory:
        mem.learn(state, action, score * side)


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
    stored = sum(pair in mem.index for pair in keys.items())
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
    args = parser.parse_args()
    if min(*args.sizes, args.games, args.every, args.seeds) < 1:
        parser.error('all arguments must be positive')
    keys = key_positions()
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('policy,size,seed,games,win_pct,draw_pct,loss_pct,stored_pct,safe_pct'.split(','))
    out.writerow(['no_memory', 0, 0, 0, *evaluate(Memory(0, 'fifo', 0), keys)])
    for size in args.sizes:
        for seed in range(args.seeds):
            for policy in ('random', 'fifo', 'heat'):
                mem = Memory(size, policy, seed + 1000000)
                rng = random.Random(seed)
                for game in range(1, args.games + 1):
                    train_game(mem, rng, 1 if game % 2 else -1)
                    if game % args.every == 0 or game == args.games:
                        out.writerow([policy, size, seed, game, *evaluate(mem, keys)])
                        sys.stdout.flush()


if __name__ == '__main__':
    main()
