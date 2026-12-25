"""A/B/A benchmarks for the single-pool learner."""
import csv
import random
from multiprocessing import Pool as Workers
from pathlib import Path

from adaptation import PHASES, rates
from experiment import canonical, moves, train_game
from plasticity import MODES, Pool


class Game(Pool):
    symmetry = True

    @property
    def index(self):
        return dict(enumerate(self.slots))

    def best(self, board):
        state, mapping = canonical(board)
        scores = {a:self.predict((state,mapping[a])) for a in moves(board)}
        top = max(scores.values())
        return [a for a,v in scores.items() if v==top]

    def touch(self, board, action):
        state, mapping = canonical(board)
        for a in {mapping[i] for i in moves(board)}:
            c = self.winner((state,a))
            if c:
                self.refresh(c, 1. if a==mapping[action] else .3)

    def update_game(self, trajectory, reward):
        # Compute all references before any eviction from this trajectory.
        pending = []
        for board, action in trajectory:
            state, mapping = canonical(board)
            values = [self.predict((state,mapping[a])) for a in moves(board)]
            pending.append(((state,mapping[action]),sum(values)/len(values)))
        for key, baseline in pending:
            self.observe(key, reward, baseline)

    def finish_game(self):
        pass


def stats(mem):
    cells = mem.slots
    return dict(used=len(cells), peak=mem.peak, evictions=mem.evictions,
                forks=mem.forks, competing=len(cells)-len(mem.groups),
                surprise=mem.error, exploration=mem.explore,
                slow=sum(mem.rate(c)<.15 for c in cells),
                fast=sum(mem.rate(c)>.45 for c in cells))


def games(job):
    mode, seed = job
    rng = random.Random(seed)
    m = Game(mode)
    rows = []
    for phase in PHASES:
        for t in range(10001):
            if t:
                train_game(m,rng,1 if t%2 else -1,misere=phase=='B')
            if t in (0,25,50,100,200,500,1000,2000,5000,10000):
                win,draw,loss = rates(m,phase=='B')
                rows.append(dict(mode=mode,seed=seed,phase=phase,t=t,
                                 win=win,draw=draw,loss=loss,**stats(m)))
    return rows


def save(name, rows):
    with open(Path('v7')/name, 'w', newline='') as f:
        out = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


if __name__=='__main__':
    Path('v7').mkdir(exist_ok=True)
    with Workers(2) as pool:
        save('game.csv',[r for batch in pool.imap(games,[(m,s) for m in MODES
                                                        for s in range(10)]) for r in batch])
