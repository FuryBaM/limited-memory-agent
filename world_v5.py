"""Reproducible V5 sandbox. Run with Python 3.11+."""
import argparse
import csv
import json
import random
from itertools import product
from multiprocessing import Pool
from pathlib import Path

from world_graph import Agent

SENSORS = ('temperature','shape','surface','mass','sound','colour')
VALUES = (('cold','hot'), ('round','square'), ('smooth','rough'),
          ('light','heavy'), ('quiet','loud'), ('red','orange','blue','violet','green'))
WORLDS = ('temperature','shape','interaction','noisy','triple','noise')
MODES = ('exact','single','fast','dual')
PHASES = ('A1','B','A2')
TEST = tuple(tuple(x)+(4,) for x in product(range(2), repeat=5))


class World:
    def __init__(self, rule, seed):
        self.rng = random.Random(seed)
        self.rule = rule
        self.flip = seed % 2

    def result(self, x, inverted, coin):
        if self.rule == 'noise':
            return 1 if coin else -1
        hazard = {'temperature':x[0], 'shape':x[1], 'interaction':x[0]^x[2],
                  'triple':x[0]^x[1]^x[2], 'noisy':x[0]^(coin == 0)}[self.rule]
        return -1 if hazard ^ self.flip ^ inverted else 1

    def encounter(self, inverted):
        # Draw the outcome before action selection to pair streams across policies.
        r = self.rng
        features = tuple(r.randrange(2) for _ in range(5))
        colour = 2 * (features[0] ^ (r.random() < 0.85)) + r.randrange(2)
        x = features + (colour,)
        return x, self.result(x, inverted, r.randrange(10 if self.rule=='noisy' else 2))


def evaluate(agent, world, inverted):
    # No training here. Noise is integrated over both equiprobable outcomes.
    correct = brier = damage = 0
    coins = range({'noisy':10, 'noise':2}.get(world.rule,1))
    for x in TEST:
        pred = agent.predict(x)
        for coin in coins:
            useful = world.result(x, inverted, coin) > 0
            touch = pred.action == 'touch'
            correct += touch == useful
            damage += touch and not useful
            brier += (pred.probability - useful)**2
    n = len(TEST)*len(coins)
    return dict(accuracy=100*correct/n, damage_pct=100*damage/n, brier=round(brier/n,6))


def export_graph(agent):
    graph = []
    for layer in agent.layers:
        for (fields, values), edge in layer.edges.items():
            good,bad = edge.counts(layer.clock, layer.decay)
            graph.append(dict(layer=layer.name, fields=fields, values=values, action='touch',
                              benefit=round(good,5), harm=round(bad,5),
                              selected=fields==layer.select()))
    return graph


def run(config):
    rule, seed, length = config
    world = World(rule, seed)
    agents = {m:Agent(seed+17000, m) for m in MODES}
    rows, snapshots = [], []
    for phase in PHASES:
        inverted = phase=='B'
        delivered = {m: [0,0,0] for m in MODES}
        for t in range(length+1):
            if t:
                x, effect = world.encounter(inverted)
                for mode, agent in agents.items():
                    choice = agent.act(x)
                    reward = effect if choice=='touch' else 0
                    agent.feedback(x,choice,reward)
                    delivered[mode][0] += choice=='touch'
                    delivered[mode][1] += reward<0
                    delivered[mode][2] += reward
            if t not in (0,10,25,50,100,200,500,length):
                continue
            for mode, agent in agents.items():
                touches, losses, net = delivered[mode]
                rows.append(dict(world=rule,seed=seed,phase=phase,elapsed=t,mode=mode,
                                 **evaluate(agent,world,inverted),contacts=touches,
                                 injuries=losses,net=net,used=agent.used,locked=int(agent.locked),
                                 fast='+'.join(SENSORS[i] for i in agent.fast.select() or ()),
                                 archive='+'.join(SENSORS[i] for i in agent.archive.select() or ())
                                 if agent.archive else ''))
            if seed==0 and t in (0,10,25,100,length):
                agent = agents['dual']
                predictions = []
                for x in TEST:
                    p = agent.predict(x)
                    predictions.append(dict(x=x,action=p.action,layer=p.layer,condition=p.condition,
                                            probability=round(p.probability,5),support=round(p.support,4)))
                snapshots.append(dict(world=rule,phase=phase,elapsed=t,
                                      predictions=predictions,graph=export_graph(agent)))
    return rows, snapshots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,default=10)
    parser.add_argument('--length',type=int,default=1000)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--output',type=Path,default=Path('v5'))
    args = parser.parse_args()
    if min(args.seeds,args.length,args.workers)<1:
        parser.error('positive parameters required')
    args.output.mkdir(exist_ok=True,parents=True)
    jobs = [(w,s,args.length) for w in WORLDS for s in range(args.seeds)]
    rows, snapshots = [], []
    with Pool(args.workers) as pool:
        for records, graphs in pool.imap(run,jobs):
            rows.extend(records)
            snapshots.extend(graphs)
    with (args.output/'runs.csv').open('w',newline='') as f:
        out = csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    (args.output/'snapshots.json').write_text(json.dumps(snapshots,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
