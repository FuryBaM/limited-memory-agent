"""Can frozen nodes from one task become useful inputs on another task?"""
import csv
from itertools import combinations
from pathlib import Path

from concept_graph import ConceptAgent
from world_v5 import TEST, SENSORS
from world_v6 import Sandbox


def enrich(x, program):
    # Expose every old latent node, without giving the learner old labels.
    values = list(x)
    for node in program.nodes:
        values.append(node.table.get((values[node.left], values[node.right]), -1))
    return tuple(values)


def train_source(seed):
    src = Sandbox('triple', seed)
    agent = ConceptAgent(17000+seed)
    for _ in range(1000):
        x,r = src.encounter(False)
        a = agent.act(x)
        agent.feedback(x,a,r if a=='touch' else 0)
    return agent.program


def transfer(seed):
    program = train_source(seed)
    for i,j in combinations(range(3), 2):
        # Every target keeps two of the three source inputs, and introduces sound.
        stream = Sandbox('triple', 5000+seed)
        def reward(x):
            return -1 if x[i]^x[j]^x[4]^(seed%2) else 1
        agents = [ConceptAgent(seed+27000, depth) for depth in (1,1,None)]
        peak = [0,0,0]
        for t in range(1,1001):
            x,_ = stream.encounter(False)
            for k,a in enumerate(agents):
                obs = enrich(x,program) if k==1 and program else x
                action = a.act(obs)
                a.feedback(obs,action,reward(x) if action=='touch' else 0)
                peak[k] = max(peak[k], a.used+(program.size if k==1 and program else 0))
                if peak[k]>200:
                    raise RuntimeError('transfer budget exceeded')
            if t in (50,100,500,1000):
                for k,a in enumerate(agents):
                    def correct(obj):
                        obs = enrich(obj,program) if k==1 and program else obj
                        return (a.predict(obs).action=='touch') == (reward(obj)>0)
                    yield dict(seed=seed, pair=SENSORS[i]+'+'+SENSORS[j], elapsed=t,
                               mode=('one_level','reuse','recursive')[k],
                               accuracy=100*sum(map(correct,TEST))/len(TEST),peak=peak[k],
                               inputs=','.join(map(str,a.program.inputs)) if a.program else '')


if __name__=='__main__':
    Path('v6').mkdir(exist_ok=True)
    with open('v6/transfer.csv','w',newline='') as f:
        out = csv.DictWriter(f,'seed pair elapsed mode accuracy peak inputs'.split(),lineterminator='\n')
        out.writeheader()
        for seed in range(20):
            out.writerows(transfer(seed))
