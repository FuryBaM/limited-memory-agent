"""Frozen transfer evaluation. Only the harness has access to hidden world rules."""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path
from concept_graph import ConceptAgent
from world_graph import Agent
from world_v5 import World, WORLDS, TEST, SENSORS, PHASES, evaluate

SCENES = (*WORLDS, 'four', 'composite')
MODES = ('v5','one_level','recursive')


class Sandbox(World):
    def result(self,x,inverted,coin):
        if self.rule=='four':
            hazard = x[0]^x[1]^x[2]^x[4]
        elif self.rule=='composite':
            hazard = (x[1] and x[3]) ^ x[4]
        else:
            return super().result(x,inverted,coin)
        return -1 if hazard ^ self.flip ^ inverted else 1


def describe(a):
    p = a.program
    if not p:
        return {}
    return dict(width=p.width,inputs=p.inputs,root=p.root,
                nodes=[dict(id=p.width+i,left=n.left,right=n.right,depth=n.depth,
                            table=[[x,y,c] for (x,y),c in sorted(n.table.items())])
                       for i,n in enumerate(p.nodes)],
                archive=a.archive.copy(),fast={k:list(v) for k,v in a.fast.items()})


def run(job):
    rule,seed,length,simplify = job
    world = Sandbox(rule,seed)
    agents = (Agent(seed+17000),ConceptAgent(seed+17000,1,simplify),ConceptAgent(seed+17000,simplify=simplify))
    rows, programs, changes = [],[],[]
    for phase in PHASES:
        inverse = phase=='B'
        totals = {m:[0,0,0] for m in MODES}
        for t in range(length+1):
            if t:
                x,r = world.encounter(inverse)
                for mode,a in zip(MODES,agents):
                    action = a.act(x)
                    reward = r if action=='touch' else 0
                    before = getattr(a,'revisions',0)
                    a.feedback(x,action,reward)
                    if getattr(a,'revisions',0)!=before:
                        changes.append(dict(world=rule,seed=seed,phase=phase,elapsed=t,mode=mode,
                                            contacts=a.contacts,depth=a.program.depth,
                                            inputs='+'.join(SENSORS[i] for i in a.program.inputs)))
                    totals[mode][0] += action=='touch'
                    totals[mode][1] += reward<0
                    totals[mode][2] += reward
            if t not in (0,10,25,50,100,200,500,length):
                continue
            for mode,a in zip(MODES,agents):
                p = getattr(a,'program',None)
                contacts,injuries,net = totals[mode]
                rows.append(dict(world=rule,seed=seed,phase=phase,elapsed=t,mode=mode,
                                 **evaluate(a,world,inverse),contacts=contacts,injuries=injuries,
                                 net=net,used=a.used,peak=getattr(a,'peak',None),
                                 depth=p.depth if p else None,revisions=getattr(a,'revisions',None),
                                 inputs='+'.join(SENSORS[i] for i in p.inputs) if p else ''))
            if seed==0 and t in (0,25,100,length):
                a = agents[-1]
                preds = []
                for obj in TEST:
                    f = a.predict(obj)
                    preds.append(dict(x=obj,action=f.action,layer=f.layer,condition=f.condition,
                                      probability=round(f.probability,5),support=round(f.support,4)))
                programs.append(dict(world=rule,phase=phase,elapsed=t,program=describe(a),
                                     predictions=preds))
    return rows,programs,changes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--length',type=int,default=1000)
    parser.add_argument('--seeds',type=int,default=10)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--output',type=Path,default=Path('v6'))
    parser.add_argument('--first-seed', type=int, default=0)
    parser.add_argument('--pilot', action='store_true', help='omit the simplicity comparison')
    args = parser.parse_args()
    if min(args.length,args.seeds,args.workers)<1:
        parser.error('positive parameters required')
    args.output.mkdir(exist_ok=True,parents=True)
    jobs = [(world,s,args.length,not args.pilot) for world in SCENES
            for s in range(args.first_seed,args.first_seed+args.seeds)]
    rows,programs,changes = [],[],[]
    with Pool(args.workers) as pool:
        for records,snapshots,updates in pool.imap(run,jobs):
            rows.extend(records)
            programs.extend(snapshots)
            changes.extend(updates)
    for name,data in [('runs',rows),('changes',changes)]:
        with (args.output/(name+'.csv')).open('w',newline='') as f:
            fields = data[0].keys() if data else 'world seed phase elapsed mode contacts depth inputs'.split()
            out = csv.DictWriter(f,fields,lineterminator='\n')
            out.writeheader()
            out.writerows(data)
    (args.output/'snapshots.json').write_text(json.dumps(programs,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
