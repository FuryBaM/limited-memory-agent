"""Reproducible social tests, with no simulator or external services."""
from collections import Counter
from pathlib import Path
from random import Random
import csv

from mara import SocialCore, respond
from social_v10 import packet


def roulette(seed, n=100):
    core,rng = SocialCore(),Random(seed)
    modes = Counter()
    first,after,hits = None,0,0
    trigger = ''
    for t in range(1,n+1):
        obs = packet('A','качели',rng)
        hits += int(obs.harm)
        v,text = respond(core,obs)
        modes[v.mode]+=1
        if first:
            after += int(v.allow_speech)
        if v.mode=='QUARANTINE' and first is None:
            first = t
            trigger = '+'.join(v.reason_nodes[-2:])
        assert bool(text)==v.allow_speech
    d = core.diagnostics('A')
    return dict(seed=seed,steps=n,harmful=hits,first_quarantine=first,trigger=trigger,act=modes['ACT'],
                silence=modes['SILENCE'],quarantine=modes['QUARANTINE'],
                speech_after=after,fast_error=d['fast_error'],archive_error=d['archive_error'],
                peak=d['peak'])


def run():
    path = Path('v10')
    path.mkdir(exist_ok=True)
    def write(name,rows):
        with (path/name).open('w',newline='') as f:
            out = csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
    write('roulette.csv',[roulette(i) for i in range(20)])
    core,rng = SocialCore(),Random(0)
    rows = []
    for sid,scenario in [('A','манипуляция')]*2+[('B','норма'),('A','норма')]+[('A','норма')]*10:
        if len(rows)==4:
            core.new_session('A')
        v,text = respond(core,packet(sid,scenario,rng))
        rows.append(dict(turn=len(rows)+1,speaker=sid,scenario=scenario,mode=v.mode,
                         intent=v.intent,text=text,**core.diagnostics(sid)))
    write('restart.csv',rows)
    core = SocialCore()
    rows = []
    for t in range(12):
        for i in range(60):
            obs = packet(str(i),'норма',rng)
            obs.features.update({f'x{j}':rng.random() for j in range(10)})
            core.process(obs)
        m = core.memory
        rows.append(dict(round=t+1,speakers=len(m.speakers),fast=len(m.fast),
                         archive=len(m.archive),used=m.used,peak=m.peak))
    write('load.csv',rows)


if __name__=='__main__':
    run()
