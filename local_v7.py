"""Paired local shift with externally observed binary outcomes."""
from pathlib import Path
from random import Random
from statistics import mean

from plastic_v7 import PHASES, MODES, Pool, save, stats


def trial(seed, noise, rounds=30):
    rng = Random(seed+40000)
    keys = [(i,0) for i in range(160)]
    labels = {k:rng.choice((-1,1)) for k in keys}
    changed = set(rng.sample(keys,40))
    models = [Pool(mode) for mode in MODES]
    for phase in PHASES:
        truth = {k:(-v if k in changed and phase=='B' else v) for k,v in labels.items()}
        for t in range(rounds+1):
            if t:
                rng.shuffle(keys)
                for k in keys:
                    y = truth[k] * (-1 if rng.random()<noise else 1)
                    for model in models:
                        model.observe(k,y)
            if t not in (0,1,2,3,4,5,10,20,rounds):
                continue
            for model in models:
                for shifted in (True,False):
                    subset = [k for k in keys if (k in changed)==shifted]
                    preds = [model.predict(k)*truth[k] for k in subset]
                    active = [model.winner(k) for k in subset if k in model.groups]
                    yield dict(seed=seed,mode=model.mode,noise=noise,phase=phase,t=t,
                               group='changed' if shifted else 'stable',
                               accuracy=100*mean(1 if p>0 else .5 if p==0 else 0 for p in preds),
                               mse=mean((1-p)**2 for p in preds),
                               coverage=len(active)/len(subset),
                               rate=mean(model.rate(c) for c in active) if active else '',
                               local_error=mean(c.surprise for c in active) if active else '',
                               **stats(model))


if __name__=='__main__':
    Path('v7').mkdir(exist_ok=True)
    save('local.csv',[r for noise in (0,.1) for seed in range(20) for r in trial(seed,noise)])
