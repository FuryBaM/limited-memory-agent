"""Execute the emitted plan independently and verify every spoken move and effect."""
import csv
from pathlib import Path
from lab_v8 import Lab, Mind, READINGS, TASKS, language, explore

# Independent Russian reference, used only in scoring.
MOVES = (('Сдвину рычаг влево.', 'Сдвину рычаг вправо.'),
         ('Переключу тумблер влево.', 'Переключу тумблер вправо.'),
         ('Поверну ключ влево.', 'Поверну ключ вправо.'))


def score(lab,agent,goal,freeze=False):
    result = agent.ask(TASKS[goal-7],freeze=freeze)
    correct = lab.correct(result,goal)
    gold = ' '.join(t for (device,side),s in result.steps
                    for t in (MOVES[device][side],READINGS[s-1]))
    return int(correct),int(correct and gold==result.text),result.peak


def run(seed,mode):
    lab,agent = Lab(seed),Mind('local' if mode=='frozen' else mode)
    language(agent)
    explore(agent,lab,224)
    for phase in ('A','B','A2'):
        if phase!='A':
            lab.swap(7)
        last = 0
        for t in ([0] if phase=='A' else [0,14,28,70]):
            explore(agent,lab,t-last)
            last = t
            for goal in range(7,15):
                frozen = mode=='frozen'
                ok,text,peak = score(lab,agent,goal,frozen)
                assert peak<=200
                yield dict(seed=seed,mode=mode,phase=phase,observations=t,
                           goal=goal,plan=ok,text=text,peak=peak)


if __name__=='__main__':
    Path('v8').mkdir(exist_ok=True)
    with open('v8/trials.csv','w',newline='') as f:
        out = csv.DictWriter(f, 'seed mode phase observations goal plan text peak'.split(),
                             lineterminator='\n')
        out.writeheader()
        for seed in range(20):
            for mode in ('local','fixed','frozen'):
                out.writerows(run(seed,mode))
