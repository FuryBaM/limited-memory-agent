"""Build a read-only Russian demo from frozen V5 decisions and summary data."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from world_v5 import SENSORS, VALUES


def message(prediction, alternatives):
    """No access to outcome, simulator, phase, hidden rule or learning state."""
    x = prediction['x']
    contrast = []
    for other in alternatives:
        changes = [i for i, (a,b) in enumerate(zip(x,other['x'])) if a != b]
        if len(changes)==1 and other['action'] != prediction['action']:
            i = changes[0]
            contrast.append(dict(field=SENSORS[i], value=VALUES[i][other['x'][i]],
                                 action=other['action']))
    return dict(action=prediction['action'], source=prediction['layer'],
                benefit=prediction['probability'], weight=prediction['support'],
                evidence={SENSORS[i]:VALUES[i][v] for i,v in prediction['condition']},
                contrast=contrast)


def build(folder=Path('v5')):
    with (folder/'runs.csv').open() as f:
        grouped = defaultdict(list)
        for row in csv.DictReader(f):
            grouped[row['world'],row['mode'],row['phase'],int(row['elapsed'])].append(row)
    with (folder/'summary.csv').open('w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        metrics = ('accuracy','damage_pct','brier','contacts','injuries','net','used')
        out.writerow(['world','mode','phase','elapsed','n',*metrics])
        for key, rows in grouped.items():
            out.writerow([*key,len(rows),*[round(mean(float(r[k]) for r in rows),6) for k in metrics]])
    data = []
    for snap in json.loads((folder/'snapshots.json').read_text()):
        plans = [message(p,snap['predictions']) for p in snap['predictions']]
        data.append([snap['world'],snap['phase'],snap['elapsed'],plans])
    template = Path(__file__).with_name('world_view.html').read_text()
    (folder/'demo.html').write_text(template.replace('/*DATA*/[]',json.dumps(data,separators=(',',':'))))


if __name__=='__main__':
    build()
