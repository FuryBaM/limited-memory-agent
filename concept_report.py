"""Render the learned graph and frozen predictions without training signals."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from world_report import message


def build(folder=Path('v6')):
    grouped = defaultdict(list)
    with (folder/'runs.csv').open() as f:
        for row in csv.DictReader(f):
            grouped[row['world'],row['mode'],row['phase'],int(row['elapsed'])].append(row)
    with (folder/'summary.csv').open('w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        metrics = ('accuracy','damage_pct','brier','contacts','injuries','net','used')
        out.writerow(['world','mode','phase','elapsed','n',*metrics])
        for key, rows in grouped.items():
            out.writerow([*key,len(rows),*[round(mean(float(r[k]) for r in rows),6) for k in metrics]])
    if not (folder/'snapshots.json').exists():
        return
    data = []
    for snap in json.loads((folder/'snapshots.json').read_text()):
        plans = [message(p,snap['predictions']) for p in snap['predictions']]
        data.append([snap['world'],snap['phase'],snap['elapsed'],plans,snap['program']])
    if not data:
        return
    template = Path(__file__).with_name('concept_view.html').read_text()
    (folder/'demo.html').write_text(template.replace('/*DATA*/[]',json.dumps(data,separators=(',',':'))+'\n'))


if __name__=='__main__':
    for folder in map(Path,('v6','v6/check','v6/pilot')):
        if (folder/'runs.csv').exists():
            build(folder)
