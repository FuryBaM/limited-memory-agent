"""Independent fixed-configuration check after selection on seeds 0-4."""
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from dual_v4 import run
from dual_v4_report import diagnostics


if __name__ == '__main__':
    out = Path('v4/validation')
    out.mkdir(parents=True, exist_ok=True)
    with Pool(2) as pool:
        result = pool.map(run, [('v4_antideadlock_core60', i, 10000) for i in range(5, 15)])
    games, _, probes, episodes = [pd.DataFrame([row for batch in batches for row in batch])
                                   for batches in zip(*result)]
    if episodes.empty:
        episodes = pd.DataFrame(columns='policy seed start end duration moves fast archive unknown explore'.split())
    runs = diagnostics(games, episodes, probes)
    for name, data in [('games',games), ('probe',probes), ('episodes',episodes), ('runs',runs)]:
        data.round(6).to_csv(out/(name+'.csv'),index=False)
    print(runs[['seed','B','recovery','A2_50','A2_100','A2','core_same_pct']].round(2).to_string(index=False))
    print(runs.mean(numeric_only=True).round(3))
