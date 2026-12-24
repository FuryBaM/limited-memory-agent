"""Report switch recovery per seed and render the four requested measures."""
import matplotlib.pyplot as plt
import pandas as pd

from adaptation_report import BASE, first
from adaptive import PHASES, POLICIES

COLORS = dict(zip(POLICIES, ['#2269a2', '#69737d', '#008260', '#b65b00', '#873c97']))


def summarize(data):
    rows = []
    for (policy, seed, phase), g in data.groupby(['policy', 'seed', 'phase']):
        if phase == 'A1':
            continue
        g = g.sort_values('elapsed').set_index('elapsed')
        w = g.win_pct
        n = g.known_updates.sum()
        error = (g.mean_surprise * g.known_updates).sum() / n if n else None
        rows.append(dict(policy=policy, seed=seed, phase=phase, start_pct=w.iloc[0],
                         first_above=first(w, BASE, 1), recovery=first(w, BASE, 3),
                         tail_pct=w.tail(5).mean(), mean_surprise=error,
                         **{k: g[k].iloc[-1] for k in g if k.endswith(
                             ('_survival_pct', '_same_value_pct', '_a_count'))}))
    return pd.DataFrame(rows)


def chart(data, report):
    fig = plt.figure(figsize=(14, 10), layout='constrained')
    grid = fig.add_gridspec(3, 2, height_ratios=[1.5, 1, 1.15])
    wins, errors = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :])
    times, archive = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    length = data.elapsed.max()
    for ax in (wins, errors, times, archive):
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y' if ax in (wins, errors) else 'x', color='#e6eaee')
    for ax, metric, title in [(wins, 'win_pct', 'Победы против случайного игрока, %'),
                              (errors, 'mean_surprise', 'Средняя ошибка на известных ходах за интервал')]:
        ax.set_title(title, loc='left', weight='bold')
        ax.axvspan(length, 2 * length, color='#f3f2ef')
        ax.set_xlim(0, 3 * length)
        for p, col in COLORS.items():
            if metric == 'mean_surprise' and not p.startswith('surprise'):
                continue
            for phase in PHASES:
                g = data[(data.policy == p) & (data.phase == phase)]
                y = g.groupby('games')[metric].mean()
                ax.plot(y.index, y, color=col, lw=2, label=p if phase == 'A1' else None)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.09), ncol=5,
                  fontsize=9, frameon=False)
    wins.axhline(BASE, color='#333', ls='--', lw=1)
    errors.set_xlabel('Партий с начала обучения')
    times.set_title('Восстановление, партий', loc='left', weight='bold')
    for j, phase in enumerate(('B', 'A2')):
        for i, p in enumerate(POLICIES):
            g = report[(report.policy == p) & (report.phase == phase)]
            vals = g.recovery.dropna()
            y = i + (j - 0.5) * .36
            val = vals.median() if len(vals) else 0
            times.barh(y, val, height=.31, color=['#326592', '#d48638'][j],
                       label=phase if not i else None)
            times.text(val + 90, y, f'{val:.0f}  ({len(vals)}/{len(g)})' if len(vals)
                       else f'—  (0/{len(g)})', va='center', fontsize=9)
    times.set_xlim(0, max(2500, report.groupby(['phase', 'policy']).recovery.median().fillna(0).max() * 1.55))
    times.set_yticks(range(5), POLICIES)
    times.invert_yaxis()
    times.legend(frameon=False, ncol=2, loc='upper right')
    times.set_xlabel('Медиана среди восстановившихся (число серий)')
    archive.set_title('Записи A1, сохранившиеся к концу B, %', loc='left', weight='bold')
    b = report[report.phase == 'B']
    for i, p in enumerate((*POLICIES, 'только архив')):
        long = i == 5
        group = b[b.policy == ('dual_memory' if long else p)]
        label = 'long' if long else 'all'
        val = group[label + '_survival_pct'].mean()
        same = group[label + '_same_value_pct'].mean()
        for v, c, name in [(val, '#aac4d9', 'Выжили'), (same, '#285876', 'Та же оценка')]:
            archive.barh(i, v, height=.64, color=c, label=name if i == 0 else None)
        archive.text(val + 1, i, f'{val:.1f}', va='center', fontsize=9)
    archive.set_yticks(range(6), [*POLICIES, 'dual · архив'])
    archive.set_xlim(0, 111)
    archive.invert_yaxis()
    archive.legend(loc='lower center', bbox_to_anchor=(.5, -.25), frameon=False, ncol=2)
    fig.suptitle('Обычные → поддавки → обычные     •     200 ячеек, с симметрией',
                 weight='bold', fontsize=16)
    fig.savefig('adaptive.png', dpi=150)


if __name__ == '__main__':
    df = pd.read_csv('adaptive.csv')
    summary = summarize(df)
    summary.round(6).to_csv('adaptive_recovery.csv', index=False)
    chart(df, summary)
