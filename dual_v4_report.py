"""Summaries and diagnostics by run, phase and overlap interval."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from adaptation_report import BASE
from dual_v3_report import summarize, timeline
from dual_v4 import CONFIGS

LABELS = ['Арбитр 60', 'Ценность 60', 'Ценность 80', 'Адаптивный', 'V3 · 60', 'V3 · 80']
COLORS = ['#13724d', '#24589b', '#a3408d', '#d15b00', '#4e5459', '#87703c']


def diagnostics(games, events, probes):
    runs = summarize(games)
    rows = []
    for r in runs.itertuples():
        p, s = r.policy, r.seed
        e = events[(events.policy == p) & (events.seed == s)]
        a = games[(games.policy == p) & (games.seed == s) & (games.phase == 'A2')]
        point = a[a.elapsed == 100]
        sample = probes[(probes.policy == p) & (probes.seed == s) & (probes.layer == 'long')]
        rows.append(dict(overlap=int(len(e)>0), episodes=len(e), duration=e.duration.sum(),
                         longest=e.duration.max() if len(e) else 0,
                         moves=e.moves.sum(), decisions=e.fast.sum()+e.archive.sum(),
                         joint100=point.joint.sum(), random100=(point.win_pct==BASE).sum(),
                         archive_win=sample.normal_win_pct.iloc[0]))
    return pd.concat([runs, pd.DataFrame(rows)], axis=1)


def charts(df, runs, trace, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained', sharey=True,
                             width_ratios=[1.8, 1])
    timeline(axes[0], df.elapsed.max())
    for ax in axes:
        ax.axhline(BASE, color='#666', lw=1, ls=':')
        ax.set_ylim(0, 100)
    for p, name, col in zip(CONFIGS, LABELS, COLORS):
        sub = df[df.policy==p]
        style = '--' if p.startswith('v3') else '-'
        for phase in ['A1','B','A2']:
            part = sub[sub.phase == phase]
            y = part.groupby('games').win_pct.mean()
            axes[0].plot(y.index, y, style, color=col, lw=1.8, label=name if phase=='A1' else None)
        y = part[part.elapsed<=500].groupby('elapsed').win_pct.mean()
        axes[1].plot(y.index, y, style, color=col, lw=1.8, marker='.')
    axes[0].set_title('Обычные → поддавки → обычные', weight='bold')
    axes[0].set_xlabel('Партий с начала обучения')
    axes[0].set_ylabel('Победы, %')
    axes[1].set_title('Возврат в A2', weight='bold')
    axes[1].set_xscale('symlog', linthresh=25)
    axes[1].set_xticks([0,25,50,100,500], labels=['0','25','50','100','500'])
    axes[1].set_xlabel('Партий с момента возврата')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center',
               ncol=6, frameon=False)
    fig.savefig(out/'wins.png', dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout='constrained')
    for i, (p, color) in enumerate(zip(CONFIGS, COLORS)):
        g = runs[runs.policy==p]
        for ax, key in zip(axes, ['archive_win','duration']):
            ax.barh(i, g[key].mean(), color=color, alpha=.65)
            ax.scatter(g[key], [i]*len(g), color='#222', s=18, zorder=3)
    for ax, title in zip(axes, ['Победы архива в обычной игре сразу после B, %',
                               'Партий A2 с двумя ошибками выше порога']):
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.invert_yaxis()
        ax.set_title(title, weight='bold')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_xlim(0,100)
    axes[0].axvline(BASE, color='#666', ls=':')
    fig.supxlabel('Полосы показывают средние, точки — отдельные серии')
    fig.savefig(out/'diagnostics.png', dpi=145)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11,3.5), layout='constrained')
    t = trace[trace.policy=='v4_adaptive_floor']
    timeline(ax,t.elapsed.max())
    for name, color, label in [('floor','#a3408d','Минимум'), ('archive','#24589b','Занято в архиве'),
                               ('fast','#d15b00','Занято в быстром буфере')]:
        g = t.groupby('games')[name]
        y = g.mean()
        ax.fill_between(y.index,g.min(),g.max(),color=color,alpha=.12)
        ax.plot(y.index,y,color=color,label=label)
    ax.set_ylabel('Ячеек')
    ax.set_xlabel('Партий с начала обучения')
    ax.set_title('Адаптивный минимум архива · средние и диапазоны по сериям',weight='bold')
    fig.legend(loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(out/'floor.png',dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('v4'))
    out = parser.parse_args().output
    games, events, probes, trace = [pd.read_csv(out/(k+'.csv'))
                                    for k in ('games','episodes','probe','trace')]
    runs = diagnostics(games, events, probes)
    runs.round(6).to_csv(out/'runs.csv',index=False)
    g = runs.groupby('policy',sort=False)
    cols = ['A1','B','A2_0','A2_25','A2_50','A2_100','A2_500','A2',
            'archive_win','core_n','core_pct','core_same_pct']
    summary = g[cols].mean()
    summary['recovered'] = g.recovery.count()
    summary['median_recovery'] = g.recovery.median()
    summary['series'] = g.size()
    summary['at70_by_100'] = runs[['A2_50','A2_100']].max(axis=1).ge(70).groupby(runs.policy).sum()
    summary.round(6).to_csv(out/'summary.csv')
    counts = g[['overlap','episodes','duration','joint100','random100','moves','decisions']].sum()
    counts['longest'] = g.longest.max()
    counts['decision_pct'] = 100*counts.decisions/counts.moves.where(counts.moves>0)
    counts.round(5).to_csv(out/'overlap.csv')
    print(summary.round(2).to_string(), counts.round(2).to_string(), sep='\n')
    charts(games, runs, trace, out)


if __name__ == '__main__':
    main()
