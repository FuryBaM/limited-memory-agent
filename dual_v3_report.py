"""Aggregate per-seed outcomes. Plot actual occupancies and move sources."""
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from adaptation_report import BASE, first
from dual_v3 import POLICIES, PHASES, INTERVAL

LABELS = dict(zip(POLICIES, ['V3 · 80/120', 'V3 · 100/100', 'V3 · ядро 80',
                              'V3 · ядро 60', 'V2 · 80/120', 'surprise_adaptive']))
FAST, LONG = '#146997', '#bd521e'
COLORS = ['#7c59b5', '#c68b07', FAST, LONG, '#697383', '#008162']


def summarize(df):
    rows = []
    for (p, seed), g in df.groupby(['policy','seed'], sort=False):
        r = dict(policy=p, seed=seed)
        for phase in PHASES:
            part = g[g.phase == phase].sort_values('elapsed').set_index('elapsed')
            standard = part[(part.index % INTERVAL == 0) | (part.index == part.index.max())]
            r[phase] = standard.win_pct.tail(5).mean()
            if phase == 'B':
                r['recovery'] = first(standard.win_pct, BASE, 3)
                r['last_B'] = standard.win_pct.iloc[-1]
                for k in ('archive_n','archive_pct','archive_same_pct','core_n','core_pct','core_same_pct'):
                    r[k] = standard[k].iloc[-1]
            if phase == 'A2':
                for t in (0,25,50,100,500):
                    r[f'A2_{t}'] = part.win_pct.get(t)
        rows.append(r)
    data = pd.DataFrame(rows)
    data['recovery'] = pd.to_numeric(data.recovery)
    return data


def timeline(ax, length):
    ax.set_xlim(0, 3*length)
    ax.set_xticks([i*length/2 for i in range(7)])
    ax.spines[['top','right','left']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e6eaed')
    for x in (length, 2*length):
        ax.axvline(x, color='#35383a', lw=1, ls='--', zorder=5)


def panels(trace, out, sizes):
    policies = POLICIES[:4] if sizes else POLICIES[:5]
    fig, axes = plt.subplots(len(policies), 1, figsize=(13, 9), layout='constrained', sharex=True)
    for ax, p in zip(axes, policies):
        sub = trace[(trace.policy == p) & (trace.moves > 0)]
        timeline(ax, sub.elapsed.max())
        ax.set_ylabel(LABELS[p], weight='bold')
        if sizes:
            g = sub.groupby('games').mean(numeric_only=True)
            x = [0, *g.index]
            for k, c, label in [('fast', FAST, 'Быстрый'), ('archive', LONG, 'Архив')]:
                ax.plot(x, [0, *g[k]], color=c, lw=1.6, label=label)
                ax.plot(g.index, g['cap_'+k], color=c, ls=':', lw=1)
            ax.plot(x, [0, *(g.fast + g.archive)], color='#233234', lw=1.3, label='Сумма')
            ax.set_ylim(0, 210)
            ax.set_yticks([0,60,100,140,200])
        else:
            g = sub.groupby('games').sum(numeric_only=True)
            shares = [100*g[k+'_moves']/g.moves for k in ('fast','archive','explore','unknown')]
            ax.stackplot([0, *g.index], *[[s.iloc[0], *s] for s in shares], step='pre',
                         colors=[FAST,LONG,'#e3b444','#dce3e7'],
                         labels=['Быстрый','Архив','Исследование','Нет доступной записи'])
            ax.set_ylim(0, 100)
    axes[-1].set_xlabel('Партий с начала обучения · обычные → поддавки → обычные')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center',
               ncol=4, frameon=False)
    title = ('Среднее число занятых ячеек · пунктиром показана ёмкость' if sizes else
             'Доля ходов по источникам, % · интервалы по 25 партий')
    fig.suptitle(title, fontsize=16, weight='bold')
    fig.savefig(out / ('sizes.png' if sizes else 'sources.png'), dpi=145)
    plt.close(fig)


def wins(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(14,5), layout='constrained',
                             width_ratios=[1.9, 1], sharey=True)
    timeline(axes[0], df.elapsed.max())
    for ax in axes:
        ax.axhline(BASE, ls=':', color='#62676c')
        ax.set_ylim(0,100)
    for p, c in zip(POLICIES, COLORS):
        for phase in PHASES:
            g = df[(df.policy==p) & (df.phase==phase)]
            y = g.groupby('games').win_pct.mean()
            axes[0].plot(y.index, y, color=c, lw=1.8, label=LABELS[p] if phase=='B' else None)
        y = g[g.elapsed<=500].groupby('elapsed').win_pct.mean()
        axes[1].plot(y.index, y, color=c, marker='.', lw=1.8)
    axes[0].set_ylabel('Победы, %')
    axes[0].set_title('A1 → B → A2', weight='bold')
    axes[0].set_xlabel('Партий с начала обучения')
    axes[1].set_title('Возврат обычных правил', weight='bold')
    axes[1].set_xlabel('Партий после возврата')
    axes[1].set_xscale('symlog', linthresh=25)
    axes[1].set_xticks([0,25,50,100,500], labels=['0','25','50','100','500'])
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center',
               ncol=6, frameon=False)
    fig.savefig(out / 'wins.png', dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('v3'))
    out = parser.parse_args().output
    games = pd.read_csv(out/'games.csv')
    trace = pd.read_csv(out/'trace.csv')
    runs = summarize(games)
    runs.round(6).to_csv(out/'runs.csv',index=False)
    groups = runs.groupby('policy', sort=False)
    summary = groups.mean(numeric_only=True).drop(columns=['seed','recovery'])
    summary['recovered'] = groups.recovery.count()
    summary['series'] = groups.size()
    summary['median_recovery'] = groups.recovery.median()
    summary['A2_100_at_least_70'] = groups.A2_100.apply(lambda x: x.ge(70).sum())
    print(summary.round(2).to_string())
    summary.round(6).to_csv(out/'summary.csv')
    sources = trace.groupby(['policy','phase'], sort=False).sum(numeric_only=True)
    fractions = {k:100*sources[k+'_moves']/sources.moves
                 for k in ['fast','archive','explore','unknown','blocked']}
    pd.DataFrame(fractions).round(6).to_csv(out/'shares.csv')
    for sizes in (True, False):
        panels(trace, out, sizes)
    wins(games, out)


if __name__ == '__main__':
    main()
