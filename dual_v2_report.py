"""Summaries and plots for dual_v2.py. No learning is performed here."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from adaptation import PHASES
from adaptation_report import first, BASE
from dual_v2 import SPLITS, POLICIES

FAST, ARCHIVE = '#12689c', '#bd511b'
COLORS = [FAST, ARCHIVE, '#08765a', '#67697b', '#9552a0']
LABELS = ['80 / 120', '100 / 100', 'surprise_adaptive', 'oracle_reset', 'dual_memory']


def summarize(df):
    rows = []
    for (policy, seed, phase), g in df.groupby(['policy', 'seed', 'phase'], sort=False):
        g = g.set_index('elapsed').sort_index()
        w = g.win_pct
        rows.append(dict(policy=policy, seed=seed, phase=phase, start_pct=w.iloc[0],
                         first_above=first(w, BASE, 1), recovery=first(w, BASE, 3),
                         tail_pct=w.tail(5).mean(), last_pct=w.iloc[-1],
                         archive_a_count=g.long_a_count.iloc[-1] if phase == 'B' else None,
                         survived_pct=g.long_survival_pct.iloc[-1] if phase == 'B' else None,
                         same_pct=g.long_same_value_pct.iloc[-1] if phase == 'B' else None))
    return pd.DataFrame(rows)


def style(ax):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e0e6ea')


def timeline(ax, n):
    style(ax)
    ax.axvspan(n, 2*n, color='#f0f0ec', zorder=-2)
    for x in (n, 2*n):
        ax.axvline(x, color='#596773', lw=1, ls='--')
    ax.set_xlim(0, 3*n)
    ax.set_xticks([i*n/2 for i in range(7)])


def trust_chart(data, out):
    n = data.games.max() / 3
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), width_ratios=[2.3, 1, 1],
                             layout='constrained', sharey=True)
    for i, policy in enumerate(SPLITS):
        g = data[data.policy == policy].groupby('games').mean(numeric_only=True)
        for j, ax in enumerate(axes[i]):
            timeline(ax, n)
            for name, color, label in [('fast', FAST, 'Быстрый буфер'),
                                       ('archive', ARCHIVE, 'Архив')]:
                ax.plot(g.index, g['surprise_'+name], color=color, lw=1.3 if not j else 2,
                        label=label, marker='.' if j else None)
            if j:
                x = j*n
                width = min(n/2, 500)
                ax.set_xlim(x-width, x+width)
                ax.set_xticks([x-width, x, x+width])
            else:
                ax.set_ylabel(LABELS[i] + '   ·   Средняя ошибка')
            if not i:
                ax.set_title(['Вся серия', 'Переход A1 → B', 'Переход B → A2'][j])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center',
               frameon=False, ncol=2)
    fig.suptitle('Ошибка предсказания на последних 100 известных ходах каждого уровня',
                 fontsize=16, weight='bold')
    fig.savefig(out / 'trust.png', dpi=145)
    plt.close(fig)


def decisions(data, out):
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), layout='constrained')
    n = data.games.max()/3
    for i, policy in enumerate(SPLITS):
        ax = axes[i]
        timeline(ax, n)
        sub = data[(data.policy == policy) & (data.moves > 0)]
        g = sub.groupby('games').sum(numeric_only=True)
        shares = [100*g[k+'_moves']/g.moves for k in ('fast','archive','explore','unknown')]
        ax.stackplot([0, *g.index], *[[s.iloc[0], *s] for s in shares],
                     colors=[FAST, ARCHIVE, '#cea94b', '#dfe5ea'],
                     labels=['Быстрый буфер', 'Архив', 'Исследование', 'Нет записей'],
                     step='pre')
        for x in (n, 2*n):
            ax.axvline(x, ls='--', color='black', lw=1)
        ax.set_ylim(0, 100)
        ax.set_ylabel(LABELS[i] + '   ·   Доля ходов, %')
    axes[-1].set_xlabel('Партий с начала обучения')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center',
               frameon=False, ncol=4)
    fig.suptitle('Кто определял ход в каждом интервале из 25 партий', weight='bold', fontsize=16)
    fig.savefig(out / 'decisions.png', dpi=145)
    plt.close(fig)


def wins(data, out):
    fig, ax = plt.subplots(figsize=(13, 5), layout='constrained')
    timeline(ax, data.elapsed.max())
    ax.axhline(BASE, ls=':', color='#333', label='Случайная игра')
    for p, name, c in zip(POLICIES, LABELS, COLORS):
        for phase in PHASES:
            sub = data[(data.policy == p) & (data.phase == phase)]
            g = sub.groupby('games').win_pct.mean()
            ax.plot(g.index, g, color=c, label=name if phase=='A1' else None, lw=2)
            ax.scatter(g.index[0], g.iloc[0], color=c, s=20)
    ax.set_ylabel('Победы, %')
    ax.set_xlabel('Партий с начала обучения')
    ax.set_title('Обычные → поддавки → обычные   ·   200 ячеек', weight='bold', fontsize=16)
    fig.legend(loc='outside lower center', ncol=6, frameon=False)
    fig.savefig(out / 'wins.png', dpi=145)
    plt.close(fig)


def early_chart(trace, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained', sharey=True)
    for ax, phase, title in zip(axes, ('B', 'A2'), ('Переход в поддавки', 'Возврат обычных правил')):
        style(ax)
        ax.axhline(BASE, ls='--', color='#555', label='Случайная игра')
        for p, c, label in zip(SPLITS, COLORS, LABELS):
            sub = trace[(trace.policy == p) & (trace.phase == phase)]
            y = sub.groupby('elapsed').early_win_pct.mean().dropna()
            ax.plot(y.index, y, marker='.', color=c, label=label, lw=2)
        ax.set_title(title, weight='bold')
        ax.set_xlabel('Партий с момента смены правил')
    axes[0].set_ylabel('Победы, %')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center',
               frameon=False, ncol=3)
    fig.savefig(out / 'early.png', dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('v2'))
    out = parser.parse_args().output
    df = pd.read_csv(out / 'games.csv')
    trace = pd.read_csv(out / 'trust.csv')
    stats = summarize(df)
    stats.round(6).to_csv(out / 'recovery.csv', index=False)
    summary = stats.groupby(['policy', 'phase'], sort=False).agg(
        n=('seed','size'), recovered=('recovery','count'), median=('recovery','median'),
        zero=('recovery',lambda r: r.eq(0).sum()), start_pct=('start_pct','mean'),
        tail_pct=('tail_pct','mean'), last_pct=('last_pct','mean'),
        survived_pct=('survived_pct','mean'), same_pct=('same_pct','mean'))
    summary.round(6).to_csv(out / 'summary.csv')
    print(summary.round(2).to_string())
    trust_chart(trace, out)
    decisions(trace, out)
    early_chart(trace, out)
    wins(df, out)


if __name__ == '__main__':
    main()
