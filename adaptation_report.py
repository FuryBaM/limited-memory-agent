"""Create run-level recovery metrics and the comparison figure."""
import pandas as pd
import matplotlib.pyplot as plt

LABELS = {'fifo': 'FIFO', 'heat': 'Heat', 'negative': 'Heat + запреты',
          'decay': 'Остывание', 'decay_negative': 'Остывание + запреты'}
COLORS = ['#0072b2', '#b33c22', '#aa528a', '#008663', '#6740c2']
BASE = 43.65079


def first(series, threshold, count):
    flags = (series > threshold).rolling(count).sum().eq(count)
    hits = series.index[flags]
    return series.index[series.index.get_loc(hits[0]) - count + 1] if len(hits) else None


def summarize(df):
    rows = []
    for (policy, sym, seed, phase), group in df.groupby(['policy', 'symmetry', 'seed', 'phase']):
        if phase == 'A1':
            continue
        group = group.set_index('elapsed').sort_index()
        w = group.win_pct
        tail = w.tail(5).mean()
        rows.append(dict(policy=policy, symmetry=sym, seed=seed, phase=phase,
                         start=w.iloc[0], deficit_pp=BASE-w.iloc[0],
                         drop_pp=group.loss_pct.iloc[0]-w.iloc[0],
                         first_above=first(w, BASE, 1), recovery=first(w, BASE, 3),
                         near_tail=first(w, max(BASE, tail-3), 3), tail_pct=tail,
                         old_end=group.old_slots.iloc[-1], evictions=group.evictions.sum()))
    return pd.DataFrame(rows)


def chart(df):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for sym in (0, 1):
        for j, phase in enumerate(('B', 'A2')):
            ax = axes[sym, j]
            ax.grid(axis='y', color='#e3e7ea')
            ax.axhline(BASE, ls='--', color='#515967', lw=1.4, label='Случайная игра')
            for (policy, label), color in zip(LABELS.items(), COLORS):
                part = df[(df.symmetry == sym) & (df.phase == phase) & (df.policy == policy)]
                avg = part.groupby('elapsed').win_pct.mean()
                ax.plot(avg.index, avg, label=label, color=color, lw=2, marker='.', ms=5)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.set_xticks([0, 1000, 2000, 4000, 6000, 8000, 10000])
            ax.set_xlim(-100, 10100)
            if not j:
                ax.set_ylabel(('С симметрией' if sym else 'Без симметрии') + '\nПобеды, %')
            if not sym:
                ax.set_title(('Обычные → Поддавки', 'Поддавки → Обычные')[j], weight='bold')
            else:
                ax.set_xlabel('Партий после смены правил')
    fig.suptitle('Адаптация после смены правил  ·  200 ячеек памяти', fontsize=17, weight='bold')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .09, 1, .96))
    fig.savefig('adaptation.png', dpi=150)


if __name__ == '__main__':
    data = pd.read_csv('adaptation.csv')
    summarize(data).round(5).to_csv('recovery.csv', index=False)
    chart(data)
