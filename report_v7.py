"""Summaries and plots. Only the report requires pandas and Matplotlib."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path('v7')
STYLES = {
    'local': ('Локальная', '#007868','o'),
    'global': ('Общая ошибка', '#4159b7','s'),
    'fixed': ('Шаг 0,2', '#ba5c12','^'),
    'single': ('Один прогноз', '#88477e','D'),
}


def report():
    game = pd.read_csv(OUT/'game.csv')
    local = pd.read_csv(OUT/'local.csv')
    for data, name, cols in [(local,'local',['noise','group']), (game,'game',[])]:
        assert data.peak.max() <= 200
        group = data.drop(columns='seed').groupby(cols+['phase','t','mode'], sort=False)
        group.mean().round(6).to_csv(OUT/(name+'_mean.csv'))
    points = game.pivot(index=['mode','seed'],columns=['phase','t'],values='win')
    summary = points[[('A1',10000),('B',10000),('A2',10000)] +
                     [('A2',i) for i in (0,25,50,100,500)]].copy()
    summary.columns = ['A1','B','A2','A2_0','A2_25','A2_50','A2_100','A2_500']
    summary['B_first'] = points['B'].apply(lambda r: next((t for t,v in r.items()
                                                          if v>43.65079),None),axis=1)
    summary.to_csv(OUT/'runs.csv')
    print(summary.groupby(level=0).mean().round(2).to_string())
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    fig.subplots_adjust(left=.07,right=.97,top=.83,bottom=.11,hspace=.45,wspace=.17)
    fig.suptitle('V7   /   Как память реагирует на смену правил',fontsize=19,y=.98)
    shifted = local.query("noise == 0.1 and phase == 'B' and t <= 10")
    for mode,(label,color,marker) in STYLES.items():
        for col,group in enumerate(['changed','stable']):
            a = shifted.query("mode==@mode and group==@group")
            y = a.groupby('t').accuracy.mean()
            axes[0,col].plot(y.index,y,label=label,color=color,marker=marker,ms=5,lw=2)
        for col,ph in enumerate(['B','A2']):
            y = game.query('mode==@mode and phase==@ph').groupby('t').win.mean()
            axes[1,col].plot(range(len(y)),y,color=color,marker=marker,ms=5,lw=2)
            axes[1,col].set_xticks(range(len(y)),[str(t) for t in y.index],fontsize=8)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',
               ncol=4,bbox_to_anchor=(.5,.935),frameon=False)
    for ax,title in zip(axes.flat,['40 изменившихся ситуаций','120 прежних ситуаций',
                                    'Переход в поддавки','Возврат к обычной игре']):
        ax.set_title(title,loc='left',fontweight='bold',pad=10)
        ax.grid(axis='y',alpha=.25)
        ax.spines[['top','right']].set_visible(False)
    for ax in axes[0]:
        ax.set_xlabel('Наблюдений на ситуацию при 10% шума')
        ax.set_ylabel('Точность, %')
    for ax in axes[1]:
        ax.set_ylim(0,85)
        ax.set_xlabel('Партий с начала фазы')
        ax.set_ylabel('Победы, %')
        ax.axhline(43.65079,color='#555',ls=':',lw=1.2)
    fig.text(.07,.02,'Вверху 20 серий, шкалы точности различаются. Внизу 10 серий, шаг по времени неравномерный. Пунктир — случайная игра.',fontsize=9)
    fig.savefig(OUT/'plasticity.png',dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    report()
