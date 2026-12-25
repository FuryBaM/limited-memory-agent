"""The lab knows the wiring. Mind receives only readings after one intervention."""
import argparse
from random import Random
from mind_v8 import Mind

EXAMPLES = [((0,0),'Сдвину рычаг влево.'), ((0,1),'Сдвину рычаг вправо.'),
            ((1,0),'Переключу тумблер влево.'), ((2,1),'Поверну ключ вправо.')]
READINGS = ['Загорится красный индикатор.', 'Загорится белый индикатор.',
            'Включится первый контур.', 'Включится второй контур.',
            'Включится третий контур.', 'Включится четвёртый контур.',
            'В комнате станет тепло.', 'Загорится лампа.', 'Заработает вентилятор.',
            'Откроется дверь.', 'Польётся вода.', 'Поднимется лифт.',
            'Прозвучит сигнал.', 'Откроется окно.']
GOALS = ['тепло свет воздух дверь вода лифт сигнал окно'.split(),
         'согреться осветить проветрить выйти напиться подняться позвонить охладить'.split()]
TASKS = ['Как мне согреться?', 'Как осветить комнату?', 'Как проветрить помещение?',
         'Как выйти наружу?', 'Где взять воду, чтобы напиться?', 'Как подняться наверх?',
         'Как позвонить?', 'Как охладить комнату?']


class Lab:
    def __init__(self,seed):
        r = Random(seed)
        self.wiring = {}
        for stage,(lo,hi) in enumerate([(0,1),(1,3),(3,7)]):
            results = list(range(hi,hi+2*(hi-lo)))
            r.shuffle(results)
            for sensor in range(lo,hi):
                for motor in ((stage,0),(stage,1)):
                    self.wiring[sensor,motor] = results.pop()

    def swap(self, goal):
        sensor = next(s for (s,m),y in self.wiring.items() if y==goal)
        a,b = (sensor,(2,0)),(sensor,(2,1))
        self.wiring[a],self.wiring[b] = self.wiring[b],self.wiring[a]
        return [a,b]

    def correct(self, answer, goal):
        sensor = 0
        for motor,expected in answer.steps:
            sensor = self.wiring.get((sensor,motor))
            if sensor!=expected:
                return False
        return sensor==goal


def language(agent):
    agent.hear_moves(EXAMPLES)
    for sensor,phrase in enumerate(READINGS,1):
        agent.hear(('sensor',sensor),phrase)
    agent.hear(('unknown',),'Пока не знаю.')
    for row in GOALS:
        for goal,word in enumerate(row,7):
            agent.label(goal,word)


def explore(agent, lab, n):
    for _ in range(n):
        s,a = agent.experiment(lab.wiring.keys())
        agent.observe(s,a,lab.wiring[s,a])


def demo(seed=0, interactive=False):
    lab,agent = Lab(seed),Mind()
    language(agent)
    print('До опытов —',agent.ask(TASKS[0]).text)
    explore(agent,lab,14*16)
    if interactive:
        print('Цели —', ', '.join(GOALS[0]))
        print('Введите вопрос, /смена для перестановки контактов обогрева или /выход.')
        while True:
            try:
                q = input('> ').strip()
            except EOFError:
                break
            if q=='/выход':
                break
            if q=='/смена':
                lab.swap(7)
                explore(agent,lab,70)
                continue
            print(agent.ask(q).text)
    else:
        for q in TASKS[:2]:
            print(q, agent.ask(q).text)
        lab.swap(7)
        explore(agent,lab,70)
        print('После перестановки контактов и повторных опытов')
        for q in TASKS[:2]:
            print(q, agent.ask(q).text)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--chat',action='store_true')
    p.add_argument('--seed',type=int,default=0)
    args = p.parse_args()
    demo(args.seed,args.chat)
