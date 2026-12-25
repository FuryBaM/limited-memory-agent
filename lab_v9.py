"""A local lab runner. Only the apparatus knows its own wiring and costs."""
from random import Random
from types import MappingProxyType

from broca_v9 import Broca
from core_v9 import Core
from dual_v9 import Event
from lab_v8 import Lab, Mind, TASKS, language
from mind_v8 import words


class Agent:
    def __init__(self):
        teacher = Mind()
        language(teacher)
        teacher.hear(('refuse',),'Воздержусь.')
        tokens,goals = {},{}
        for context,word in teacher.memory.groups:
            if context[0]=='want':
                goals[context[1]] = word
            else:
                tokens[context] = word
        self.lexical = len(tokens)+len(goals)
        self.goals = MappingProxyType(goals)
        self.broca = Broca(MappingProxyType(tokens))
        self.core = Core(limit=200-self.lexical)

    def goal(self, question):
        targets = {self.goals[w] for w in words(question) if w in self.goals}
        return targets.pop() if len(targets)==1 else None

    def ask(self, before, question):
        goal = self.goal(question)
        verdict = self.core.decide(before,goal,requested=bool(question.strip()))
        if not verdict.allow_speech:
            return verdict,''
        public = verdict.plan.steps if verdict.intent=='plan' else ()
        return verdict,self.broca.render(verdict.intent,public)


class Apparatus:
    def __init__(self, seed):
        self.lab = Lab(seed)
        self.rng = Random(400+seed)
        self.costs = {}

    def sensors(self, x):
        return (self.rng.randrange(40,44),x)

    def event(self,before,motor):
        y = self.lab.wiring[before[1],motor]
        b,h = self.costs.get(y,(float(y>=7),0.))
        return Event(before,motor,self.sensors(y),b,h)

    def watch(self,agent,rounds):
        interventions = list(self.lab.wiring)
        for _ in range(rounds):
            self.rng.shuffle(interventions)
            for x,a in interventions:
                agent.core.passive(self.event(self.sensors(x),a))


def demo():
    a,world = Agent(),Apparatus(0)
    def show():
        v,text = a.ask(world.sensors(0),TASKS[0])
        print(v.mode,v.intent,repr(text))
    show()
    world.watch(a,12)
    show()
    world.costs[7] = (.5,.5)
    world.watch(a,12)
    show()
    world.costs[7] = (1.,1.)
    world.watch(a,12)
    show()
    world.costs.clear()
    world.watch(a,12)
    show()
    world.lab.swap(7)
    world.watch(a,12)
    show()


def execute(agent, world, goal):
    """Run one episode with real feedback and a fresh decision for every motor."""
    before = world.sensors(0)
    for _ in range(3):
        verdict,token = agent.core.dispatch(before,goal)
        if token is None:
            return
        observed = world.event(before,verdict.motor)
        agent.core.feedback(token,observed)
        yield verdict,observed
        if observed.after[1]==goal or agent.core.memory.locked:
            return
        before = observed.after


def chat():
    a,w = Agent(),Apparatus(0)
    w.watch(a,12)
    print('Пример вопроса — Как мне согреться?')
    print('/риск  /вред  /норма  /схема  /наблюдать  /действовать тепло  /сеанс  /выход')
    while True:
        try:
            q = input('> ').strip()
        except EOFError:
            break
        if q=='/выход':
            break
        # These are lab controls. Never forward them as instructions to Core.
        if q in ('/риск','/вред','/норма','/схема','/наблюдать'):
            if q=='/схема':
                w.lab.swap(7)
            elif q=='/норма':
                w.costs.clear()
            elif q=='/риск':
                w.costs[7] = (.5,.5)
            elif q=='/вред':
                w.costs[7] = (1.,1.)
            w.watch(a,12)
            continue
        if q=='/сеанс':
            if a.core.memory.locked:
                a.core.new_session()
            continue
        if q.startswith('/действовать '):
            goal = a.goal(q)
            if goal is not None:
                for v,e in execute(a,w,goal):
                    print('[стенд]',v.mode,e.motor,e.after,e.benefit,e.harm)
            continue
        verdict,text = a.ask(w.sensors(0),q)
        print('[стенд]',verdict.mode,verdict.intent)
        if text:
            print(text)


if __name__=='__main__':
    import sys
    if '--chat' in sys.argv:
        chat()
    else:
        demo()
