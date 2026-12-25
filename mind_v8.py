"""Predict outcomes and ground words with V7. Temporary weights share the 200-cell budget."""
import re
from dataclasses import dataclass
from plasticity import Pool


def words(text):
    return re.findall(r"[а-яёa-z0-9-]+|[.,!?]", text.lower())


@dataclass(frozen=True)
class Answer:
    text: str
    steps: tuple
    goal: int | None
    simulated: int
    peak: int
    trace: tuple = ()


class Mind:
    def __init__(self, mode='local', bits=4):
        self.memory = Pool(mode)
        self.bits = bits

    def hear(self, signal, utterance):
        # Teacher forcing. Only individual next-token weights survive.
        prev = ''
        for token in words(utterance)+['']:
            self.memory.observe((('say',signal,prev),token),1)
            prev = token

    def hear_moves(self, examples):
        # Align equal-length demonstrations by position. Infer which motor
        # component predicts each word. Reject ambiguous training data.
        rows = [(move,words(sentence)+['']) for move,sentence in examples]
        if len({len(t) for _,t in rows}) != 1:
            raise ValueError('expected aligned utterances')
        for pos in range(len(rows[0][1])):
            for axis in (None,0,1):
                pairs = {(a[axis] if axis is not None else None,t[pos]) for a,t in rows}
                if len(dict(pairs))==len(pairs):
                    for val,token in sorted(pairs):
                        self.memory.observe((('move',pos,axis,val),token),1)
                    break
            else:
                raise ValueError('word cannot be inferred from one component')

    def label(self, sensor, word):
        self.memory.observe((('want',word.lower()),sensor),1)

    def read(self, context):
        options = [(self.memory.predict((s,a)),a) for s,a in self.memory.groups
                   if s==context]
        if not options:
            return None
        best, answer = max(options)
        if best<=0 or sum(v==best for v,_ in options)>1:
            return None
        return answer

    def speak(self, signal):
        prev, out = '', ''
        for pos in range(16):
            if signal[0]=='motor':
                move = signal[1]
                token = None
                for axis in (None,0,1):
                    value = None if axis is None else move[axis]
                    token = self.read(('move',pos,axis,value))
                    if token is not None:
                        break
            else:
                token = self.read(('say',signal,prev))
            if token is None:
                return ''
            if not token:
                return out
            if token not in '.,!?':
                out += ' ' if out else ''
            out += token if out else token.capitalize()
            prev = token
        return ''

    def keys(self, sensor, motor):
        return [(('next',sensor,motor),i) for i in range(self.bits)]

    def observe(self, sensor, motor, outcome):
        # Zero prior. Even the first bit is learned with a plastic update.
        for bit,key in enumerate(self.keys(sensor,motor)):
            if key not in self.memory.groups:
                self.memory.observe(key,0.)
            self.memory.observe(key,1. if outcome & (1<<bit) else -1.)

    def imagine(self, sensor, motor):
        output = 0
        for i,key in enumerate(self.keys(sensor,motor)):
            weight = self.memory.predict(key)
            if abs(weight)<.2:
                return None
            if weight>0:
                output |= 1<<i
        return output

    def experiment(self, available):
        def uncertainty(pair):
            cells = [self.memory.winner(k) for k in self.keys(*pair)]
            if None in cells:
                return 2.
            return max(c.surprise + (1-c.confidence)*.5 for c in cells)
        return max(available,key=uncertainty)

    def ask(self, question, start=0, horizon=3, freeze=False):
        targets = {self.read(('want',w)) for w in words(question)} - {None}
        unknown = self.speak(('unknown',))
        size = len(self.memory.slots)
        if len(targets)!=1:
            return Answer(unknown,(),None,0,size)
        goal = targets.pop()
        pairs = sorted({(s[1],s[2]) for s,_ in self.memory.groups if s[0]=='next'})
        if not pairs or size+len(pairs)>self.memory.capacity:
            return Answer(unknown,(),goal,0,size)
        # Temporary V7 cells use only currently free slots. Imagined outcomes
        # must not leak into empirical weights or their surprise estimates.
        work = Pool(self.memory.mode,self.memory.capacity-size)
        for pair in pairs:
            work.observe(pair,0.)
        trace = []
        for _ in range(horizon):
            # Synchronous TD backups. One sweep can propagate value one step.
            best = {}
            for pair in pairs:
                best[pair[0]] = max(best.get(pair[0],0.),work.predict(pair))
            for pair in pairs:
                pred = self.imagine(*pair)
                target = 1. if pred==goal else .9*best.get(pred,0.)
                if not freeze:
                    work.observe(pair,target)
            trace.append(tuple((a,work.predict((s,a))) for s,a in pairs if s==start))
        peak = size+work.peak
        sensor,steps = start,[]
        for _ in range(horizon):
            options = [(work.predict((s,a)),a) for s,a in pairs if s==sensor]
            if not options or max(options)[0]<=0:
                break
            motor = max(options)[1]
            sensor = self.imagine(sensor,motor)
            steps.append((motor,sensor))
            if sensor==goal:
                parts = [self.speak(signal) for a,b in steps
                         for signal in [('motor',a),('sensor',b)]]
                return Answer(' '.join(parts) if all(parts) else unknown,
                              tuple(steps),goal,len(pairs)*horizon,peak,tuple(trace))
        return Answer(unknown,(),goal,len(pairs)*horizon,peak,tuple(trace))
