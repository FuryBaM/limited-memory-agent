"""Learn discrete concepts by merging equivalent response profiles."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import combinations
import random

from world_graph import Forecast


@dataclass
class Node:
    left: int
    right: int
    table: dict
    depth: int


@dataclass
class Program:
    width: int
    inputs: tuple
    nodes: list
    root: int

    def encode(self, x):
        values = list(x)
        for node in self.nodes:
            key = values[node.left], values[node.right]
            values.append(node.table.get(key))
        return values[self.root]

    @property
    def depth(self):
        return self.nodes[-1].depth if self.nodes else 0

    @property
    def size(self):
        return 1 + sum(1 + len(n.table) for n in self.nodes)


def mistakes(rows, fields):
    groups = defaultdict(lambda: [0,0])
    for x, y in rows:
        groups[tuple(x[i] for i in fields)][y] += 1
    return sum(min(pair) for pair in groups.values())


def merge(rows, fields, left, right):
    """Two input pairs may share a code if all common contexts agree."""
    rest = [i for i in fields if i not in (left, right)]
    counts = defaultdict(Counter)
    for x, y in rows:
        context = tuple(x[i] for i in rest)
        counts[x[left],x[right]][context] += 1 if y else -1
    profiles = []
    table = {}
    for key in sorted(counts):
        votes = counts[key]
        profile = {k:v>0 for k,v in votes.items() if v}
        matches = []
        for i, known in enumerate(profiles):
            common = known.keys() & profile.keys()
            if common and all(known[k] == profile[k] for k in common):
                matches.append((len(common), -i))
        if matches:
            code = -max(matches)[1]
            profiles[code].update(profile)
        else:
            code = len(profiles)
            profiles.append(profile)
        table[key] = code
    return table, len(profiles)


def induce(rows, max_depth=None, capacity=48):
    if not rows or len({y for _,y in rows}) < 2:
        return None
    width = len(rows[0][0])
    fields = list(range(width))
    # Backward elimination with a single, fixed error allowance.
    ceiling = mistakes(rows, fields) + len(rows)//40
    while len(fields)>1:
        options = []
        for i in fields:
            rest = [j for j in fields if j!=i]
            loss = mistakes(rows, rest)
            cardinality = len({x[i] for x,_ in rows})
            options.append((loss, -cardinality, i))
        loss, _, index = min(options)
        if loss > ceiling:
            break
        fields.remove(index)
    inputs = tuple(fields)
    nodes = []
    depths = [0]*width
    cost = 1
    while len(fields)>1:
        best = None
        for a,b in combinations(fields,2):
            depth = max(depths[a], depths[b])+1
            if max_depth is not None and depth > max_depth:
                continue
            table, classes = merge(rows, fields, a, b)
            if classes < 2 or classes >= len(table) or cost+len(table)+1>capacity:
                continue
            score = (classes/len(table), depth, a, b)
            if best is None or score < best[0]:
                best = score, Node(a,b,table,depth)
        if best is None:
            return None
        _, node = best
        nodes.append(node)
        cost += 1+len(node.table)
        fields.remove(node.left)
        fields.remove(node.right)
        fields.append(len(depths))
        depths.append(node.depth)
        rows = [(x+(node.table[x[node.left],x[node.right]],), y) for x,y in rows]
    return Program(width, inputs, nodes, fields[0])


def fit_cost(program, rows):
    groups = defaultdict(lambda: [0,0])
    for x, y in rows:
        groups[program.encode(x)][y] += 1
    return sum(min(pair) for pair in groups.values()) + 0.5 * sum(len(n.table) for n in program.nodes)


class ConceptAgent:
    """Last 96 contacts, a compact program and two outcome maps."""
    def __init__(self, seed, max_depth=None, simplify=True):
        self.simplify = simplify
        self.rng = random.Random(seed)
        self.max_depth = max_depth
        self.history = deque(maxlen=96)
        self.program = None
        self.contacts = 0
        self.revisions = 0
        self.fast = {}
        self.archive = {}
        self.errors = deque(maxlen=16)
        self.peak = 0

    @property
    def used(self):
        return len(self.history) + (self.program.size if self.program else 0) + len(self.fast) + len(self.archive)

    @staticmethod
    def probability(counts):
        return (counts[1]+1)/(sum(counts)+2)

    def predict(self, x):
        if self.program is not None:
            key = self.program.encode(x)
            if key in self.archive:
                # Both layers are scored on contacts, regardless of which made the choice.
                recent = sum(fast-old for fast,old in self.errors)
                use_fast = recent < -0.5
                counts = (self.fast if use_fast else self.archive)[key]
                return Forecast(self.probability(counts), tuple((i,x[i]) for i in self.program.inputs),
                                sum(counts), 'fast' if use_fast else 'archive')
        return Forecast(0.5, (), 0, 'unknown')

    def act(self, x):
        p = self.predict(x)
        uncertainty = sum(min(a,b) for a,b in self.errors)/max(1,len(self.errors))
        if not p.support or self.rng.random() < 0.12 + 0.28*uncertainty:
            return 'touch'
        return p.action

    def propose(self):
        # The tail of the contact buffer is excluded from hypothesis construction.
        rows = list(self.history)
        split = len(rows)*3//4
        train, check = rows[:split], rows[split:]
        program = induce(train, self.max_depth)
        if self.simplify:
            # Compete with a single sensor. Charge half a training mistake
            # per extra mapping row, excluding the final label counters.
            losses = [mistakes(train,[i]) for i in range(len(train[0][0]))]
            best = min(range(len(losses)), key=losses.__getitem__)
            if program is None or losses[best] <= fit_cost(program, train):
                program = Program(len(losses), (best,), [], best)
        if program is None:
            return
        archive = {}
        for x,y in train:
            key = program.encode(x)
            archive.setdefault(key,[0,0])[y] += 1
        if len(archive)>8:
            return
        hits = 0
        for x,y in check:
            key = program.encode(x)
            if key in archive and (self.probability(archive[key])>0.5)==bool(y):
                hits += 1
        constant = max(Counter(y for _,y in check).values())
        if hits < 0.85*len(check) or hits < constant+2:
            return
        self.program = program
        self.archive = archive
        self.fast = {key:[0.,0.] for key in archive}
        self.errors.clear()
        self.revisions += 1
        for x,y in rows:
            key = program.encode(x)
            if key in self.fast:
                self.update_fast(key,y)

    def update_fast(self, key, y):
        counts = self.fast[key]
        counts[0] *= 0.7
        counts[1] *= 0.7
        counts[y] += 1

    def feedback(self, x, action, reward):
        if action=='pass':
            return
        if action!='touch' or reward not in (-1,1):
            raise ValueError('invalid contact')
        y = int(reward>0)
        self.history.append((tuple(x),y))
        self.contacts += 1
        if self.program:
            key = self.program.encode(x)
            if key in self.archive:
                a = abs(y-self.probability(self.fast[key]))
                b = abs(y-self.probability(self.archive[key]))
                self.errors.append((a,b))
                self.update_fast(key,y)
            else:
                self.errors.append((1.,1.))
        if self.contacts>=48 and self.contacts%24==0:
            if not self.program or (len(self.errors)==16 and
                                    min(map(sum,zip(*self.errors)))>0.34*16):
                self.propose()
        self.peak = max(self.peak,self.used)
        if self.used>200:
            raise RuntimeError('budget exceeded')
