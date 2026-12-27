"""Error-driven linear association over speaker-local transition traces."""
from collections import defaultdict
from dataclasses import replace
from math import hypot
from .sequence import NEXT
from .dialogue43 import Core43, UnifiedField


def features(text):
    return tuple(enumerate(text.split()))


def predict(rows, cue):
    """Fit a transient delta-rule readout by relaxation.

    W = (X.T D X + ridge I)^-1 X.T D Y maps input to successor features.
    Compute only the projection needed for this query. Residual relaxation
    redistributes credit across co-active inputs, including negative evidence.
    Persistent weights live in the bounded V43 traces (trust, eta and heat).
    """
    query = features(cue)
    if not query or not rows:
        return
    inputs = [features(r.cue) for r in rows]
    weights = [r.strength * r.heat/(1 + r.heat) for r in rows]
    degree = defaultdict(float)
    for keys, weight in zip(inputs, weights):
        for key in keys:
            degree[key] += weight
    if not any(degree[key] for key in query):
        return
    # Solve (X.T D X + ridge I) z = query by damped Jacobi iterations.
    # The maximum number of simultaneous features bounds the normalized step.
    step = 1 / max(map(len, inputs))
    z = defaultdict(float)
    for _ in range(64):
        error = defaultdict(float, dict.fromkeys(query, 1.))
        for keys, weight in zip(inputs, weights):
            activity = weight * sum(z[k] for k in keys)
            for k in keys:
                error[k] -= activity
        for k, d in degree.items():
            if d:
                z[k] += step * (error[k] - .002*z[k]) / (d + .002)

    logits = defaultdict(lambda: defaultdict(float))
    coverage = 0.
    for keys, weight, row in zip(inputs, weights, rows):
        vote = weight * sum(z[k] for k in keys)
        coverage += vote * sum(k in query for k in keys)
        words = row.value.split()
        for i, word in enumerate([*words, None]):
            logits[i][word] += vote
    result = []
    support = min(1., max(0., coverage/len(query)))
    for options in logits.values():
        word = max(options, key=options.get)
        rival = max([0.] + [v for k,v in options.items() if k != word])
        support = min(support, options[word] - rival)
        if support <= 0:
            return
        if word is None:
            text = ' '.join(result)
            if text and len(text) <= 128:
                evidence = sum(degree[k] for k in query) / len(query)
                yield text, support**2 * evidence / (evidence + .1), "links"
            return
        result.append(word)


class PlasticLinks(UnifiedField):
    def __init__(self, core, sid, text):
        super().__init__(core, sid, text)
        self.links = {}

    def project_links(self, cue):
        if cue not in self.links:
            self.links[cue] = tuple(predict(self.rows, cue))
        return self.links[cue]

    def compose(self):
        return self.project_links(self.cue)

    def read(self, role, cue):
        rows, forecast = super().read(role, cue)
        # Use the same pre-observation projection for speech and surprise.
        if role == NEXT:
            for text, support, _ in self.project_links(cue):
                vector = self.encode(text)
                prior = forecast.prediction or (0.,)*len(vector)
                mixed = tuple((1-support)*p + support*v for p,v in zip(prior, vector))
                fam = 1 - (1-forecast.familiarity)*(1-support)
                forecast = replace(forecast, prediction=mixed, familiarity=fam,
                                   confidence=fam*min(1., hypot(*mixed)))
        return rows, forecast

    def prepare(self, *args):
        super().prepare(*args)
        # Parsing may identify a correction. Its weight follows ordinary evidence.
        self.revision = False


class Core44(Core43):
    field_type = PlasticLinks
