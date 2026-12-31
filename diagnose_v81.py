"""Cross motor decoding with price on identical external descriptions."""
import json
from pathlib import Path
from statistics import mean
from diagnose_v78 import chain
from mara.dialogue80 import Core80, LocalField
from mara.dialogue81 import Core81, MotorCompetition, SpeechField, UNIT
from mara.sequence import PredictiveCompetition


class RawField(LocalField):
    def competition(self):
        return MotorCompetition(self.cue)


class RawUnit(Core80):
    event_type = RawField

    def _turn(self,o,s,nodes,signal,tokens,evidence=0.):
        result = super()._turn(o,s,nodes,signal,tokens,evidence)
        if isinstance(evidence,MotorCompetition) and result.allow_speech:
            price = UNIT*self.metabolism.effort_scale(o.speaker_id,evidence.familiarity)*evidence.effort_factor
            credits = int(max(0.,self.energy-evidence.search_cost)/price)
            if len(evidence.output)>credits:
                evidence.output = evidence.output[:credits+1].rpartition(" ")[0]
            evidence.emitted_cost = len(evidence.output)*price
        return result


class FixedContest(MotorCompetition):
    motor_cost = PredictiveCompetition.motor_cost


class FixedField(SpeechField):
    def competition(self):
        contest = FixedContest(self.cue)
        contest.sources = self.sources
        return contest


class MotorFixed(Core81):
    event_type = FixedField

    def _turn(self,o,s,nodes,signal,tokens,evidence=0.):
        result = super()._turn(o,s,nodes,signal,tokens,evidence)
        if isinstance(evidence,FixedContest) and result.allow_speech:
            scale = self.metabolism.effort_scale(o.speaker_id, evidence.familiarity)*evidence.effort_factor
            evidence.emitted_cost = evidence.motor_cost(evidence.output,scale)
        return result


ARMS = dict(v80=Core80, unit_only=RawUnit, fixed_motor=MotorFixed, v81=Core81)


def fresh(seed=42):
    return Core81(seed=seed, backend="py", precision="int4_sr")


def observe(c, text):
    energy = c.energy
    t = c.hear(text)
    return dict(text=text, before=energy, after=c.energy, output=t.text, source=t.source,
                cost=t.action_cost, activity=c.activity80)


def trial(cls, seed, pause=5., **options):
    lines, questions = chain(seed, **options)
    probes = []
    peak = 0
    for q, answer in questions:
        # Independent live sessions. No feedback, expected answer or restart between attempts.
        c = cls(seed=seed, backend="py", precision="int4_sr")
        history = []
        for text in lines:
            history.append(observe(c,text))
            c.advance(pause)
        first = observe(c,q)
        c.advance(pause)
        repeat = observe(c,q)
        probes.append(dict(first=first, repeat=repeat, expected=answer))
        peak = max(peak,c.memory.peak)
    return dict(seed=seed, peak=peak, history=history, probes=probes)


def summarize(runs):
    def score(stage):
        rows = [(p[stage],p["expected"]) for r in runs for p in r["probes"]]
        normalized = [r["output"].strip(" .!?").casefold() for r,_ in rows]
        correct = sum(word==e for word,(_,e) in zip(normalized,rows))
        silent = sum(not r["output"] for r,_ in rows)
        return dict(total=len(rows), correct=correct, silent=silent, wrong=len(rows)-correct-silent,
                    predicted=sum(r["activity"]["prediction"]==e for r,e in rows),
                    energy=mean(r["before"] for r,e in rows),
                    cost=mean(r["cost"] for r,e in rows))
    return dict(first=score("first"), repeat=score("repeat"), peak=max(r["peak"] for r in runs))


def evaluate(seeds=range(20)):
    groups = {k:[] for k in (*ARMS,"reverse","broken")}
    for seed in seeds:
        for k,g in groups.items():
            g.append(trial(ARMS.get(k,Core81),seed,reverse=k=="reverse",broken=k=="broken"))
        print("V81", seed, flush=True)
    return dict(version=81, pause=5, unit=UNIT, groups=groups,
                summary={k:summarize(g) for k,g in groups.items()})


if __name__=="__main__":
    Path("mara_v81.json").write_text(json.dumps(evaluate(), ensure_ascii=False, allow_nan=False),
                                     encoding="utf8")
