"""V38 reuses the V37 slot mask and readout. Only authorized spans can be copied."""
from .dialogue38 import ContextPlan, EXTRA
from .voice36 import ANSWER, SUBJECT, examples
from .voice37 import Voice37


class Voice38(Voice37):
    version = "38"
    roles = Voice37.roles + tuple(EXTRA)

    @staticmethod
    def training_plans(count, seed):
        base = iter(Voice37.training_plans(count, seed))
        entities = iter(examples(count, seed + 91))
        for i in range(count):
            role = Voice38.roles[i % len(Voice38.roles)]
            if role == "predicate":
                p = next(entities)
                yield ContextPlan(role, p.subject, "выбирает " + p.answer.lower(), p.confidence)
            elif role == "named":
                p = next(entities)
                yield ContextPlan(role, answer=p.subject, confidence=p.confidence)
            elif role == "ask_name":
                yield ContextPlan(role)
            else:
                yield next(base)

    def actions(self, plan):
        if plan.role not in EXTRA:
            return super().actions(plan)
        if plan.role == "predicate":
            ids = [self.vocab + SUBJECT, *self.tok.encode(" "), self.vocab + ANSWER,
                   *self.tok.encode(".")]
        elif plan.role == "named":
            ids = [*self.tok.encode("Имя — "), self.vocab + ANSWER, *self.tok.encode(".")]
        else:
            ids = self.tok.encode(EXTRA[plan.role])
        return ids + [self.tok.eos_token_id]
