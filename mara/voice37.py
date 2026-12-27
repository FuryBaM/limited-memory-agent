"""One learned role prefix and shared token/pointer head for all V37 speech."""
import torch
from torch import nn
from .dialogue37 import FORMS, ROLES, ThoughtPlan
from .voice36 import Voice36, examples


class Voice37(Voice36):
    version = "37"
    read_width = 192

    def __init__(self, bridge):
        super().__init__(bridge)
        width = self.layers["slots"].embedding_dim
        self.layers["role"] = nn.Linear(len(ROLES) + 1, width * 3).to(self.device)

    def features(self, plan):
        return [plan.role == role for role in ROLES] + [plan.confidence]

    @staticmethod
    def training_plans(count, seed):
        facts = iter(examples(count, seed))
        for i in range(count):
            role = ROLES[i % len(ROLES)]
            if role == "city":
                p = next(facts)
                yield ThoughtPlan(role, p.subject, p.answer + "ск", p.confidence)
            elif role == "holder":
                p = next(facts)
                yield ThoughtPlan(role, answer=p.subject, confidence=p.confidence)
            else:
                yield ThoughtPlan(role)

    def actions(self, plan):
        if plan.role in ("city", "holder"):
            return super().actions(plan)
        return self.tok.encode(FORMS[plan.role][0]) + [self.tok.eos_token_id]

    def logits(self, plans, previous):
        logits = super().logits(plans, previous)
        # Apply the same authorization mask to training and autoregressive decode.
        forbidden = torch.tensor([[not p.subject, not p.answer] for p in plans],
                                 dtype=torch.bool, device=self.device)
        pointer = logits[..., self.vocab:].masked_fill(forbidden[:, None, :], -torch.inf)
        return torch.cat([logits[..., :self.vocab], pointer], dim=-1)
