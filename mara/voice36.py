"""V36 optional Torch adapter. Train on synthetic plans, never on chat history."""
import random
from pathlib import Path
from hashlib import sha256
import json
import torch
from torch import nn
from torch.nn import functional as F
from .articulation import Plan

# Extra vocabulary actions, never added to MaraVoice's own tokenizer.
SUBJECT, ANSWER = 0, 1


def examples(count, seed):
    rng = random.Random(seed)

    def word():
        return "".join(rng.choice("бвгдклмнпрстф") + rng.choice("аеоуи")
                       for _ in range(rng.randint(3, 4))).capitalize()

    for i in range(count):
        subject, answer = word(), word()
        while subject == answer:
            answer = word()
        role = "city" if i % 2 else "holder"
        if role == "city":
            answer += "ск"
        yield Plan(role, subject, answer, rng.uniform(.45, .99))


class Voice36:
    """Frozen native LM + separate learned semantic prefix and pointer readout."""
    version = "36"
    read_width = 96
    training_plans = staticmethod(examples)

    def __init__(self, bridge):
        self.model = bridge.model
        self.model.eval()
        self.tok = bridge.tokenizer
        self.device = bridge.device
        emb = self.model.get_input_embeddings().weight
        self.vocab, width = emb.shape
        self.scale = float(emb.detach().float().std())
        # Same vocabulary size alone does not imply the same BPE or embedding space.
        digest = sha256(emb.detach().cpu().half().contiguous().numpy().tobytes())
        for i in range(self.vocab):
            digest.update(json.dumps(list(self.tok._id_to_bytes.get(i, b""))).encode())
        self.fingerprint = digest.hexdigest()
        if any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("V36 requires frozen native MaraVoice")
        self.layers = nn.ModuleDict({
            "role": nn.Linear(3, width * 3),
            "slots": nn.Embedding(4, width),
            "read": nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.read_width), nn.GELU(),
                                  nn.Linear(self.read_width, self.vocab + 2)),
        }).to(self.device)

    def actions(self, plan):
        if plan.role == "city":
            parts = ["Город, где живёт ", SUBJECT, ", — ", ANSWER, "."]
        else:
            parts = ["Хранитель — ", ANSWER, "."]
        ids = []
        for part in parts:
            ids.extend(self.tok.encode(part) if isinstance(part, str) else [self.vocab + part])
        return ids + [self.tok.eos_token_id]

    def features(self, plan):
        return [plan.role == "holder", plan.role == "city", plan.confidence]

    def prefix(self, plans):
        features = torch.tensor([self.features(p) for p in plans],
                                device=self.device, dtype=torch.float32)
        role = self.layers["role"](features).reshape(len(plans), 3, -1) * self.scale
        parts = [role]
        embed = self.model.get_input_embeddings()
        for i, attr in enumerate(("subject", "answer")):
            sequences = [self.tok.encode(getattr(p, attr)) for p in plans]
            # A fixed-width pooled slot avoids dependence on other batch lengths.
            ids = nn.utils.rnn.pad_sequence([torch.tensor(x or [-1], dtype=torch.long) for x in sequences],
                                           batch_first=True, padding_value=-1).to(self.device)
            pooled = embed(ids.clamp_min(0)).float().masked_fill((ids < 0).unsqueeze(-1), 0).sum(1)
            pooled = pooled / (ids >= 0).sum(1, keepdim=True).clamp_min(1).sqrt()
            parts.append((pooled + self.layers["slots"].weight[i] * self.scale).unsqueeze(1))
        return torch.cat(parts, dim=1)

    def logits(self, plans, previous):
        embed = self.model.get_input_embeddings()
        prefix = self.prefix(plans)
        regular = embed(previous.clamp_max(self.vocab - 1)).float()
        pointers = self.layers["slots"]((previous-self.vocab).clamp_min(0)+2) * self.scale
        inputs = torch.where((previous >= self.vocab).unsqueeze(-1), pointers, regular)
        x = torch.cat([prefix, inputs], 1).to(embed.weight.dtype)
        out = self.model(inputs_embeds=x, output_hidden_states=True)
        start = prefix.shape[1] - 1
        hidden = out.hidden_states[-1][:, start:].float()
        base = F.pad(out.logits[:, start:].float(), (0, 2))
        return base + self.readout(plans, hidden)

    def readout(self, plans, hidden):
        return self.layers["read"](hidden)

    def loss(self, plans):
        target = nn.utils.rnn.pad_sequence([torch.tensor(self.actions(p)) for p in plans],
                                          batch_first=True, padding_value=-100).to(self.device)
        logits = self.logits(plans, target[:, :-1].clamp_min(0))
        return F.cross_entropy(logits.flatten(0, 1), target.flatten())

    @torch.no_grad()
    def generate(self, plan, *, copy=True):
        previous = []
        rendered = []
        copies = []
        for _ in range(40):
            ids = torch.tensor([previous], device=self.device, dtype=torch.long)
            logits = self.logits([plan], ids)[0, -1]
            for offset, key in enumerate(("subject", "answer")):
                if not getattr(plan, key):
                    logits[self.vocab + offset] = -torch.inf
            index = int((logits if copy else logits[:self.vocab]).argmax())
            if index == self.tok.eos_token_id:
                break
            previous.append(index)
            if index >= self.vocab:
                attr = "answer" if index == self.vocab + ANSWER else "subject"
                copies.append(attr)
                rendered.extend(self.tok.encode(getattr(plan, attr)))
            else:
                rendered.append(index)
        return self.tok.decode(rendered, skip_special_tokens=True).strip(), tuple(copies)

    def fit(self, steps=160, batch=8, seed=36):
        if steps < 1 or batch < 1:
            raise ValueError("positive training budget required")
        rng = random.Random(seed)
        plans = list(self.training_plans(batch * steps, seed))
        validation = list(self.training_plans(16, seed + 1))
        rng.shuffle(plans)
        opt = torch.optim.AdamW(self.layers.parameters(), lr=.003)
        history, best, best_state = [], float("inf"), None
        for step in range(1, steps+1):
            opt.zero_grad(set_to_none=True)
            loss = self.loss(plans[(step-1)*batch:step*batch])
            loss.backward()
            nn.utils.clip_grad_norm_(self.layers.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step == 1 or step % 20 == 0 or step == steps:
                with torch.no_grad():
                    val = float(self.loss(validation))
                history.append(dict(step=step, train=float(loss.detach()), validation=val))
                print("V" + self.version, history[-1], flush=True)
                if val < best:
                    best = val
                    best_state = {k: v.detach().clone() for k,v in self.layers.state_dict().items()}
        self.layers.load_state_dict(best_state)
        return history

    def save(self, path):
        from safetensors.torch import save_file
        save_file(self.layers.state_dict(), str(path), metadata={"version": self.version, "voice": self.fingerprint})

    def load(self, path):
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("version") != self.version or meta.get("voice") != self.fingerprint:
                raise ValueError("Adapter version, voice embeddings or tokenizer mismatch")
        self.layers.load_state_dict(load_file(str(Path(path))))
        return self
