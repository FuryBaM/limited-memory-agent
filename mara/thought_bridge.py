"""PyTorch Mind-to-Speech Soft-Prompt + pure-PyTorch LoRA bridge for Mara V27.

This module is intentionally NOT imported by mara/__init__.py so the core stays
zero-dependency. Import it only when training or running with a pretrained LM.
"""
import json
import math
from pathlib import Path

from .contracts import ObservationInput
from .thought import D_THOUGHT, ThoughtPacket, build_thought_packet


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError(
            "ThoughtBridge requires PyTorch, transformers, and safetensors. "
            "Install them or run training on Kaggle GPU."
        ) from exc
    return torch, nn, F


def format_prompt(user_text: str) -> str:
    text = (user_text or "").strip()
    if not text:
        return "[тишина]\nМара:"
    return f"Собеседник: {text}\nМара:"


def _make_lora_class():
    torch, nn, _ = _require_torch()

    class LoRALinear(nn.Module):
        def __init__(self, base, r=8, alpha=16, dropout=0.05):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            is_conv1d = base.__class__.__name__ == "Conv1D"
            in_f, out_f = (
                (base.weight.shape[0], base.weight.shape[1])
                if is_conv1d
                else (base.in_features, base.out_features)
            )
            self.r = r
            self.scale = float(alpha) / float(r)
            self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.lora_A = nn.Parameter(torch.empty(in_f, r))
            self.lora_B = nn.Parameter(torch.zeros(r, out_f))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            delta = (self.dropout(x) @ self.lora_A @ self.lora_B) * self.scale
            return self.base(x) + delta

    return LoRALinear


def _make_projector_class():
    torch, nn, _ = _require_torch()

    class ThoughtProjector(nn.Module):
        def __init__(self, d_thought, hidden_size, n_prefix=8, out_scale=0.1):
            super().__init__()
            self.n_prefix = n_prefix
            self.hidden_size = hidden_size
            self.out_scale = out_scale
            self.net = nn.Sequential(
                nn.Linear(d_thought, 256),
                nn.GELU(),
                nn.LayerNorm(256),
                nn.Linear(256, n_prefix * hidden_size),
            )
            self.norm = nn.LayerNorm(hidden_size)

        def forward(self, z):
            h = self.net(z).view(z.shape[0], self.n_prefix, self.hidden_size)
            return self.norm(h) * self.out_scale

    return ThoughtProjector


def inject_lora(model, r=8, alpha=16, target_names=("c_attn", "c_proj", "q_proj", "v_proj", "o_proj")):
    """Freeze base model and wrap matching Linear / GPT-2 Conv1D layers with LoRA."""
    _, nn, _ = _require_torch()
    for p in model.parameters():
        p.requires_grad_(False)
    if r <= 0:
        return []
    LoRALinear = _make_lora_class()
    wrapped = []
    targets = set(target_names)

    def _walk(parent, prefix=""):
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if name in targets and (
                isinstance(child, nn.Linear) or child.__class__.__name__ == "Conv1D"
            ):
                setattr(parent, name, LoRALinear(child, r=r, alpha=alpha))
                wrapped.append(full)
            else:
                _walk(child, full)

    _walk(model)
    return wrapped


class ThoughtBridge:
    """Connects SocialCore's 64-dim ThoughtPacket to a causal LM via soft prompts + LoRA."""

    def __init__(
        self,
        model_name="ai-forever/rugpt3small_based_on_gpt2",
        *,
        n_prefix=8,
        lora_r=8,
        lora_alpha=16,
        d_thought=D_THOUGHT,
        device=None,
        model=None,
        tokenizer=None,
    ):
        torch, _, _ = _require_torch()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.d_thought = d_thought
        self.n_prefix = n_prefix
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = model or AutoModelForCausalLM.from_pretrained(model_name)
        self.lora_modules = inject_lora(self.model, r=lora_r, alpha=lora_alpha)
        hidden_size = getattr(self.model.config, "hidden_size", None) or getattr(
            self.model.config, "n_embd"
        )
        ThoughtProjector = _make_projector_class()
        self.projector = ThoughtProjector(d_thought, hidden_size, n_prefix=n_prefix)
        self.model.to(self.device)
        self.projector.to(self.device)

    def trainable_parameters(self):
        params = list(self.projector.parameters())
        params.extend(p for p in self.model.parameters() if p.requires_grad)
        return params

    def train_mode(self, mode=True):
        self.projector.train(mode)
        self.model.train(mode)

    def forward_loss(self, z_thought, user_texts, target_replies):
        torch, _, F = _require_torch()
        if not torch.is_tensor(z_thought):
            z_thought = torch.tensor(z_thought, dtype=torch.float32)
        z_thought = z_thought.to(self.device)
        bsz = z_thought.shape[0]
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id

        seqs = []
        lbls = []
        for user, reply in zip(user_texts, target_replies, strict=True):
            p_ids = self.tokenizer.encode(format_prompt(user), add_special_tokens=False)
            r_ids = self.tokenizer.encode(" " + reply.strip(), add_special_tokens=False)
            if eos_id is not None:
                r_ids = r_ids + [eos_id]
            seqs.append(p_ids + r_ids)
            lbls.append([-100] * len(p_ids) + r_ids)

        max_len = max(len(s) for s in seqs)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=self.device)
        for i, (s, l) in enumerate(zip(seqs, lbls)):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            attn_mask[i, : len(s)] = 1
            labels[i, : len(l)] = torch.tensor(l, dtype=torch.long, device=self.device)

        tok_embeds = self.model.get_input_embeddings()(input_ids)
        prefix_embeds = self.projector(z_thought).to(tok_embeds.dtype)
        embeds = torch.cat([prefix_embeds, tok_embeds], dim=1)
        prefix_mask = torch.ones((bsz, self.n_prefix), dtype=torch.long, device=self.device)
        full_mask = torch.cat([prefix_mask, attn_mask], dim=1)
        prefix_lbls = torch.full((bsz, self.n_prefix), -100, dtype=torch.long, device=self.device)
        full_labels = torch.cat([prefix_lbls, labels], dim=1)

        out = self.model(inputs_embeds=embeds, attention_mask=full_mask, labels=full_labels)
        return out.loss

    def generate(self, packet: ThoughtPacket, user_text: str, *, temperature=0.65, top_p=0.9) -> str:
        torch, _, F = _require_torch()
        self.train_mode(False)
        with torch.no_grad():
            z = torch.tensor([packet.vector], dtype=torch.float32, device=self.device)
            p_ids = self.tokenizer.encode(format_prompt(user_text), add_special_tokens=False)
            input_ids = torch.tensor([p_ids], dtype=torch.long, device=self.device)
            tok_embeds = self.model.get_input_embeddings()(input_ids)
            prefix = self.projector(z).to(tok_embeds.dtype)
            embeds = torch.cat([prefix, tok_embeds], dim=1)
            eos_id = self.tokenizer.eos_token_id
            newline_ids = set(self.tokenizer.encode("\n", add_special_tokens=False))
            generated = []
            past = None
            cur_embeds = embeds
            for _ in range(packet.max_tokens):
                out = self.model(inputs_embeds=cur_embeds, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :].float()
                if temperature <= 0:
                    next_id = int(torch.argmax(logits, dim=-1).item())
                else:
                    logits = logits / temperature
                    probs = F.softmax(logits, dim=-1)
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cdf = torch.cumsum(sorted_probs, dim=-1)
                    remove = cdf > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_probs[remove] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    pick = torch.multinomial(sorted_probs, num_samples=1)
                    next_id = int(sorted_idx.gather(-1, pick).item())
                if next_id == eos_id or next_id in newline_ids:
                    break
                generated.append(next_id)
                next_t = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
                cur_embeds = self.model.get_input_embeddings()(next_t)
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            return text.split("\n", 1)[0].strip()

    def respond_turn(self, core, sid: str, user_text: str, adapter):
        """Run one synchronous SocialCore turn; call LLM ONLY when speech gate opens."""
        obs = ObservationInput(sid, features=adapter.extract(user_text))
        decision = core.process(obs)
        if not decision.allow_speech:
            return decision, ""
        plan = core.build_speech_plan(sid, decision)
        packet = build_thought_packet(core, sid, plan)
        text = self.generate(packet, user_text)
        if text:
            core.record_speech(sid, plan, text)
        return decision, text

    def save(self, out_dir):
        from safetensors.torch import save_file

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors = {
            f"projector.{k}": v.detach().cpu().contiguous()
            for k, v in self.projector.state_dict().items()
        }
        for name, param in self.model.named_parameters():
            if param.requires_grad and ("lora_A" in name or "lora_B" in name):
                tensors[f"lora.{name}"] = param.detach().cpu().contiguous()
        save_file(tensors, str(out_dir / "thought_bridge.safetensors"))
        meta = {
            "version": 27,
            "base_model": self.model_name,
            "d_thought": self.d_thought,
            "n_prefix": self.n_prefix,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_modules": self.lora_modules,
        }
        (out_dir / "thought_bridge.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return out_dir

    @classmethod
    def load(cls, path, *, device=None, model=None, tokenizer=None):
        from safetensors.torch import load_file

        path = Path(path)
        out_dir = path if path.is_dir() else path.parent
        meta = json.loads((out_dir / "thought_bridge.json").read_text(encoding="utf-8"))
        if meta.get("version") != 27:
            raise ValueError("unsupported ThoughtBridge version")
        bridge = cls(
            model_name=meta["base_model"],
            n_prefix=meta["n_prefix"],
            lora_r=meta["lora_r"],
            lora_alpha=meta["lora_alpha"],
            d_thought=meta["d_thought"],
            device=device,
            model=model,
            tokenizer=tokenizer,
        )
        tensors = load_file(str(out_dir / "thought_bridge.safetensors"), device=str(bridge.device))
        proj_sd = {k[len("projector.") :]: v for k, v in tensors.items() if k.startswith("projector.")}
        bridge.projector.load_state_dict(proj_sd)
        named = dict(bridge.model.named_parameters())
        for k, v in tensors.items():
            if k.startswith("lora."):
                pname = k[len("lora.") :]
                if pname in named:
                    named[pname].data.copy_(v)
        return bridge
