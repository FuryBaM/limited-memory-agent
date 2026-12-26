"""PyTorch Mind-to-Speech bridges for Mara V27–V30 (soft-prompt, brain stream, continuous drive, Wernicke perception).

This module is intentionally NOT imported by mara/__init__.py so the core stays
zero-dependency. Import it only when training or running with a pretrained LM.
"""
import json
import math
from pathlib import Path

from .contracts import ObservationInput
from .perception import (
    D_PERCEPTION,
    PERCEPTION_LABELS,
    PerceivedThought,
    perception_to_features,
)
from .thought import (
    D_BRAIN_TOKEN,
    D_THOUGHT,
    MAX_BRAIN_TOKENS,
    MAX_V31_TOKENS,
    N_BRAIN_TYPES,
    ThoughtPacket,
    build_brain_thought_packet,
    build_drive_thought_packet,
    build_thought_packet,
)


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


SYSTEM_PROMPT = (
    "Ты — Мара. Общайся с собеседником на «ты», по-русски, "
    "естественно, кратко и живо, следуя своим внутренним сигналам."
)


def _trim_incomplete_tail(text: str, hit_limit: bool) -> str:
    text = (text or "").split("\n", 1)[0].strip()
    if not hit_limit or not text:
        return text
    if text[-1] in ".!?…":
        return text
    last_end = max(text.rfind(ch) for ch in (".", "!", "?", "…"))
    if last_end >= int(len(text) * 0.4):
        return text[: last_end + 1].strip()
    if " " in text:
        trimmed = text.rsplit(" ", 1)[0].rstrip(",;:-—")
        if trimmed and trimmed[-1] not in ".!?…":
            return trimmed + "."
        return trimmed
    return text


def format_prompt(user_text: str) -> str:
    text = (user_text or "").strip()
    if not text:
        return "[тишина]\nМара:"
    return f"Собеседник: {text}\nМара:"


def format_dialogue_prompt(user_text: str, history=()) -> str:
    if not history:
        return format_prompt(user_text)
    parts = []
    for pair in tuple(history)[-2:]:
        if not pair:
            continue
        u = str(pair[0]).strip() if len(pair) > 0 else ""
        m = str(pair[1]).strip() if len(pair) > 1 else ""
        if u:
            parts.append(f"Собеседник: {u}\n")
        if m:
            parts.append(f"Мара: {m}\n")
    parts.append(format_prompt(user_text))
    return "".join(parts)


def _make_lora_class():
    torch, nn, _ = _require_torch()

    class LoRALinear(nn.Module):
        def __init__(self, base, r=8, alpha=16, dropout=0.08):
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
            dropped = self.dropout(x).float()
            delta = (dropped @ self.lora_A.float() @ self.lora_B.float()) * self.scale
            return self.base(x) + delta.to(x.dtype)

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


def _make_brain_stream_classes():
    torch, nn, _ = _require_torch()

    class BrainSignalEncoder(nn.Module):
        def __init__(
            self,
            d_brain=D_BRAIN_TOKEN,
            hidden_size=896,
            n_types=N_BRAIN_TYPES,
            max_tokens=MAX_BRAIN_TOKENS,
            dropout=0.1,
            out_scale=0.025,
        ):
            super().__init__()
            self.d_brain = d_brain
            self.hidden_size = hidden_size
            self.max_tokens = max_tokens
            self.out_scale = nn.Parameter(torch.tensor(float(out_scale), dtype=torch.float32))
            self.mlp = nn.Sequential(
                nn.Linear(d_brain, 256),
                nn.GELU(),
                nn.LayerNorm(256),
                nn.Dropout(dropout),
                nn.Linear(256, hidden_size),
            )
            self.type_emb = nn.Embedding(n_types, hidden_size)
            self.pos_emb = nn.Embedding(max_tokens, hidden_size)
            self.norm = nn.LayerNorm(hidden_size)

        def forward(self, tokens, token_types, token_mask):
            bsz, n_tok, _ = tokens.shape
            pos = torch.arange(n_tok, device=tokens.device).unsqueeze(0).expand(bsz, n_tok)
            h = self.mlp(tokens) + self.type_emb(token_types) + self.pos_emb(pos)
            h = self.norm(h) * self.out_scale
            return h * token_mask.unsqueeze(-1).to(h.dtype)

    class LatentThinker(nn.Module):
        def __init__(self, hidden_size, dropout=0.1, out_scale=0.025):
            super().__init__()
            self.hidden_size = hidden_size
            self.out_scale = nn.Parameter(torch.tensor(float(out_scale), dtype=torch.float32))
            self.think_start = nn.Parameter(torch.randn(1, 1, hidden_size) * float(out_scale))
            self.speak_start = nn.Parameter(torch.randn(1, 1, hidden_size) * float(out_scale))
            mid = max(16, hidden_size // 2)
            self.proj = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, mid),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mid, hidden_size),
            )
            self.out_norm = nn.LayerNorm(hidden_size)

        def next_embedding(self, h_last):
            return self.out_norm(h_last + self.proj(h_last)) * self.out_scale

    return BrainSignalEncoder, LatentThinker


def _make_perception_class():
    torch, nn, F = _require_torch()

    class PerceptionHead(nn.Module):
        def __init__(
            self,
            hidden_size,
            d_sem=D_PERCEPTION,
            n_labels=len(PERCEPTION_LABELS),
            dropout=0.1,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.d_sem = d_sem
            self.n_labels = n_labels
            self.norm = nn.LayerNorm(hidden_size)
            self.encoder = nn.Sequential(
                nn.Linear(hidden_size, 256),
                nn.GELU(),
                nn.LayerNorm(256),
                nn.Dropout(dropout),
            )
            self.sem_head = nn.Linear(256, d_sem)
            self.cls_head = nn.Linear(256 + d_sem, n_labels)

        def forward(self, h_user):
            h = self.encoder(self.norm(h_user))
            sem = F.normalize(self.sem_head(h), p=2, dim=-1)
            logits = self.cls_head(torch.cat([h, sem], dim=-1))
            return logits, sem

    return PerceptionHead


def _find_transformer_blocks(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    return []


def _make_steering_class():
    torch, nn, _ = _require_torch()

    class BrainActivationSteering(nn.Module):
        """Injects continuous brain state + associative memory into top frozen LM blocks."""

        def __init__(self, d_brain=D_BRAIN_TOKEN, hidden_size=1536, n_layers=8, dropout=0.1, out_scale=0.025):
            super().__init__()
            self.d_brain = d_brain
            self.hidden_size = hidden_size
            self.n_layers = n_layers
            self.net = nn.Sequential(
                nn.LayerNorm(2 * d_brain),
                nn.Linear(2 * d_brain, 128),
                nn.GELU(),
                nn.LayerNorm(128),
                nn.Dropout(dropout),
            )
            self.proj = nn.Linear(128, n_layers * hidden_size)
            # Zero-init so initial steering delta is exact 0.0 (no shock to frozen LM).
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
            self.layer_gates = nn.Parameter(
                torch.full((n_layers,), float(out_scale), dtype=torch.float32)
            )

        def forward(self, brain_tokens, brain_mask):
            bsz, n_tok, _ = brain_tokens.shape
            state_vec = brain_tokens[:, 0, :]
            if n_tok > MAX_BRAIN_TOKENS:
                a_tok = brain_tokens[:, MAX_BRAIN_TOKENS:, :]
                a_msk = brain_mask[:, MAX_BRAIN_TOKENS:].unsqueeze(-1).to(a_tok.dtype)
                denom = a_msk.sum(dim=1).clamp(min=1.0)
                assoc_vec = (a_tok * a_msk).sum(dim=1) / denom
            else:
                assoc_vec = torch.zeros(
                    (bsz, self.d_brain), dtype=state_vec.dtype, device=state_vec.device
                )
            h = self.net(torch.cat([state_vec, assoc_vec], dim=-1))
            raw = self.proj(h).view(bsz, self.n_layers, self.hidden_size)
            return raw * self.layer_gates.view(1, self.n_layers, 1)

    return BrainActivationSteering


def inject_lora(
    model,
    r=8,
    alpha=16,
    dropout=0.08,
    target_names=("c_attn", "c_proj", "q_proj", "k_proj", "v_proj", "o_proj"),
):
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
                setattr(parent, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                wrapped.append(full)
            else:
                _walk(child, full)

    _walk(model)
    return wrapped


class ThoughtBridge:
    """Connects SocialCore's thought packets to a causal LM via V27 soft-prompt or V28 brain stream + latent thinker."""

    def __init__(
        self,
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        *,
        mode="legacy",
        n_prefix=8,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.08,
        d_thought=D_THOUGHT,
        d_brain=D_BRAIN_TOKEN,
        max_brain_tokens=MAX_BRAIN_TOKENS,
        use_perception=False,
        use_assoc=False,
        use_steering=False,
        n_steer_layers=8,
        dtype="auto",
        emb_std=None,
        device=None,
        model=None,
        tokenizer=None,
    ):
        if mode not in ("legacy", "stream", "drive"):
            raise ValueError(f"unsupported ThoughtBridge mode: {mode}")
        if dtype not in ("auto", "fp16", "bf16", "fp32"):
            raise ValueError(f"unsupported dtype: {dtype}")
        torch, _, _ = _require_torch()

        self.model_name = model_name
        self.mode = mode
        self.d_thought = d_thought
        self.d_brain = d_brain
        self.use_assoc = bool(use_assoc)
        self.max_brain_tokens = (
            MAX_V31_TOKENS
            if (self.use_assoc and max_brain_tokens == MAX_BRAIN_TOKENS)
            else max_brain_tokens
        )
        self.n_prefix = n_prefix
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.is_native_voice = False
        self.voice_base_dir = None

        if dtype == "fp32":
            load_dtype = torch.float32
        elif dtype == "fp16":
            load_dtype = torch.float16
        elif dtype == "bf16":
            load_dtype = torch.bfloat16
        else:
            load_dtype = (
                torch.float16
                if (self.device.type == "cuda" and self.mode in ("stream", "drive"))
                else torch.float32
            )

        local_dir = Path(str(model_name))
        if model is None and local_dir.is_dir() and (local_dir / "mara_voice_config.json").is_file():
            # Native MaraVoiceLM path: ZERO transformers import required!
            from .voice_lm import load_mara_voice_lm
            from .voice_tokenizer import MaraByteTokenizer

            self.tokenizer = tokenizer or MaraByteTokenizer.load(local_dir / "mara_tokenizer.json")
            self.model = load_mara_voice_lm(local_dir, device="cpu", dtype=load_dtype)
            self.is_native_voice = True
            self.voice_base_dir = str(local_dir)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            if model is not None:
                self.model = model
                if getattr(model, "is_mara_voice", False):
                    self.is_native_voice = True
            else:
                self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=load_dtype)
        self.model_dtype = next(self.model.parameters()).dtype
        # Measure real input-embedding std BEFORE moving/modifying, so brain tokens match LM scale.
        if emb_std is not None and math.isfinite(float(emb_std)):
            self.emb_std = max(1e-3, min(0.2, float(emb_std)))
        else:
            with torch.no_grad():
                w = self.model.get_input_embeddings().weight.detach().float()
                measured = float(w.std().item())
            self.emb_std = (
                max(1e-3, min(0.2, measured)) if math.isfinite(measured) and measured > 0 else 0.025
            )
        # Keep LoRA A/B in fp32 even when frozen base model is fp16 on CUDA.
        self.lora_modules = inject_lora(
            self.model, r=lora_r, alpha=lora_alpha, dropout=lora_dropout
        )
        hidden_size = getattr(self.model.config, "hidden_size", None) or getattr(
            self.model.config, "n_embd"
        )
        if self.mode == "legacy":
            ThoughtProjector = _make_projector_class()
            self.projector = ThoughtProjector(d_thought, hidden_size, n_prefix=n_prefix)
            self.brain_encoder = None
            self.thinker = None
            self.projector.to(self.device)
        else:
            BrainSignalEncoder, LatentThinker = _make_brain_stream_classes()
            self.projector = None
            self.brain_encoder = BrainSignalEncoder(
                d_brain=d_brain,
                hidden_size=hidden_size,
                n_types=N_BRAIN_TYPES,
                max_tokens=self.max_brain_tokens,
                out_scale=self.emb_std,
            )
            self.thinker = LatentThinker(hidden_size, out_scale=self.emb_std)
            self.brain_encoder.to(self.device)
            self.thinker.to(self.device)
        self.use_perception = bool(use_perception)
        if self.use_perception:
            PerceptionHead = _make_perception_class()
            self.perception_head = PerceptionHead(hidden_size).to(self.device)
        else:
            self.perception_head = None
        self._active_steering = None
        self._steer_hooks = []
        self.steering = None
        self.n_steer_layers = 0
        self.use_steering = bool(use_steering)
        if self.use_steering and self.mode in ("stream", "drive"):
            blocks = _find_transformer_blocks(self.model)
            if blocks:
                target_blocks = blocks[-min(max(1, int(n_steer_layers)), len(blocks)) :]
                self.n_steer_layers = len(target_blocks)
                BrainActivationSteering = _make_steering_class()
                self.steering = BrainActivationSteering(
                    d_brain=d_brain,
                    hidden_size=hidden_size,
                    n_layers=self.n_steer_layers,
                    out_scale=self.emb_std,
                ).to(self.device)
                for k, blk in enumerate(target_blocks):
                    def _make_hook(layer_idx):
                        def _hook(_mod, _inp, output):
                            st = self._active_steering
                            if st is None:
                                return output
                            if isinstance(output, tuple):
                                h = output[0]
                                delta = st[:, layer_idx, :].unsqueeze(1).to(h.dtype)
                                return (h + delta,) + output[1:]
                            delta = st[:, layer_idx, :].unsqueeze(1).to(output.dtype)
                            return output + delta
                        return _hook
                    self._steer_hooks.append(blk.register_forward_hook(_make_hook(k)))
        # .to(device) without dtype preserves fp16 base + fp32 LoRA parameters.
        self.model.to(self.device)

    def _uses_chat_template(self) -> bool:
        return bool(getattr(self.tokenizer, "chat_template", None)) and hasattr(
            self.tokenizer, "apply_chat_template"
        )

    def _format_input_text(self, user_text: str, history=()) -> str:
        if self._uses_chat_template():
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for pair in tuple(history)[-2:]:
                if not pair:
                    continue
                u = str(pair[0]).strip() if len(pair) > 0 else ""
                m = str(pair[1]).strip() if len(pair) > 1 else ""
                if u:
                    messages.append({"role": "user", "content": u})
                if m:
                    messages.append({"role": "assistant", "content": m})
            messages.append({"role": "user", "content": (user_text or "").strip() or "[тишина]"})
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return format_dialogue_prompt(user_text, history)

    def _encode_reply(self, reply: str) -> list[int]:
        text = reply.strip() if self._uses_chat_template() else (" " + reply.strip())
        r_ids = self.tokenizer.encode(text, add_special_tokens=False)
        eos_id = self.tokenizer.eos_token_id
        if eos_id is not None:
            r_ids = r_ids + [eos_id]
        return r_ids

    def parameter_groups(self, lr_brain=5e-4, lr_lora=3e-5, weight_decay=0.05):
        brain_params = []
        if self.projector is not None:
            brain_params.extend(self.projector.parameters())
        if self.brain_encoder is not None:
            brain_params.extend(self.brain_encoder.parameters())
        if self.thinker is not None:
            brain_params.extend(self.thinker.parameters())
        if self.steering is not None:
            brain_params.extend(self.steering.parameters())
        lora_params = [p for p in self.model.parameters() if p.requires_grad]
        groups = []
        if brain_params:
            groups.append({"params": brain_params, "lr": lr_brain, "weight_decay": weight_decay})
        if lora_params:
            groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": weight_decay})
        return groups

    def trainable_parameters(self):
        params = []
        if self.projector is not None:
            params.extend(self.projector.parameters())
        if self.brain_encoder is not None:
            params.extend(self.brain_encoder.parameters())
        if self.thinker is not None:
            params.extend(self.thinker.parameters())
        if self.steering is not None:
            params.extend(self.steering.parameters())
        if self.perception_head is not None:
            params.extend(self.perception_head.parameters())
        params.extend(p for p in self.model.parameters() if p.requires_grad)
        return params

    def train_mode(self, mode=True):
        if self.projector is not None:
            self.projector.train(mode)
        if self.brain_encoder is not None:
            self.brain_encoder.train(mode)
        if self.thinker is not None:
            self.thinker.train(mode)
        if self.steering is not None:
            self.steering.train(mode)
        if self.perception_head is not None:
            self.perception_head.train(mode)
        self.model.train(mode)

    def _adapter_state(self):
        tensors = {}
        if self.mode == "legacy":
            for k, v in self.projector.state_dict().items():
                tensors[f"projector.{k}"] = v.detach().cpu().clone().contiguous()
        else:
            for k, v in self.brain_encoder.state_dict().items():
                tensors[f"brain_encoder.{k}"] = v.detach().cpu().clone().contiguous()
            for k, v in self.thinker.state_dict().items():
                tensors[f"thinker.{k}"] = v.detach().cpu().clone().contiguous()
        if self.steering is not None:
            for k, v in self.steering.state_dict().items():
                tensors[f"steering.{k}"] = v.detach().cpu().clone().contiguous()
        if self.perception_head is not None:
            for k, v in self.perception_head.state_dict().items():
                tensors[f"perception.{k}"] = v.detach().cpu().clone().contiguous()
        for name, param in self.model.named_parameters():
            if param.requires_grad and ("lora_A" in name or "lora_B" in name):
                tensors[f"lora.{name}"] = param.detach().cpu().clone().contiguous()
        return tensors

    def load_adapter_state(self, tensors):
        if self.projector is not None:
            proj_sd = {
                k[len("projector.") :]: v
                for k, v in tensors.items()
                if k.startswith("projector.")
            }
            self.projector.load_state_dict(proj_sd)
        if self.brain_encoder is not None:
            enc_sd = {
                k[len("brain_encoder.") :]: v
                for k, v in tensors.items()
                if k.startswith("brain_encoder.")
            }
            self.brain_encoder.load_state_dict(enc_sd)
        if self.thinker is not None:
            th_sd = {
                k[len("thinker.") :]: v
                for k, v in tensors.items()
                if k.startswith("thinker.")
            }
            self.thinker.load_state_dict(th_sd)
        if self.steering is not None:
            st_sd = {
                k[len("steering.") :]: v
                for k, v in tensors.items()
                if k.startswith("steering.")
            }
            if st_sd:
                self.steering.load_state_dict(st_sd)
        if self.perception_head is not None:
            p_sd = {
                k[len("perception.") :]: v
                for k, v in tensors.items()
                if k.startswith("perception.")
            }
            if p_sd:
                self.perception_head.load_state_dict(p_sd)
        named = dict(self.model.named_parameters())
        for k, v in tensors.items():
            if k.startswith("lora."):
                pname = k[len("lora.") :]
                if pname in named:
                    named[pname].data.copy_(v.to(named[pname].device, dtype=named[pname].dtype))

    def extract_user_hidden(self, user_texts, histories=None):
        """Run one frozen LM forward pass (Wernicke) on current utterances only (no history leak)."""
        torch, _, _ = _require_torch()
        self.model.eval()
        texts = list(user_texts)
        seqs = [
            self.tokenizer.encode(self._format_input_text(u, ()), add_special_tokens=False) or [self.tokenizer.pad_token_id]
            for u in texts
        ]
        bsz = len(seqs)
        max_len = max(1, max(len(s) for s in seqs))
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            mask[i, : len(s)] = 1
        prev_steer = self._active_steering
        self._active_steering = None
        try:
            with torch.no_grad():
                embeds = self.model.get_input_embeddings()(input_ids)
                out = self.model(
                    inputs_embeds=embeds,
                    attention_mask=mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                h = out.hidden_states[-1].float()
                mf = mask.unsqueeze(-1).float()
                pooled = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        finally:
            self._active_steering = prev_steer
        return pooled

    def forward_perception_loss(self, h_user, targets):
        """Train Wernicke PerceptionHead with BCE + light semantic similarity alignment."""
        torch, _, F = _require_torch()
        if self.perception_head is None:
            raise RuntimeError("forward_perception_loss requires use_perception=True")
        h_t = (
            h_user.to(self.device, dtype=torch.float32)
            if torch.is_tensor(h_user)
            else torch.tensor(h_user, dtype=torch.float32, device=self.device)
        )
        y_t = (
            targets.to(self.device, dtype=torch.float32)
            if torch.is_tensor(targets)
            else torch.tensor(targets, dtype=torch.float32, device=self.device)
        )
        logits, sem = self.perception_head(h_t)
        bce = F.binary_cross_entropy_with_logits(logits, y_t)
        align = logits.new_tensor(0.0)
        if sem.shape[0] >= 2:
            # Align semantic cosine similarity with perceptual label similarity.
            sem_sim = sem @ sem.transpose(0, 1)
            y_norm = F.normalize(y_t + 1e-4, p=2, dim=-1)
            tgt_sim = (y_norm @ y_norm.transpose(0, 1)).clamp(0.0, 1.0)
            align = F.mse_loss(sem_sim, tgt_sim)
        return bce + 0.05 * align, logits

    def perceive(self, user_text: str, *, history=()) -> PerceivedThought:
        """Perceive interlocutor's utterance as continuous neural signals + 32D semantic vector."""
        torch, _, _ = _require_torch()
        if self.perception_head is None:
            raise RuntimeError("perceive requires use_perception=True")
        self.perception_head.eval()
        with torch.no_grad():
            h = self.extract_user_hidden([user_text], [history])
            logits, sem = self.perception_head(h)
            probs = torch.sigmoid(logits[0]).detach().cpu().tolist()
            vec = sem[0].detach().cpu().tolist()
        return PerceivedThought(
            coercion=probs[0],
            pressure=probs[1],
            contradiction=probs[2],
            warmth=probs[3],
            friction=probs[4],
            surprise=probs[5],
            semantic_vec=tuple(float(x) for x in vec),
        )

    def forward_loss(self, z_thought, user_texts, target_replies):
        torch, _, _ = _require_torch()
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

    def _stream_sequence_avg_logp(
        self,
        brain_tokens,
        brain_types,
        brain_mask,
        n_think_steps,
        user_texts,
        target_replies,
        histories=None,
    ):
        torch, _, F = _require_torch()
        if self.mode not in ("stream", "drive"):
            raise RuntimeError("_stream_sequence_avg_logp requires mode='stream' or 'drive'")

        b_tok = (
            brain_tokens.to(self.device, dtype=torch.float32)
            if torch.is_tensor(brain_tokens)
            else torch.tensor(brain_tokens, dtype=torch.float32, device=self.device)
        )
        b_typ = (
            brain_types.to(self.device, dtype=torch.long)
            if torch.is_tensor(brain_types)
            else torch.tensor(brain_types, dtype=torch.long, device=self.device)
        )
        b_msk = (
            brain_mask.to(self.device, dtype=torch.long)
            if torch.is_tensor(brain_mask)
            else torch.tensor(brain_mask, dtype=torch.long, device=self.device)
        )
        bsz = b_tok.shape[0]
        pad_id = self.tokenizer.pad_token_id
        if histories is None:
            histories = [() for _ in range(bsz)]

        p_seqs = [
            self.tokenizer.encode(self._format_input_text(u, h), add_special_tokens=False)
            for u, h in zip(user_texts, histories, strict=True)
        ]
        r_seqs = [self._encode_reply(reply) for reply in target_replies]

        max_p = max(1, max(len(s) for s in p_seqs))
        max_r = max(1, max(len(s) for s in r_seqs))

        # Left-pad prompts so every sequence ends cleanly right before <think_start>.
        p_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=self.device)
        p_mask = torch.zeros((bsz, max_p), dtype=torch.long, device=self.device)
        for i, s in enumerate(p_seqs):
            if s:
                p_ids[i, max_p - len(s) :] = torch.tensor(s, dtype=torch.long, device=self.device)
                p_mask[i, max_p - len(s) :] = 1

        r_ids_t = torch.full((bsz, max_r), pad_id, dtype=torch.long, device=self.device)
        r_mask = torch.zeros((bsz, max_r), dtype=torch.long, device=self.device)
        r_labels = torch.full((bsz, max_r), -100, dtype=torch.long, device=self.device)
        for i, s in enumerate(r_seqs):
            if s:
                r_ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                r_mask[i, : len(s)] = 1
                r_labels[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)

        emb_layer = self.model.get_input_embeddings()
        prompt_embeds = emb_layer(p_ids)
        emb_dtype = prompt_embeds.dtype
        brain_embeds = self.brain_encoder(b_tok, b_typ, b_msk).to(emb_dtype)
        think_start = self.thinker.think_start.expand(bsz, 1, -1).to(emb_dtype)
        speak_start = self.thinker.speak_start.expand(bsz, 1, -1).to(emb_dtype)

        cur_embeds = torch.cat([brain_embeds, prompt_embeds, think_start], dim=1)
        cur_mask = torch.cat(
            [b_msk, p_mask, torch.ones((bsz, 1), dtype=torch.long, device=self.device)],
            dim=1,
        )

        if isinstance(n_think_steps, int):
            steps = max(1, min(4, n_think_steps))
        else:
            steps = max(1, min(4, int(max(n_think_steps))))

        if getattr(self, "steering", None) is not None:
            self._active_steering = self.steering(b_tok, b_msk)
        try:
            # Run silent recurrent continuous thought steps without KV cache for autograd safety.
            for _ in range(steps):
                out = self.model(
                    inputs_embeds=cur_embeds,
                    attention_mask=cur_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                h_last = out.hidden_states[-1][:, -1, :].float()
                thought_emb = self.thinker.next_embedding(h_last).to(emb_dtype).unsqueeze(1)
                cur_embeds = torch.cat([cur_embeds, thought_emb], dim=1)
                cur_mask = torch.cat(
                    [cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=self.device)],
                    dim=1,
                )

            reply_embeds = emb_layer(r_ids_t)
            full_embeds = torch.cat([cur_embeds, speak_start, reply_embeds], dim=1)
            full_mask = torch.cat(
                [cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=self.device), r_mask],
                dim=1,
            )
            prefix_len = cur_embeds.shape[1] + 1
            prefix_labels = torch.full((bsz, prefix_len), -100, dtype=torch.long, device=self.device)
            full_labels = torch.cat([prefix_labels, r_labels], dim=1)

            out = self.model(
                inputs_embeds=full_embeds,
                attention_mask=full_mask,
                use_cache=False,
            )
        finally:
            self._active_steering = None
        shift_logits = out.logits[:, :-1, :].float()
        shift_labels = full_labels[:, 1:]
        valid = shift_labels != -100
        safe_labels = shift_labels.clamp(min=0)
        tok_nll = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            safe_labels.reshape(-1),
            reduction="none",
        ).reshape(bsz, -1)
        tok_nll = tok_nll * valid.float()
        counts = valid.float().sum(dim=1).clamp(min=1.0)
        avg_logp = -(tok_nll.sum(dim=1) / counts)
        nll_loss = tok_nll.sum() / valid.float().sum().clamp(min=1.0)
        return nll_loss, avg_logp

    def forward_loss_stream(
        self,
        brain_tokens,
        brain_types,
        brain_mask,
        n_think_steps,
        user_texts,
        target_replies,
        histories=None,
    ):
        nll_loss, _ = self._stream_sequence_avg_logp(
            brain_tokens,
            brain_types,
            brain_mask,
            n_think_steps,
            user_texts,
            target_replies,
            histories=histories,
        )
        return nll_loss

    def forward_preference_stream_loss(
        self,
        brain_tokens,
        brain_types,
        brain_mask,
        n_think_steps,
        user_texts,
        chosen_replies,
        rejected_replies,
        *,
        histories=None,
        margins=None,
        beta=2.0,
        gamma=0.5,
        sft_weight=0.25,
    ):
        """Reference-free SimPO + NLL preference loss weighted by SocialCore homeostatic margins."""
        torch, _, F = _require_torch()
        nll_pos, logp_pos = self._stream_sequence_avg_logp(
            brain_tokens,
            brain_types,
            brain_mask,
            n_think_steps,
            user_texts,
            chosen_replies,
            histories=histories,
        )
        _, logp_neg = self._stream_sequence_avg_logp(
            brain_tokens,
            brain_types,
            brain_mask,
            n_think_steps,
            user_texts,
            rejected_replies,
            histories=histories,
        )
        if margins is None:
            weights = torch.ones_like(logp_pos)
        else:
            weights = torch.tensor(list(margins), dtype=torch.float32, device=self.device).clamp(0.25, 2.0)
        diff = logp_pos - logp_neg
        simpo = -F.logsigmoid(float(beta) * (diff - float(gamma)))
        loss = (simpo * weights).mean() + float(sft_weight) * nll_pos
        acc = float((diff > 0).float().mean().item())
        return loss, acc

    def _sample_next(self, logits, temperature, top_p):
        torch, _, F = _require_torch()
        if temperature <= 0:
            return int(torch.argmax(logits, dim=-1).item())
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
        return int(sorted_idx.gather(-1, pick).item())

    def generate(self, packet, user_text: str, *, history=(), temperature=0.65, top_p=0.9) -> str:
        torch, _, _ = _require_torch()
        self.train_mode(False)
        with torch.no_grad():
            emb_layer = self.model.get_input_embeddings()
            try:
                if self.mode == "legacy" or isinstance(packet, ThoughtPacket):
                    z = torch.tensor([packet.vector], dtype=torch.float32, device=self.device)
                    p_ids = self.tokenizer.encode(format_prompt(user_text), add_special_tokens=False)
                    input_ids = torch.tensor([p_ids], dtype=torch.long, device=self.device)
                    tok_embeds = emb_layer(input_ids)
                    prefix = self.projector(z).to(tok_embeds.dtype)
                    cur_embeds = torch.cat([prefix, tok_embeds], dim=1)
                else:
                    if getattr(self, "use_assoc", False) and hasattr(packet, "all_tokens"):
                        toks, typs, msk = packet.all_tokens()
                    else:
                        toks, typs, msk = packet.tokens, packet.token_types, packet.token_mask
                    b_tok = torch.tensor([toks], dtype=torch.float32, device=self.device)
                    b_typ = torch.tensor([typs], dtype=torch.long, device=self.device)
                    b_msk = torch.tensor([msk], dtype=torch.long, device=self.device)
                    if getattr(self, "steering", None) is not None:
                        self._active_steering = self.steering(b_tok, b_msk)
                    p_ids = self.tokenizer.encode(
                        self._format_input_text(user_text, history), add_special_tokens=False
                    )
                    input_ids = torch.tensor([p_ids], dtype=torch.long, device=self.device)
                    prompt_embeds = emb_layer(input_ids)
                    emb_dtype = prompt_embeds.dtype
                    brain_all = self.brain_encoder(b_tok, b_typ, b_msk).to(emb_dtype)
                    # Drop masked-out brain slots at batch=1 so no padding mask is needed in KV decode.
                    active_idx = [i for i, m in enumerate(msk) if m]
                    if not active_idx:
                        active_idx = [0]
                    brain_embeds = brain_all[:, active_idx, :]
                    think_start = self.thinker.think_start.to(emb_dtype)
                    speak_start = self.thinker.speak_start.to(emb_dtype)
                    cur_embeds = torch.cat([brain_embeds, prompt_embeds, think_start], dim=1)
                    steps = max(1, min(4, int(packet.n_think_steps)))
                    for _ in range(steps):
                        out = self.model(
                            inputs_embeds=cur_embeds,
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        h_last = out.hidden_states[-1][:, -1, :].float()
                        thought_emb = self.thinker.next_embedding(h_last).to(emb_dtype).unsqueeze(1)
                        cur_embeds = torch.cat([cur_embeds, thought_emb], dim=1)
                    cur_embeds = torch.cat([cur_embeds, speak_start], dim=1)

                eos_id = self.tokenizer.eos_token_id
                newline_ids = set(self.tokenizer.encode("\n", add_special_tokens=False))
                generated = []
                hit_limit = True
                past = None
                for _ in range(packet.max_tokens):
                    out = self.model(inputs_embeds=cur_embeds, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    logits = out.logits[:, -1, :].float()
                    next_id = self._sample_next(logits, temperature, top_p)
                    if next_id == eos_id or (next_id in newline_ids and len(generated) > 0):
                        hit_limit = False
                        break
                    generated.append(next_id)
                    next_t = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
                    cur_embeds = emb_layer(next_t)
            finally:
                self._active_steering = None
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            return _trim_incomplete_tail(text, hit_limit)

    def respond_turn(self, core, sid: str, user_text: str, adapter=None, *, history=()):
        """Run one synchronous SocialCore turn; call Broca generation ONLY when speech gate opens."""
        mode = getattr(self, "mode", "legacy")
        if getattr(self, "perception_head", None) is not None and mode == "drive":
            perceived = self.perceive(user_text, history=history)
            features = perception_to_features(
                perceived, user_text, prev_vec=getattr(core.field, "perception_vec", None)
            )
        else:
            if adapter is None:
                raise ValueError("adapter is required when perception_head is disabled")
            features = adapter.extract(user_text)
        obs = ObservationInput(sid, features=features)
        decision = core.process(obs)
        if not decision.allow_speech:
            return decision, ""
        if mode == "drive":
            packet = build_drive_thought_packet(core, sid, decision)
            text = self.generate(packet, user_text, history=history)
            if text:
                plan = core.build_speech_plan(sid, decision)
                core.record_speech(sid, plan, text)
            return decision, text
        plan = core.build_speech_plan(sid, decision)
        if mode == "stream":
            packet = build_brain_thought_packet(core, sid, plan)
            text = self.generate(packet, user_text, history=history)
        else:
            packet = build_thought_packet(core, sid, plan)
            text = self.generate(packet, user_text)
        if text:
            core.record_speech(sid, plan, text)
        return decision, text

    def save(self, out_dir):
        from safetensors.torch import save_file

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors = self._adapter_state()
        save_file(tensors, str(out_dir / "thought_bridge.safetensors"))
        if self.mode == "legacy":
            meta = {
                "version": 27,
                "mode": "legacy",
                "base_model": self.model_name,
                "d_thought": self.d_thought,
                "n_prefix": self.n_prefix,
                "lora_r": self.lora_r,
                "lora_alpha": self.lora_alpha,
                "lora_modules": self.lora_modules,
            }
        else:
            has_perc = self.perception_head is not None
            has_assoc = getattr(self, "use_assoc", False)
            is_native = getattr(self, "is_native_voice", False)
            ver = 32 if is_native else (31 if has_assoc else (30 if has_perc else (29 if self.mode == "drive" else 28)))
            meta = {
                "version": ver,
                "mode": self.mode,
                "use_perception": has_perc,
                "use_assoc": has_assoc,
                "use_steering": self.steering is not None,
                "n_steer_layers": self.n_steer_layers,
                "d_perception": D_PERCEPTION if has_perc else 0,
                "base_model": "mara-voice" if is_native else self.model_name,
                "d_thought": self.d_thought,
                "d_brain": self.d_brain,
                "max_brain_tokens": self.max_brain_tokens,
                "emb_std": self.emb_std,
                "lora_r": self.lora_r,
                "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "lora_modules": self.lora_modules,
            }
            if is_native:
                if self.voice_base_dir:
                    meta["voice_base"] = self.voice_base_dir
                else:
                    vb = out_dir / "voice_base"
                    self.model.save_pretrained(vb)
                    meta["voice_base"] = str(vb)
                if hasattr(self.tokenizer, "save"):
                    self.tokenizer.save(out_dir / "mara_tokenizer.json")
        (out_dir / "thought_bridge.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return out_dir

    @classmethod
    def load(cls, path, *, device=None, dtype="auto", model=None, tokenizer=None):
        from safetensors.torch import load_file

        path = Path(path)
        out_dir = path if path.is_dir() else path.parent
        meta = json.loads((out_dir / "thought_bridge.json").read_text(encoding="utf-8"))
        ver = meta.get("version")
        use_assoc = False
        use_steering = bool(meta.get("use_steering", False))
        n_steer_layers = int(meta.get("n_steer_layers", 8))
        model_name = meta["base_model"]
        if ver == 27:
            mode = "legacy"
            use_perception = False
        elif ver == 28:
            mode = meta.get("mode", "stream")
            use_perception = False
        elif ver == 29:
            mode = meta.get("mode", "drive")
            use_perception = False
        elif ver == 30:
            mode = meta.get("mode", "drive")
            use_perception = bool(meta.get("use_perception", True))
        elif ver == 31:
            mode = meta.get("mode", "drive")
            use_perception = bool(meta.get("use_perception", True))
            use_assoc = bool(meta.get("use_assoc", True))
        elif ver == 32:
            mode = meta.get("mode", "drive")
            use_perception = bool(meta.get("use_perception", True))
            use_assoc = bool(meta.get("use_assoc", True))
            vb_local = out_dir / "voice_base"
            if vb_local.is_dir():
                model_name = str(vb_local)
            elif meta.get("voice_base"):
                model_name = str(meta["voice_base"])
            if tokenizer is None and (out_dir / "mara_tokenizer.json").is_file():
                from .voice_tokenizer import MaraByteTokenizer

                tokenizer = MaraByteTokenizer.load(out_dir / "mara_tokenizer.json")
        else:
            raise ValueError("unsupported ThoughtBridge version")
        bridge = cls(
            model_name=model_name,
            mode=mode,
            n_prefix=meta.get("n_prefix", 8),
            lora_r=meta["lora_r"],
            lora_alpha=meta["lora_alpha"],
            lora_dropout=meta.get("lora_dropout", 0.08),
            d_thought=meta.get("d_thought", D_THOUGHT),
            d_brain=meta.get("d_brain", D_BRAIN_TOKEN),
            max_brain_tokens=meta.get("max_brain_tokens", MAX_BRAIN_TOKENS),
            use_perception=use_perception,
            use_assoc=use_assoc,
            use_steering=use_steering,
            n_steer_layers=n_steer_layers,
            dtype=dtype,
            emb_std=meta.get("emb_std"),
            device=device,
            model=model,
            tokenizer=tokenizer,
        )
        tensors = load_file(str(out_dir / "thought_bridge.safetensors"), device=str(bridge.device))
        bridge.load_adapter_state(tensors)
        return bridge
