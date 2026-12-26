"""MaraVoiceLM (V32): compact native Russian Transformer speech cortex (~46M params).

PyTorch is imported lazily ONLY inside factory/load functions so `mara` stays
zero-dependency. Architecture: Llama/Qwen-style GQA + SwiGLU + RMSNorm + RoPE
with weight-tied embeddings and native `.model.layers` layout for V31.1 steering.
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass
class MaraVoiceConfig:
    vocab_size: int = 16384
    hidden_size: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 4
    intermediate_size: int = 1536
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    def __post_init__(self):
        if self.hidden_size % self.n_heads != 0:
            raise ValueError("hidden_size must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if (self.hidden_size // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.n_heads

    def param_count(self) -> int:
        d = self.hidden_size
        kv_d = self.n_kv_heads * self.head_dim
        ff = self.intermediate_size
        embed = self.vocab_size * d
        attn = d * d + d * kv_d + d * kv_d + d * d
        mlp = d * ff + d * ff + ff * d
        per_layer = attn + mlp + 2 * d
        final_norm = d
        head = 0 if self.tie_word_embeddings else self.vocab_size * d
        return embed + self.n_layers * per_layer + final_norm + head

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "MaraVoiceConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def tiny(cls, vocab_size: int = 512) -> "MaraVoiceConfig":
        return cls(
            vocab_size=vocab_size,
            hidden_size=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            intermediate_size=128,
            max_seq_len=128,
        )


def _build_voice_lm_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class MaraVoiceOutput:
        __slots__ = ("loss", "logits", "past_key_values", "hidden_states")

        def __init__(self, loss, logits, past_key_values, hidden_states):
            self.loss = loss
            self.logits = logits
            self.past_key_values = past_key_values
            self.hidden_states = hidden_states

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * rms).to(x.dtype) * self.weight

    def _rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_rope(q, k, cos, sin):
        cos = cos.to(q.dtype)
        sin = sin.to(q.dtype)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)

    class MaraVoiceAttention(nn.Module):
        def __init__(self, config: MaraVoiceConfig):
            super().__init__()
            self.n_heads = config.n_heads
            self.n_kv_heads = config.n_kv_heads
            self.head_dim = config.head_dim
            self.n_rep = self.n_heads // self.n_kv_heads
            self.q_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)

        def forward(self, x, cos, sin, attn_mask=None, past_kv=None, use_cache=False):
            bsz, q_len, _ = x.shape
            q = self.q_proj(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = _apply_rope(q, k, cos, sin)

            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
            new_past = (k, v) if use_cache else None

            if self.n_rep > 1:
                k_rep = k.repeat_interleave(self.n_rep, dim=1)
                v_rep = v.repeat_interleave(self.n_rep, dim=1)
            else:
                k_rep, v_rep = k, v

            if attn_mask is not None:
                out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask)
            else:
                out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(q_len > 1 and past_kv is None))
            out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_heads * self.head_dim)
            return self.o_proj(out), new_past

    class MaraVoiceMLP(nn.Module):
        def __init__(self, config: MaraVoiceConfig):
            super().__init__()
            self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
            self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
            self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class MaraVoiceBlock(nn.Module):
        def __init__(self, config: MaraVoiceConfig):
            super().__init__()
            self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.self_attn = MaraVoiceAttention(config)
            self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.mlp = MaraVoiceMLP(config)

        def forward(self, x, cos, sin, attn_mask=None, past_kv=None, use_cache=False):
            h, new_past = self.self_attn(
                self.input_layernorm(x), cos, sin, attn_mask=attn_mask, past_kv=past_kv, use_cache=use_cache
            )
            x = x + h
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x, new_past

    class MaraVoiceInner(nn.Module):
        def __init__(self, config: MaraVoiceConfig):
            super().__init__()
            self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
            self.layers = nn.ModuleList([MaraVoiceBlock(config) for _ in range(config.n_layers)])
            self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    class MaraVoiceLM(nn.Module):
        is_mara_voice = True

        def __init__(self, config: MaraVoiceConfig):
            super().__init__()
            self.config = config
            self.model = MaraVoiceInner(config)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            if config.tie_word_embeddings:
                self.lm_head.weight = self.model.embed_tokens.weight

            self._rope_cos = None
            self._rope_sin = None
            self._init_weights()
            self._ensure_rope(config.max_seq_len, device="cpu")

        def _init_weights(self):
            std = 0.02
            for mod in self.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.normal_(mod.weight, mean=0.0, std=std)
                elif isinstance(mod, nn.Embedding):
                    nn.init.normal_(mod.weight, mean=0.0, std=std)
            # Residual scaling for stable deep training.
            res_std = std / math.sqrt(2.0 * self.config.n_layers)
            for blk in self.model.layers:
                nn.init.normal_(blk.self_attn.o_proj.weight, mean=0.0, std=res_std)
                nn.init.normal_(blk.mlp.down_proj.weight, mean=0.0, std=res_std)

        def _ensure_rope(self, seq_len: int, device):
            if (
                self._rope_cos is not None
                and self._rope_cos.shape[2] >= seq_len
                and self._rope_cos.device == torch.device(device)
            ):
                return
            dim = self.config.head_dim
            inv_freq = 1.0 / (
                self.config.rope_theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
            )
            t = torch.arange(max(seq_len, self.config.max_seq_len), device=device, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self._rope_cos = emb.cos().unsqueeze(0).unsqueeze(0)
            self._rope_sin = emb.sin().unsqueeze(0).unsqueeze(0)

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def forward(
            self,
            input_ids=None,
            inputs_embeds=None,
            attention_mask=None,
            labels=None,
            past_key_values=None,
            use_cache=False,
            output_hidden_states=False,
        ):
            if inputs_embeds is None:
                if input_ids is None:
                    raise ValueError("either input_ids or inputs_embeds must be provided")
                x = self.model.embed_tokens(input_ids)
            else:
                x = inputs_embeds

            bsz, q_len, _ = x.shape
            past_len = past_key_values[0][0].shape[2] if past_key_values else 0
            total_len = past_len + q_len
            self._ensure_rope(total_len, x.device)
            cos = self._rope_cos[:, :, past_len:total_len, :]
            sin = self._rope_sin[:, :, past_len:total_len, :]

            sdpa_mask = None
            if attention_mask is not None or (past_len > 0 and q_len > 1):
                q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
                causal = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # [1, 1, q_len, total_len]
                if attention_mask is not None:
                    key_ok = attention_mask[:, None, None, :].to(torch.bool)
                    allow = causal & key_ok
                    # Prevent all-masked rows from producing NaN under left-padding.
                    row_any = allow.any(dim=-1, keepdim=True)
                    allow = torch.where(row_any, allow, causal)
                else:
                    allow = causal
                sdpa_mask = allow

            all_hidden = (x,) if output_hidden_states else None
            new_past = [] if use_cache else None
            for i, layer in enumerate(self.model.layers):
                p_kv = past_key_values[i] if past_key_values is not None else None
                out = layer(x, cos, sin, attn_mask=sdpa_mask, past_kv=p_kv, use_cache=use_cache)
                if isinstance(out, tuple):
                    x, layer_past = out
                else:
                    x, layer_past = out, None
                if output_hidden_states:
                    all_hidden = all_hidden + (x,)
                if use_cache:
                    new_past.append(layer_past)

            x = self.model.norm(x)
            if output_hidden_states:
                all_hidden = all_hidden[:-1] + (x,)
            logits = self.lm_head(x)

            loss = None
            if labels is not None:
                shift_logits = logits[:, :-1, :].float().contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

            return MaraVoiceOutput(
                loss=loss,
                logits=logits,
                past_key_values=tuple(new_past) if use_cache else None,
                hidden_states=all_hidden,
            )

        def save_pretrained(self, out_dir):
            from safetensors.torch import save_file

            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            sd = {
                k: v.detach().cpu().contiguous()
                for k, v in self.state_dict().items()
                if not (self.config.tie_word_embeddings and k == "lm_head.weight")
            }
            save_file(sd, str(out_path / "mara_voice.safetensors"))
            (out_path / "mara_voice_config.json").write_text(
                json.dumps(self.config.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return out_path

        @classmethod
        def load_pretrained(cls, path, *, device="cpu", dtype=None):
            from safetensors.torch import load_file

            p = Path(path)
            cfg = MaraVoiceConfig.from_dict(
                json.loads((p / "mara_voice_config.json").read_text(encoding="utf-8"))
            )
            model = cls(cfg)
            tensors = load_file(str(p / "mara_voice.safetensors"), device="cpu")
            model.load_state_dict(tensors, strict=False)
            if cfg.tie_word_embeddings:
                model.lm_head.weight = model.model.embed_tokens.weight
            if dtype is not None:
                model = model.to(dtype=dtype)
            return model.to(device)

    return MaraVoiceLM


def create_mara_voice_lm(config: MaraVoiceConfig | None = None):
    MaraVoiceLM = _build_voice_lm_classes()
    return MaraVoiceLM(config or MaraVoiceConfig())


def load_mara_voice_lm(path, *, device="cpu", dtype=None):
    MaraVoiceLM = _build_voice_lm_classes()
    return MaraVoiceLM.load_pretrained(path, device=device, dtype=dtype)
