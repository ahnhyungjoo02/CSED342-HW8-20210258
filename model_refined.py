"""Problem 3: compare attention, normalization, dropout, position encodings and FFNs."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model_refined_config import GPTConfig


INIT_STD = 0.02


def get_batch(data, batch_size, block_size, device="cpu", generator=None):
    """Prepare input token IDs and their correct next-token IDs.
    Example: input = [12, 300, 87], target = [300, 87, 42].
    The targets are prepared here; students do not need to move them.
    """
    if data.numel() <= block_size:
        raise ValueError("A split needs at least block_size + 1 tokens.")
    starts = torch.randint(0, data.numel() - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size).unsqueeze(0)
    positions = starts[:, None] + offsets
    x = data[positions].to(device)
    y = data[positions + 1].to(device)
    return x, y


class RotaryPositionEmbedding(nn.Module):
    """Rotate adjacent coordinate pairs in each attention head (Su et al., 2021)."""

    def __init__(self, block_size, head_dim):
        super().__init__()
        positions = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)
        even_dims = torch.arange(0, head_dim, 2, dtype=torch.float32)
        angles = positions / (10000.0 ** (even_dims / head_dim))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x):
        # (T, head_dim / 2) broadcasts over the batch and heads.
        length = x.size(-2)
        cos = self.cos[:length].to(dtype=x.dtype)
        sin = self.sin[:length].to(dtype=x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.block_size = config.block_size
        self.rope = (RotaryPositionEmbedding(self.block_size, self.head_dim)
                     if config.position_type == "rope" else None)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            .view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )

    def forward(self, x):
        """Masked multi-head attention."""
        batch_size, length, embedding_size = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        # Each of q, k, v has shape (B, number of heads, T, head size).
        q, k, v = [a.reshape(batch_size, length, self.n_head, self.head_dim)
                   .transpose(1, 2) for a in (q, k, v)]
        if self.rope is not None:
            q, k = self.rope(q), self.rope(k)
        # True means the query may attend to the key position.
        mask = self.causal_mask[:, :, :length, :length]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        out = weights @ v
        out = out.transpose(1, 2).reshape(batch_size, length, embedding_size)
        return self.resid_dropout(self.c_proj(out))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.n_embd
        # Three projections instead of two: 3 * d * hidden_dim ~= 2 * d * (4 * d).
        hidden_dim = 8 * d // 3
        self.gate_proj = nn.Linear(d, hidden_dim)
        self.up_proj = nn.Linear(d, hidden_dim)
        self.c_proj = nn.Linear(hidden_dim, d)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        value = self.up_proj(x)
        return self.dropout(self.c_proj(gate * value))


def _make_norm(config):
    # Keep epsilon fixed across H3 and H4, including the final normalization.
    norm = nn.RMSNorm if config.norm_kind == "rmsnorm" else nn.LayerNorm
    return norm(config.n_embd, eps=1e-5)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pre_norm = config.norm_type == "pre"
        self.ln_1 = _make_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = _make_norm(config)
        self.mlp = SwiGLU(config) if config.activation == "swiglu" else MLP(config)

    def forward(self, x):
        if self.pre_norm:
            x = x + self.attn(self.ln_1(x))
            return x + self.mlp(self.ln_2(x))

        x = self.ln_1(x + self.attn(x))
        return self.ln_2(x + self.mlp(x))


class SinusoidalPositionEncoding(nn.Module):
    """Fixed position vectors with the same lookup interface as nn.Embedding."""

    def __init__(self, block_size, n_embd, scale=1.0):
        super().__init__()
        positions = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)
        even_dims = torch.arange(0, n_embd, 2, dtype=torch.float32)
        angles = positions / (10000.0 ** (even_dims / n_embd))
        pe = torch.empty(block_size, n_embd, dtype=torch.float32)
        pe[:, 0::2] = angles.sin()
        pe[:, 1::2] = angles[:, :n_embd // 2].cos()
        self.register_buffer("pe", pe * scale, persistent=False)

    def forward(self, positions):
        return self.pe[positions]


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        if config.position_type == "learned":
            self.wpe = nn.Embedding(config.block_size, config.n_embd)
        elif config.position_type == "rope":
            # Position information enters through Q and K in each attention layer.
            self.wpe = None
        else:
            # Each sin/cos pair has RMS 1/sqrt(2). Only H1S matches the initial token RMS.
            scale = INIT_STD * math.sqrt(2) if config.position_type == "sinusoidal_scaled" else 1.0
            self.wpe = SinusoidalPositionEncoding(config.block_size, config.n_embd, scale)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        # Post-LN already normalizes the output of the last block.
        self.ln_f = _make_norm(config) if config.norm_type == "pre" else nn.Identity()
        # Unembedding: map each embedding to scores for the vocabulary.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=INIT_STD / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx):
        """Predict next-token logits of shape (B, T, V), where V=512."""
        x = self.wte(idx)
        if self.wpe is not None:
            positions = torch.arange(idx.shape[1], device=idx.device)
            x = x + self.wpe(positions)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def num_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
        return generate(self, idx, max_new_tokens, temperature, top_k, generator)


def causal_lm_loss(logits, targets):
    """Cross-entropy loss for predicting the next token."""
    scores = logits.reshape(-1, logits.shape[-1])
    correct_tokens = targets.reshape(-1)
    return F.cross_entropy(scores, correct_tokens)


def learning_rate(step, settings):
    """train.py calls this hook before each optimizer update, starting at step 1."""
    schedule = settings.get("lr_schedule", "cosine")
    if schedule == "cosine":
        from train import step_learning_rate
        return step_learning_rate(step, settings)
    if schedule != "wsd":
        raise ValueError(f"Unknown lr_schedule={schedule!r}.")

    # WSD (Hu et al., 2024) with linear decay over the last fraction of training.
    fraction = settings["decay_fraction"]
    if not 0 < fraction <= 1:
        raise ValueError("decay_fraction must be in (0, 1].")
    total = settings["max_steps"]
    warmup = min(settings["warmup_steps"], total)
    peak = settings["learning_rate"]
    if warmup and step <= warmup:
        return peak * step / warmup

    # Preserve warmup when a short --steps override leaves little room for decay.
    stable_end = max(warmup, total - max(1, round(total * fraction)))
    if step <= stable_end:
        return peak
    floor = peak * settings["min_lr_ratio"]
    if step >= total:
        return floor
    return floor + (peak - floor) * (total - step) / (total - stable_end)


def train_step(model, optimizer, x, y, grad_clip=1.0):
    """Perform one optimizer update and return the loss as a float."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = causal_lm_loss(logits, y)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().item())


def select_next_token(scores, temperature=0.0, top_k=None, generator=None):
    """Provided helper: choose the most likely token, or sample if requested."""
    if temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)
    scores = scores / temperature
    if top_k is not None:
        values, indices = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1)
        scores = torch.full_like(scores, float("-inf")).scatter(-1, indices, values)
    return torch.multinomial(F.softmax(scores, dim=-1), 1, generator=generator)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
    """Generate one token at a time starting from the given prompt."""
    if max_new_tokens < 0 or temperature < 0 or (top_k is not None and top_k < 1):
        raise ValueError("Use nonnegative length/temperature and positive top_k.")
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = idx[:, -model.config.block_size:]
            scores = model(context)[:, -1, :]
            next_token = select_next_token(scores, temperature, top_k, generator)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
    finally:
        model.train(was_training)
