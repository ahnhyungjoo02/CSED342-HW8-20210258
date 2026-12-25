"""Problem 3 presets. Example: HW8_EXPERIMENT=H2 python train.py --module model_refined --out runs/H2"""
import os
from dataclasses import dataclass


# Each row is (attention heads, LayerNorm placement, dropout).
DAY1 = {
    "A": (8, "post", 0.1),  # Problem 2 baseline
    "B": (4, "post", 0.1),
    "C": (8, "pre",  0.1),
    "D": (8, "post", 0.0),
    "E": (4, "pre",  0.1),
    "F": (4, "post", 0.0),
    "G": (8, "pre",  0.0),
    "H": (4, "pre",  0.0),
}

# Extend the Day 1 settings with the position encoding and FFN activation.
PRESETS = {name: (*values, "learned", "gelu") for name, values in DAY1.items()}
PRESETS["H1"] = (*DAY1["H"], "sinusoidal", "gelu")
PRESETS["H1S"] = (*DAY1["H"], "sinusoidal_scaled", "gelu")
PRESETS["H1R"] = (*DAY1["H"], "rope", "gelu")
PRESETS["H2"] = (*DAY1["H"], "learned", "swiglu")
PRESETS["H3"] = (*DAY1["H"], "rope", "swiglu")

def _preset():
    name = os.getenv("HW8_EXPERIMENT", "A").strip().upper()
    if name not in PRESETS:
        raise ValueError(f"Unknown HW8_EXPERIMENT={name!r}. Choose from {', '.join(PRESETS)}.")
    return PRESETS[name]


@dataclass
class GPTConfig:
    # train.py uses defaults. Explicit values from a saved checkpoint take priority.
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int | None = None
    n_embd: int = 256
    dropout: float | None = None
    norm_type: str | None = None
    position_type: str | None = None
    activation: str | None = None

    def __post_init__(self):
        # Older checkpoints supply heads, norm and dropout but may omit newer fields.
        position, activation = "learned", "gelu"
        if None in (self.n_head, self.norm_type, self.dropout):
            heads, norm, dropout, position, activation = _preset()
            if self.n_head is None:
                self.n_head = heads
            if self.norm_type is None:
                self.norm_type = norm
            if self.dropout is None:
                self.dropout = dropout
        if self.position_type is None:
            self.position_type = position
        if self.activation is None:
            self.activation = activation

        if min(self.block_size, self.n_layer, self.n_head, self.n_embd) < 1 or self.n_embd % self.n_head:
            raise ValueError("Invalid model dimensions.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        if self.norm_type not in ("pre", "post"):
            raise ValueError("norm_type must be 'pre' or 'post'.")
        if self.position_type not in ("learned", "sinusoidal", "sinusoidal_scaled", "rope"):
            raise ValueError(f"Unknown position_type={self.position_type!r}.")
        if self.position_type == "rope" and (self.n_embd // self.n_head) % 2:
            raise ValueError("RoPE requires an even head dimension.")
        if self.activation not in ("gelu", "swiglu"):
            raise ValueError(f"Unknown activation={self.activation!r}.")
