"""Day 1 presets for Problem 3. Example: HW8_EXPERIMENT=C python train.py --module model_refined --out runs/C"""
import os
from dataclasses import dataclass, field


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


def _preset():
    name = os.getenv("HW8_EXPERIMENT", "A").strip().upper()
    if name not in DAY1:
        raise ValueError(f"Unknown HW8_EXPERIMENT={name!r}. Choose A through H.")
    return DAY1[name]


@dataclass
class GPTConfig:
    # train.py uses defaults. Explicit values from a saved checkpoint take priority.
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = field(default_factory=lambda: _preset()[0])
    n_embd: int = 256
    dropout: float = field(default_factory=lambda: _preset()[2])
    norm_type: str = field(default_factory=lambda: _preset()[1])

    def __post_init__(self):
        if min(self.block_size, self.n_layer, self.n_head, self.n_embd) < 1 or self.n_embd % self.n_head:
            raise ValueError("Invalid model dimensions.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        if self.norm_type not in ("pre", "post"):
            raise ValueError("norm_type must be 'pre' or 'post'.")
