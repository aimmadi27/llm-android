from dataclasses import dataclass

@dataclass
class GPTConfig:
    block_size: int = 128
    vocab_size: int = 50257  # r50k_base tiktoken vocab size
    n_layers:   int = 4
    n_heads:    int = 4
    n_embd:     int = 128   # reduced to keep model ~15MB after INT8 quantization
    dropout:  float = 0.1
