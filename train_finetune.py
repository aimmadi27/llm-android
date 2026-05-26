import json
import torch
import tiktoken
from torch.optim import AdamW
from model.config import GPTConfig
from model.gpt import GPT

DEVICE    = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
CKPT_IN   = "checkpoints/pretrain.pt"
CKPT_OUT  = "checkpoints/finetuned.pt"
MAX_ITERS = 300
LR        = 1e-4

enc = tiktoken.get_encoding("r50k_base")


def encode_example(inp, out):
    prompt = f"<|user|>{inp}<|assistant|>{out}<|end|>"
    return enc.encode(prompt)


with open("data/intents.jsonl") as f:
    examples = [json.loads(l) for l in f if l.strip()]

sequences = [encode_example(e["input"], e["output"]) for e in examples]

short = [i for i, s in enumerate(sequences) if len(s) < 2]
if short:
    raise ValueError(f"Intents at lines {short} encoded to fewer than 2 tokens — check intents.jsonl")

config = GPTConfig()
model  = GPT(config).to(DEVICE)
model.load_state_dict(torch.load(CKPT_IN, map_location=DEVICE))
optimizer = AdamW(model.parameters(), lr=LR)

for step in range(MAX_ITERS):
    model.train()
    total_loss = 0.0
    for seq in sequences:
        ids = torch.tensor(seq, dtype=torch.long, device=DEVICE).unsqueeze(0)
        ids = ids[:, :config.block_size]
        x, y = ids[:, :-1], ids[:, 1:]
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if step % 50 == 0:
        print(f"step {step:4d} | avg loss {total_loss/len(sequences):.4f}")

torch.save(model.state_dict(), CKPT_OUT)
print("Fine-tuning done. Checkpoint saved to", CKPT_OUT)
