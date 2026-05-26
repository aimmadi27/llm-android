import os
import math
import numpy as np
import torch
from torch.optim import AdamW
from model.config import GPTConfig
from model.gpt import GPT

BLOCK_SIZE = 128
BATCH_SIZE = 16
MAX_ITERS  = 8000
EVAL_EVERY = 500
LR         = 3e-4
GRAD_CLIP  = 1.0
DEVICE     = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
CKPT_PATH  = "checkpoints/pretrain.pt"

train_data = np.load("data/train.npy").astype(np.int64)
val_data   = np.load("data/val.npy").astype(np.int64)


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = np.random.randint(0, len(data) - BLOCK_SIZE, size=(BATCH_SIZE,))
    x = torch.stack([torch.from_numpy(data[i   : i+BLOCK_SIZE  ].copy()) for i in ix])
    y = torch.stack([torch.from_numpy(data[i+1 : i+BLOCK_SIZE+1].copy()) for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


config    = GPTConfig(block_size=BLOCK_SIZE)
model     = GPT(config).to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR)


def cosine_lr(step):
    warmup = 100
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / (MAX_ITERS - warmup)
    return 0.1 + 0.5 * (1 - 0.1) * (1 + math.cos(math.pi * progress))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_lr)

os.makedirs("checkpoints", exist_ok=True)
for step in range(MAX_ITERS + 1):
    model.train()
    x, y = get_batch("train")
    _, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    scheduler.step()

    if step % EVAL_EVERY == 0:
        model.eval()
        with torch.no_grad():
            _, val_loss = model(*get_batch("val"))
        print(f"step {step:5d} | train loss {loss.item():.4f} | val loss {val_loss.item():.4f}")
        torch.save(model.state_dict(), CKPT_PATH)

print("Pretraining done. Checkpoint saved to", CKPT_PATH)
