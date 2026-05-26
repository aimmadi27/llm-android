import os
import urllib.request
import tiktoken
import numpy as np

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = os.path.dirname(__file__)


def main():
    raw_path = os.path.join(DATA_DIR, "input.txt")
    if not os.path.exists(raw_path):
        print("Downloading TinyShakespeare...")
        urllib.request.urlretrieve(DATA_URL, raw_path)

    with open(raw_path, "r") as f:
        text = f.read()

    enc = tiktoken.get_encoding("r50k_base")
    tokens = enc.encode(text)
    tokens = np.array(tokens, dtype=np.uint16)

    n = int(0.9 * len(tokens))
    np.save(os.path.join(DATA_DIR, "train.npy"), tokens[:n])
    np.save(os.path.join(DATA_DIR, "val.npy"),   tokens[n:])
    print(f"Train tokens: {n:,}  Val tokens: {len(tokens)-n:,}")


if __name__ == "__main__":
    main()
