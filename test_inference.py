import numpy as np
import tiktoken
import onnxruntime as ort

session = ort.InferenceSession("checkpoints/model_int8.onnx")
tok     = tiktoken.get_encoding("r50k_base")


def generate(prompt, max_new_tokens=80):
    ids = tok.encode(f"<|user|>{prompt}<|assistant|>")
    for _ in range(max_new_tokens):
        inp    = np.array([ids[-128:]], dtype=np.int64)
        logits = session.run(["logits"], {"input_ids": inp})[0]
        next_id = int(np.argmax(logits[0, -1]))
        ids.append(next_id)
        text = tok.decode(ids)
        if "<|end|>" in text:
            break
    return tok.decode(ids)


print(generate("open YouTube"))
print(generate("set an alarm for 8am"))
print(generate("what is 2 + 2"))
