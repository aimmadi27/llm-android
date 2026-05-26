import torch
from model.config import GPTConfig
from model.gpt import GPT

DEVICE = "cpu"
config = GPTConfig()
model  = GPT(config).to(DEVICE)
model.load_state_dict(torch.load("checkpoints/finetuned.pt", map_location=DEVICE))
model.eval()

dummy_input = torch.zeros(1, config.block_size, dtype=torch.long)

torch.onnx.export(
    model,
    dummy_input,
    "checkpoints/model.onnx",
    input_names=["input_ids"],
    output_names=["logits"],
    dynamic_axes={"input_ids": {1: "seq_len"}, "logits": {1: "seq_len"}},
    opset_version=17,
)
print("Exported to checkpoints/model.onnx")
