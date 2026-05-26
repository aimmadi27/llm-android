import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
CKPT       = "checkpoints/llama_finetuned"
DEVICE     = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

SYSTEM_PROMPT = (
    "You are a phone assistant. Given a user request, output a JSON command. "
    "Always respond with valid JSON only — no explanation, no extra text."
)

print(f"Loading model on {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(CKPT)
base      = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
model     = PeftModel.from_pretrained(base, CKPT).to(DEVICE)
model.eval()


def generate(user_input, max_new_tokens=100):
    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n"
        f"{user_input}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    reply = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    return reply.strip()


tests = [
    "open YouTube",
    "can you open Instagram on a new tab",
    "call mom",
    "set an alarm for 7am",
    "navigate to the airport",
    "flashlight on",
    "search for best pizza near me",
    "turn up the volume",
    "remind me to take medicine at 8pm",
    "what is 2 + 2",
]

print("\n--- Inference tests ---")
for t in tests:
    print(f"\nInput : {t}")
    print(f"Output: {generate(t)}")
