import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import Dataset

MODEL_ID  = "meta-llama/Llama-3.2-1B-Instruct"
CKPT_OUT  = "checkpoints/llama_finetuned"
DEVICE    = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

SYSTEM_PROMPT = (
    "You are a phone assistant. Given a user request, output a JSON command. "
    "Always respond with valid JSON only — no explanation, no extra text."
)

def format_example(inp, out):
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n"
        f"{inp}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
        f"{out}<|eot_id|>"
    )


class IntentDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=128):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.items      = []
        for e in examples:
            text = format_example(e["input"], e["output"])
            enc  = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
            ids  = enc["input_ids"][0]
            self.items.append({"input_ids": ids, "labels": ids.clone()})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


print(f"Loading tokenizer and model on {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)

lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=4,           # smaller rank = fewer trainable params = less memory
    lora_alpha=8,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

with open("data/intents.jsonl") as f:
    examples = [json.loads(l) for l in f if l.strip()]

dataset = IntentDataset(examples, tokenizer)
print(f"Training on {len(dataset)} examples...")

args = TrainingArguments(
    output_dir=CKPT_OUT,
    num_train_epochs=3,           # fewer passes — Llama already knows language
    per_device_train_batch_size=1, # smallest possible batch
    gradient_accumulation_steps=2, # effective batch = 2, light on memory
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=5,
    logging_steps=10,
    save_strategy="no",           # skip mid-run saves to avoid extra I/O
    bf16=False,
    fp16=False,
    report_to="none",
    dataloader_num_workers=0,     # no forking — avoids MPS deadlocks
    use_mps_device=(DEVICE == "mps"),
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding=True),
)

trainer.train()
model.save_pretrained(CKPT_OUT)
tokenizer.save_pretrained(CKPT_OUT)
print(f"Fine-tuned model saved to {CKPT_OUT}")
