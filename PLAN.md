# On-Device LLM Android Assistant — Project Plan

Build a small GPT-style language model from scratch, train it on your PC, and deploy it
to an Android phone where it runs fully offline and handles real phone tasks.

---

## What You're Building

```
[User types a message]
         ↓
[Tiny LLM — runs on your phone, no internet needed]
         ↓
[Output parser]
    ↙           ↘
[Chat reply]   [Structured command]
                       ↓
         SET_ALARM / SEND_SMS / OPEN_APP / ...
                       ↓
              [Android executes it]
```

---

## Prerequisites

### On your PC (for training)
- Python 3.10+
- pip
- Git
- NVIDIA GPU recommended (RTX 3060/3070/4060) — CPU-only works but is slow

### For Android
- Android Studio (latest)
- Android phone with USB debugging enabled (or emulator API 30+)
- JDK 17+

---

## Project Structure

```
llm-android/
├── PLAN.md                  ← you are here
├── data/
│   ├── prepare.py           # downloads + tokenizes training text
│   └── intents.jsonl        # your hand-crafted intent examples
├── model/
│   ├── config.py            # model hyperparameters
│   ├── attention.py         # multi-head causal self-attention
│   └── gpt.py               # full transformer model
├── train_pretrain.py        # Stage 1: learn general language
├── train_finetune.py        # Stage 2: learn phone commands
├── export_onnx.py           # convert trained model → ONNX
├── quantize.py              # shrink model for phone (INT8)
├── test_inference.py        # verify model works before Android
├── checkpoints/             # saved model weights go here
└── android/                 # Android Studio project
    └── app/
        ├── src/main/
        │   ├── assets/
        │   │   └── model.onnx       # final quantized model
        │   └── kotlin/com/llmassistant/
        │       ├── MainActivity.kt
        │       ├── ModelRunner.kt
        │       ├── Tokenizer.kt
        │       ├── IntentParser.kt
        │       └── PhoneActions.kt
        └── build.gradle
```

---

## Phase 1 — PC: Install Dependencies

```bash
cd llm-android
pip install torch tiktoken numpy tqdm onnx onnxruntime
```

Verify GPU is available (optional but recommended):
```python
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Phase 2 — PC: Model Architecture

### `model/config.py`
Holds all hyperparameters as a dataclass:
```python
from dataclasses import dataclass

@dataclass
class GPTConfig:
    block_size: int = 128    # max tokens the model sees at once
    vocab_size: int = 8000   # BPE vocabulary size
    n_layers:   int = 4      # number of transformer blocks
    n_heads:    int = 4      # attention heads per block
    n_embd:     int = 256    # embedding dimension
    dropout:   float = 0.1
# ~5M parameters — fast on phone
```

### `model/attention.py`
Causal multi-head self-attention from scratch:
```python
import torch
import torch.nn as nn
import math

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_heads == 0
        self.n_heads = config.n_heads
        self.n_embd  = config.n_embd
        self.head_dim = config.n_embd // config.n_heads

        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.out_proj  = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)

        # causal mask — upper triangle = -inf so tokens can't see the future
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv_proj(x).split(self.n_embd, dim=2)
        # reshape to (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scale = math.sqrt(self.head_dim)
        att = (q @ k.transpose(-2, -1)) / scale
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att = torch.softmax(att, dim=-1)
        att = self.attn_drop(att)

        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out_proj(out))
```

### `model/gpt.py`
Full transformer — one Block + the GPT model class:
```python
import torch
import torch.nn as nn
from model.config import GPTConfig
from model.attention import CausalSelfAttention

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop    = nn.Dropout(config.dropout)
        self.blocks  = nn.Sequential(*[Block(config) for _ in range(config.n_layers)])
        self.ln_f    = nn.LayerNorm(config.n_embd)
        self.head    = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        x = self.blocks(x)
        logits = self.head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
            )
        return logits, loss
```

---

## Phase 3 — PC: Data Preparation

### `data/prepare.py`
Downloads TinyShakespeare, builds a BPE tokenizer vocab, and saves train/val splits:
```python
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

    enc = tiktoken.get_encoding("r50k_base")  # ~50k vocab; we'll trim to 8000 later
    tokens = enc.encode(text)
    tokens = np.array(tokens, dtype=np.uint16)

    n = int(0.9 * len(tokens))
    np.save(os.path.join(DATA_DIR, "train.npy"), tokens[:n])
    np.save(os.path.join(DATA_DIR, "val.npy"),   tokens[n:])
    print(f"Train tokens: {n:,}  Val tokens: {len(tokens)-n:,}")

if __name__ == "__main__":
    main()
```

Run it:
```bash
python data/prepare.py
```

---

## Phase 4 — PC: Pretraining

### `train_pretrain.py`
```python
import os
import math
import numpy as np
import torch
from torch.optim import AdamW
from model.config import GPTConfig
from model.gpt import GPT

# ── config ──────────────────────────────────────────────────────────────────
BLOCK_SIZE  = 128
BATCH_SIZE  = 64
MAX_ITERS   = 5000
EVAL_EVERY  = 500
LR          = 3e-4
GRAD_CLIP   = 1.0
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_PATH   = "checkpoints/pretrain.pt"

# ── data ────────────────────────────────────────────────────────────────────
train_data = np.load("data/train.npy").astype(np.int64)
val_data   = np.load("data/val.npy").astype(np.int64)

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = np.random.randint(0, len(data) - BLOCK_SIZE, size=(BATCH_SIZE,))
    x  = torch.stack([torch.from_numpy(data[i   : i+BLOCK_SIZE  ].copy()) for i in ix])
    y  = torch.stack([torch.from_numpy(data[i+1 : i+BLOCK_SIZE+1].copy()) for i in ix])
    return x.to(DEVICE), y.to(DEVICE)

# ── model ────────────────────────────────────────────────────────────────────
config = GPTConfig(block_size=BLOCK_SIZE)
model  = GPT(config).to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR)

def cosine_lr(step):
    warmup = 100
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / (MAX_ITERS - warmup)
    return 0.1 + 0.5 * (1 - 0.1) * (1 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_lr)

# ── training loop ────────────────────────────────────────────────────────────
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
```

Run it:
```bash
python train_pretrain.py
```

Expected output: val loss should drop from ~8–9 → ~3–4 over 5000 steps.

---

## Phase 5 — PC: Intent Fine-Tuning

### `data/intents.jsonl`
Create this file with 200–500 examples. Format — one JSON per line:
```jsonl
{"input": "set an alarm for 7am", "output": "{\"action\": \"SET_ALARM\", \"hour\": 7, \"minute\": 0, \"label\": \"alarm\"}"}
{"input": "wake me up at 6:30", "output": "{\"action\": \"SET_ALARM\", \"hour\": 6, \"minute\": 30, \"label\": \"wake up\"}"}
{"input": "set a timer for 10 minutes", "output": "{\"action\": \"SET_TIMER\", \"seconds\": 600}"}
{"input": "text mom I'm on my way", "output": "{\"action\": \"SEND_SMS\", \"contact\": \"Mom\", \"message\": \"I'm on my way\"}"}
{"input": "send a message to John saying be there in 5", "output": "{\"action\": \"SEND_SMS\", \"contact\": \"John\", \"message\": \"be there in 5\"}"}
{"input": "email boss the report is done", "output": "{\"action\": \"SEND_EMAIL\", \"contact\": \"boss\", \"message\": \"the report is done\"}"}
{"input": "open YouTube", "output": "{\"action\": \"OPEN_APP\", \"app\": \"YouTube\"}"}
{"input": "launch Spotify", "output": "{\"action\": \"OPEN_APP\", \"app\": \"Spotify\"}"}
{"input": "open camera", "output": "{\"action\": \"OPEN_APP\", \"app\": \"Camera\"}"}
{"input": "what is the capital of France", "output": "{\"action\": \"REPLY\", \"text\": \"The capital of France is Paris.\"}"}
{"input": "how do I cook pasta", "output": "{\"action\": \"REPLY\", \"text\": \"Boil salted water, add pasta, cook for 8-12 minutes.\"}"}
```

Add at least 15–20 examples per action type for reliable detection.

### `train_finetune.py`
```python
import json
import torch
import tiktoken
from torch.optim import AdamW
from model.config import GPTConfig
from model.gpt import GPT

DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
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

config = GPTConfig()
model  = GPT(config).to(DEVICE)
model.load_state_dict(torch.load(CKPT_IN, map_location=DEVICE))
optimizer = AdamW(model.parameters(), lr=LR)

for step in range(MAX_ITERS):
    model.train()
    total_loss = 0.0
    for seq in sequences:
        if len(seq) < 2:
            continue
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
```

Run it:
```bash
python train_finetune.py
```

---

## Phase 6 — PC: ONNX Export + Quantization

### `export_onnx.py`
```python
import torch
import tiktoken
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
```

### `quantize.py`
```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    "checkpoints/model.onnx",
    "checkpoints/model_int8.onnx",
    weight_type=QuantType.QInt8,
)
print("Quantized model saved to checkpoints/model_int8.onnx")
```

Run both:
```bash
python export_onnx.py
python quantize.py
```

---

## Phase 7 — PC: Verify Before Android

### `test_inference.py`
```python
import json
import numpy as np
import tiktoken
import onnxruntime as ort

enc = ort.InferenceSession("checkpoints/model_int8.onnx")
tok = tiktoken.get_encoding("r50k_base")

def generate(prompt, max_new_tokens=80):
    ids = tok.encode(f"<|user|>{prompt}<|assistant|>")
    for _ in range(max_new_tokens):
        inp = np.array([ids[-128:]], dtype=np.int64)
        logits = enc.run(["logits"], {"input_ids": inp})[0]
        next_id = int(np.argmax(logits[0, -1]))
        ids.append(next_id)
        text = tok.decode(ids)
        if "<|end|>" in text:
            break
    return tok.decode(ids)

# test intent detection
print(generate("open YouTube"))
print(generate("set an alarm for 8am"))
print(generate("what is 2 + 2"))
```

Run:
```bash
python test_inference.py
```

You should see JSON output for the first two and a text reply for the third.

---

## Phase 8 — Android App

### Step 1: Create Android Project in Android Studio
- New Project → Empty Activity
- Name: `LLMAssistant`
- Package: `com.llmassistant`
- Language: Kotlin
- Min SDK: API 30 (Android 11)

### Step 2: Add ONNX Runtime dependency
In `app/build.gradle`:
```gradle
dependencies {
    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.17.0'
    // existing deps...
}
```

### Step 3: Copy model to assets
```bash
cp checkpoints/model_int8.onnx android/app/src/main/assets/model.onnx
```

### Step 4: Add Android permissions
In `AndroidManifest.xml`:
```xml
<uses-permission android:name="android.permission.SEND_SMS"/>
<uses-permission android:name="android.permission.READ_CONTACTS"/>
<uses-permission android:name="android.permission.SET_ALARM"/>
```

### Step 5: `ModelRunner.kt`
Loads the ONNX model from assets and runs inference:
```kotlin
package com.llmassistant

import ai.onnxruntime.*
import android.content.Context
import java.nio.LongBuffer

class ModelRunner(context: Context) {
    private val session: OrtSession
    private val env = OrtEnvironment.getEnvironment()

    init {
        val bytes = context.assets.open("model.onnx").readBytes()
        session = env.createSession(bytes)
    }

    fun runInference(tokenIds: LongArray): FloatArray {
        val shape = longArrayOf(1, tokenIds.size.toLong())
        val tensor = OnnxTensor.createTensor(env, LongBuffer.wrap(tokenIds), shape)
        val output = session.run(mapOf("input_ids" to tensor))
        val logits = output[0].value as Array<Array<FloatArray>>
        return logits[0].last()  // logits for the last token
    }

    fun close() = session.close()
}
```

### Step 6: `Tokenizer.kt`
Port the BPE tokenizer. For simplicity at this stage, use a JSON vocab file
exported from tiktoken. Export it from Python first:
```python
# run this once on PC to export vocab
import tiktoken, json
enc = tiktoken.get_encoding("r50k_base")
vocab = {enc.decode([i]): i for i in range(8000) if len(enc.decode([i])) > 0}
with open("android/app/src/main/assets/vocab.json", "w") as f:
    json.dump(vocab, f)
```

Then in Kotlin:
```kotlin
package com.llmassistant

import android.content.Context
import org.json.JSONObject

class Tokenizer(context: Context) {
    private val vocab: Map<String, Int>
    private val reverseVocab: Map<Int, String>

    init {
        val json = context.assets.open("vocab.json").bufferedReader().readText()
        val obj  = JSONObject(json)
        vocab        = obj.keys().asSequence().associateWith { obj.getInt(it) }
        reverseVocab = vocab.entries.associate { (k, v) -> v to k }
    }

    fun encode(text: String): LongArray {
        // simple word-piece fallback — replace with full BPE for production
        return text.split("").filter { it.isNotEmpty() }
            .map { vocab[it]?.toLong() ?: 0L }
            .toLongArray()
    }

    fun decode(ids: List<Int>): String = ids.mapNotNull { reverseVocab[it] }.joinToString("")
}
```

> **Note**: For a proper BPE tokenizer in Kotlin, consider the open-source
> `jtokkit` library (drop-in tiktoken port for JVM).

### Step 7: `IntentParser.kt`
Parses model output JSON into a sealed class:
```kotlin
package com.llmassistant

import org.json.JSONObject

sealed class PhoneIntent {
    data class SetAlarm(val hour: Int, val minute: Int, val label: String) : PhoneIntent()
    data class SetTimer(val seconds: Int) : PhoneIntent()
    data class SendSms(val contact: String, val message: String) : PhoneIntent()
    data class SendEmail(val contact: String, val message: String) : PhoneIntent()
    data class OpenApp(val app: String) : PhoneIntent()
    data class Reply(val text: String) : PhoneIntent()
}

object IntentParser {
    fun parse(modelOutput: String): PhoneIntent {
        return try {
            val json = JSONObject(modelOutput.substringAfter("{\"").let { "{\"$it" }.trim())
            when (json.getString("action")) {
                "SET_ALARM"  -> PhoneIntent.SetAlarm(json.getInt("hour"), json.getInt("minute"), json.optString("label", "alarm"))
                "SET_TIMER"  -> PhoneIntent.SetTimer(json.getInt("seconds"))
                "SEND_SMS"   -> PhoneIntent.SendSms(json.getString("contact"), json.getString("message"))
                "SEND_EMAIL" -> PhoneIntent.SendEmail(json.getString("contact"), json.getString("message"))
                "OPEN_APP"   -> PhoneIntent.OpenApp(json.getString("app"))
                else         -> PhoneIntent.Reply(json.optString("text", modelOutput))
            }
        } catch (e: Exception) {
            PhoneIntent.Reply(modelOutput)
        }
    }
}
```

### Step 8: `PhoneActions.kt`
Executes the intents using Android APIs:
```kotlin
package com.llmassistant

import android.content.Context
import android.content.Intent
import android.provider.AlarmClock
import android.telephony.SmsManager
import android.net.Uri

object PhoneActions {
    fun execute(context: Context, intent: PhoneIntent) {
        when (intent) {
            is PhoneIntent.SetAlarm -> {
                val i = Intent(AlarmClock.ACTION_SET_ALARM).apply {
                    putExtra(AlarmClock.EXTRA_HOUR, intent.hour)
                    putExtra(AlarmClock.EXTRA_MINUTES, intent.minute)
                    putExtra(AlarmClock.EXTRA_MESSAGE, intent.label)
                    putExtra(AlarmClock.EXTRA_SKIP_UI, false)
                }
                context.startActivity(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            }
            is PhoneIntent.SetTimer -> {
                val i = Intent(AlarmClock.ACTION_SET_TIMER).apply {
                    putExtra(AlarmClock.EXTRA_LENGTH, intent.seconds)
                    putExtra(AlarmClock.EXTRA_SKIP_UI, false)
                }
                context.startActivity(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            }
            is PhoneIntent.SendSms -> {
                SmsManager.getDefault().sendTextMessage(intent.contact, null, intent.message, null, null)
            }
            is PhoneIntent.SendEmail -> {
                val i = Intent(Intent.ACTION_SEND).apply {
                    type = "message/rfc822"
                    putExtra(Intent.EXTRA_EMAIL, arrayOf(intent.contact))
                    putExtra(Intent.EXTRA_TEXT, intent.message)
                }
                context.startActivity(Intent.createChooser(i, "Send email").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            }
            is PhoneIntent.OpenApp -> {
                val pkg = context.packageManager.getInstalledApplications(0)
                    .firstOrNull { it.loadLabel(context.packageManager).toString().equals(intent.app, ignoreCase = true) }
                    ?.packageName
                pkg?.let {
                    val i = context.packageManager.getLaunchIntentForPackage(it)
                    i?.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    context.startActivity(i!!)
                }
            }
            is PhoneIntent.Reply -> { /* handled by UI */ }
        }
    }
}
```

### Step 9: `MainActivity.kt`
Simple Jetpack Compose chat UI that wires everything together:
```kotlin
package com.llmassistant

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp

class MainActivity : ComponentActivity() {
    private lateinit var runner: ModelRunner
    private lateinit var tokenizer: Tokenizer

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        runner    = ModelRunner(this)
        tokenizer = Tokenizer(this)

        setContent { ChatScreen() }
    }

    @Composable
    fun ChatScreen() {
        val messages = remember { mutableStateListOf<Pair<String, String>>() }
        var input by remember { mutableStateOf("") }
        val context = this

        Column(Modifier.fillMaxSize().padding(16.dp)) {
            LazyColumn(Modifier.weight(1f)) {
                items(messages) { (user, bot) ->
                    Text("You: $user", style = MaterialTheme.typography.bodyMedium)
                    Text("Bot: $bot", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.height(8.dp))
                }
            }
            Row {
                TextField(value = input, onValueChange = { input = it }, modifier = Modifier.weight(1f), placeholder = { Text("Ask something...") })
                Button(onClick = {
                    val userMsg = input.trim()
                    if (userMsg.isEmpty()) return@Button
                    input = ""

                    // run inference (move to coroutine / background thread in production)
                    val prompt  = "<|user|>$userMsg<|assistant|>"
                    val ids     = tokenizer.encode(prompt)
                    val logits  = runner.runInference(ids)
                    val nextId  = logits.indices.maxByOrNull { logits[it] } ?: 0
                    val output  = tokenizer.decode(listOf(nextId))

                    val intent = IntentParser.parse(output)
                    PhoneActions.execute(context, intent)
                    val reply = if (intent is PhoneIntent.Reply) intent.text else "Done: $output"
                    messages.add(userMsg to reply)
                }) { Text("Send") }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        runner.close()
    }
}
```

---

## End-to-End Verification Checklist

- [ ] `python data/prepare.py` — downloads data, saves `train.npy` + `val.npy`
- [ ] `python train_pretrain.py` — val loss decreases to < 4.0
- [ ] `python train_finetune.py` — avg loss decreases to < 0.5
- [ ] `python export_onnx.py` — `checkpoints/model.onnx` created
- [ ] `python quantize.py` — `checkpoints/model_int8.onnx` created (< 50 MB)
- [ ] `python test_inference.py` — JSON output for "open YouTube", "set alarm for 8am"
- [ ] Android app builds and installs without errors
- [ ] Typing "open YouTube" → YouTube launches on phone
- [ ] Typing "set an alarm for 7am" → alarm appears in Clock app
- [ ] Typing "what is 2+2" → text reply appears in chat

---

## Common Issues & Fixes

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` returns False | Install CUDA version of PyTorch from pytorch.org |
| ONNX export fails with dynamic shapes | Ensure `dynamic_axes` covers both input and output |
| Android: model file not found | Confirm `model.onnx` is in `app/src/main/assets/` not `res/` |
| SMS not sending | Grant `SEND_SMS` permission at runtime (Android 6+) |
| Model output is garbage | Fine-tuning dataset too small — add more examples |
| App crashes on inference | Move `runner.runInference()` to a background coroutine with `Dispatchers.IO` |

---

## Recommended Learning Resources

- [Karpathy's makemore / nanoGPT](https://github.com/karpathy/nanoGPT) — the cleanest GPT from scratch reference
- [ONNX Runtime Android docs](https://onnxruntime.ai/docs/install/#install-on-web-and-mobile) — official guide
- [jtokkit](https://github.com/knuddelsgmbh/jtokkit) — tiktoken-compatible BPE tokenizer for Kotlin/JVM
