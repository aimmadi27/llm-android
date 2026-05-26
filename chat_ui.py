import re
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

BASE_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
CKPT       = "checkpoints/llama_finetuned"
DEVICE     = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

SYSTEM_PROMPT = (
    "You are a phone assistant. Given a user request, output a JSON command. "
    "Always respond with valid JSON only — no explanation, no extra text."
)

print(f"Loading Llama 3.2 1B on {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(CKPT)
_base     = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
model     = PeftModel.from_pretrained(_base, CKPT).to(DEVICE)
model.eval()
print("Model ready.")

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>On-Device LLM Assistant</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0f0f0f;
      color: #e0e0e0;
      height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
    }

    .container {
      width: 100%;
      max-width: 680px;
      height: 100vh;
      display: flex;
      flex-direction: column;
      padding: 20px;
    }

    h1 {
      font-size: 1.1rem;
      font-weight: 600;
      color: #fff;
      text-align: center;
      margin-bottom: 6px;
    }

    .subtitle {
      font-size: 0.75rem;
      color: #666;
      text-align: center;
      margin-bottom: 20px;
    }

    #chat {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
      padding: 12px 0;
    }

    .bubble {
      max-width: 75%;
      padding: 10px 14px;
      border-radius: 18px;
      font-size: 0.9rem;
      line-height: 1.45;
      word-break: break-word;
    }

    .user {
      align-self: flex-end;
      background: #2f6df5;
      color: #fff;
      border-bottom-right-radius: 4px;
    }

    .bot {
      align-self: flex-start;
      background: #1e1e1e;
      color: #e0e0e0;
      border-bottom-left-radius: 4px;
      border: 1px solid #2a2a2a;
    }

    .bot.action {
      border-color: #2f6df5;
    }

    .action-badge {
      display: inline-block;
      font-size: 0.65rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      background: #2f6df5;
      color: #fff;
      padding: 2px 7px;
      border-radius: 99px;
      margin-bottom: 6px;
    }

    .bot pre {
      font-family: "SF Mono", "Fira Code", monospace;
      font-size: 0.78rem;
      background: #111;
      padding: 8px 10px;
      border-radius: 8px;
      margin-top: 6px;
      overflow-x: auto;
      color: #7dd3fc;
    }

    .input-row {
      display: flex;
      gap: 10px;
      margin-top: 16px;
    }

    input[type=text] {
      flex: 1;
      background: #1a1a1a;
      border: 1px solid #2a2a2a;
      border-radius: 12px;
      color: #e0e0e0;
      font-size: 0.9rem;
      padding: 12px 16px;
      outline: none;
      transition: border-color 0.2s;
    }

    input[type=text]:focus { border-color: #2f6df5; }
    input[type=text]::placeholder { color: #444; }

    button {
      background: #2f6df5;
      border: none;
      border-radius: 12px;
      color: #fff;
      font-size: 0.9rem;
      font-weight: 600;
      padding: 12px 20px;
      cursor: pointer;
      transition: background 0.2s;
    }

    button:hover { background: #1a5ce0; }
    button:disabled { background: #333; cursor: default; }

    .thinking {
      align-self: flex-start;
      color: #555;
      font-size: 0.8rem;
      padding: 4px 0;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>On-Device LLM Assistant</h1>
    <p class="subtitle">Runs fully offline &mdash; no internet needed</p>

    <div id="chat"></div>

    <div class="input-row">
      <input id="inp" type="text" placeholder='Try "open YouTube" or "set alarm for 7am"' autocomplete="off"/>
      <button id="btn" onclick="send()">Send</button>
    </div>
  </div>

  <script>
    const chat = document.getElementById("chat");
    const inp  = document.getElementById("inp");
    const btn  = document.getElementById("btn");

    inp.addEventListener("keydown", e => { if (e.key === "Enter") send(); });

    function addBubble(text, cls, isHTML=false) {
      const d = document.createElement("div");
      d.className = "bubble " + cls;
      if (isHTML) d.innerHTML = text;
      else d.textContent = text;
      chat.appendChild(d);
      chat.scrollTop = chat.scrollHeight;
      return d;
    }

    async function send() {
      const msg = inp.value.trim();
      if (!msg) return;
      inp.value = "";
      btn.disabled = true;

      addBubble(msg, "user");
      const thinking = addBubble("thinking…", "thinking");

      const res  = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: msg })
      });
      const data = await res.json();
      thinking.remove();

      if (data.action && data.action !== "REPLY") {
        const html = `<span class="action-badge">${data.action}</span><pre>${JSON.stringify(data.payload, null, 2)}</pre>`;
        addBubble(html, "bot action", true);
      } else {
        addBubble(data.text || data.raw, "bot");
      }

      btn.disabled = false;
      inp.focus();
    }

    // welcome message
    addBubble("Hey! I can call contacts, open apps, set alarms & timers, send texts & emails, search the web, get directions, control volume & brightness, toggle flashlight & DND, take notes, and set reminders. What do you need?", "bot");
  </script>
</body>
</html>
"""


FILLER_PREFIX = re.compile(
    r"^(hey,?\s*)?(can you|could you|would you|please|i want you to|i need you to|i'd like you to)\s+",
    re.IGNORECASE,
)
FILLER_SUFFIX = re.compile(
    r"\s+(for me|right now|right away|please|on a new tab|in a new tab|asap|immediately)$",
    re.IGNORECASE,
)

def normalize(text):
    text = FILLER_PREFIX.sub("", text.strip())
    text = FILLER_SUFFIX.sub("", text.strip())
    return text.strip()


def generate(user_input, max_new_tokens=120):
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
    return tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def parse_response(raw):
    try:
        start = raw.index("{")
        payload = json.loads(raw[start:])
        action  = payload.get("action", "REPLY")
        if action == "REPLY":
            return {"action": "REPLY", "text": payload.get("text", raw)}
        return {"action": action, "payload": {k: v for k, v in payload.items() if k != "action"}}
    except (ValueError, json.JSONDecodeError):
        return {"action": "REPLY", "text": raw}


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/chat", methods=["POST"])
def chat():
    msg = request.json.get("message", "").strip()
    if not msg:
        return jsonify({"action": "REPLY", "text": "Please say something!"})
    raw    = generate(normalize(msg))
    result = parse_response(raw)
    result["raw"] = raw
    return jsonify(result)


if __name__ == "__main__":
    print("Starting chat UI at http://localhost:5000")
    app.run(debug=False, port=5000)
