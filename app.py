import re
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from flask import Flask, request, jsonify, render_template_string
from datetime import datetime

app = Flask(__name__)

BASE_MODEL    = "meta-llama/Llama-3.2-1B-Instruct"
CKPT          = "checkpoints/llama_finetuned"
DEVICE        = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
SYSTEM_PROMPT = (
    "You are a phone assistant. Given a user request, output a JSON command. "
    "Always respond with valid JSON only — no explanation, no extra text."
)

FILLER_PREFIX = re.compile(
    r"^(hey,?\s*)?(can you|could you|would you|please|i want you to|i need you to)\s+",
    re.IGNORECASE,
)
FILLER_SUFFIX = re.compile(
    r"\s+(for me|right now|right away|please|on a new tab|in a new tab|asap)$",
    re.IGNORECASE,
)

print(f"Loading Llama 3.2 1B on {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(CKPT)
_base     = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
model     = PeftModel.from_pretrained(_base, CKPT).to(DEVICE)
model.eval()
print("Model ready.")

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>LLM Assistant — Test Lab</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --bg: #0a0a0a; --surface: #141414; --surface2: #1e1e1e;
      --border: #2a2a2a; --blue: #2f6df5; --green: #22c55e;
      --yellow: #eab308; --red: #ef4444; --purple: #a855f7;
      --cyan: #06b6d4; --text: #e0e0e0; --muted: #555;
    }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
           background: var(--bg); color: var(--text); height: 100vh;
           display: flex; flex-direction: column; overflow: hidden; }

    /* ── Header ── */
    header { display: flex; align-items: center; justify-content: space-between;
             padding: 12px 24px; border-bottom: 1px solid var(--border);
             background: var(--surface); flex-shrink: 0; }
    header h1 { font-size: 1rem; font-weight: 700; color: #fff; }
    header span { font-size: 0.72rem; color: var(--muted); margin-left: 10px; }
    .header-actions { display: flex; gap: 8px; }
    .btn { padding: 7px 14px; border-radius: 8px; font-size: 0.8rem; font-weight: 600;
           cursor: pointer; border: none; transition: opacity .15s; }
    .btn:hover { opacity: .85; }
    .btn-primary { background: var(--blue); color: #fff; }
    .btn-ghost   { background: var(--surface2); color: var(--text); border: 1px solid var(--border); }
    .btn:disabled { opacity: .4; cursor: default; }

    /* ── Layout ── */
    .layout { display: grid; grid-template-columns: 1fr 360px 280px;
              flex: 1; overflow: hidden; gap: 0; }

    /* ── Chat panel ── */
    .chat-panel { display: flex; flex-direction: column; border-right: 1px solid var(--border); }
    .panel-title { font-size: 0.72rem; font-weight: 700; letter-spacing: .08em;
                   color: var(--muted); padding: 10px 16px; border-bottom: 1px solid var(--border);
                   text-transform: uppercase; }
    #chat { flex: 1; overflow-y: auto; padding: 16px; display: flex;
            flex-direction: column; gap: 10px; }
    .bubble { max-width: 80%; padding: 9px 13px; border-radius: 16px;
              font-size: 0.875rem; line-height: 1.45; word-break: break-word; }
    .user { align-self: flex-end; background: var(--blue); color: #fff;
            border-bottom-right-radius: 4px; }
    .bot  { align-self: flex-start; background: var(--surface2); color: var(--text);
            border-bottom-left-radius: 4px; border: 1px solid var(--border); }
    .thinking { align-self: flex-start; color: var(--muted); font-size: 0.8rem; }
    .input-row { display: flex; gap: 8px; padding: 12px 16px;
                 border-top: 1px solid var(--border); }
    #inp { flex: 1; background: var(--surface2); border: 1px solid var(--border);
           border-radius: 10px; color: var(--text); font-size: 0.875rem;
           padding: 10px 14px; outline: none; }
    #inp:focus { border-color: var(--blue); }
    #inp::placeholder { color: var(--muted); }
    #send { background: var(--blue); border: none; border-radius: 10px; color: #fff;
            font-size: 0.875rem; font-weight: 600; padding: 10px 18px; cursor: pointer; }
    #send:disabled { opacity: .4; cursor: default; }

    /* ── Phone simulator ── */
    .phone-panel { border-right: 1px solid var(--border); display: flex;
                   flex-direction: column; overflow: hidden; }
    .phone-wrap { flex: 1; display: flex; align-items: center; justify-content: center;
                  padding: 20px; overflow-y: auto; }
    .phone { width: 200px; background: #111; border-radius: 28px; padding: 16px 12px;
             border: 2px solid #333; box-shadow: 0 0 40px rgba(0,0,0,.6);
             min-height: 360px; display: flex; flex-direction: column; gap: 8px; }
    .phone-status { display: flex; justify-content: space-between; font-size: 0.6rem;
                    color: #888; padding: 0 4px; margin-bottom: 4px; }
    .phone-screen { flex: 1; background: #0d0d0d; border-radius: 16px;
                    padding: 12px; min-height: 280px; display: flex;
                    flex-direction: column; gap: 8px; }
    .phone-idle { color: var(--muted); font-size: 0.7rem; text-align: center;
                  margin: auto; }
    .phone-event { border-radius: 10px; padding: 10px; font-size: 0.72rem;
                   line-height: 1.4; animation: slide-in .3s ease; }
    @keyframes slide-in { from { opacity:0; transform: translateY(8px); }
                           to   { opacity:1; transform: translateY(0); } }
    .ev-alarm   { background: rgba(234,179,8,.12);  border: 1px solid rgba(234,179,8,.3); }
    .ev-timer   { background: rgba(6,182,212,.12);  border: 1px solid rgba(6,182,212,.3); }
    .ev-sms     { background: rgba(34,197,94,.12);  border: 1px solid rgba(34,197,94,.3); }
    .ev-email   { background: rgba(168,85,247,.12); border: 1px solid rgba(168,85,247,.3); }
    .ev-app     { background: rgba(47,109,245,.12); border: 1px solid rgba(47,109,245,.3); }
    .ev-call    { background: rgba(34,197,94,.12);  border: 1px solid rgba(34,197,94,.3); }
    .ev-search  { background: rgba(6,182,212,.12);  border: 1px solid rgba(6,182,212,.3); }
    .ev-nav     { background: rgba(234,179,8,.12);  border: 1px solid rgba(234,179,8,.3); }
    .ev-vol     { background: rgba(168,85,247,.12); border: 1px solid rgba(168,85,247,.3); }
    .ev-flash   { background: rgba(234,179,8,.12);  border: 1px solid rgba(234,179,8,.3); }
    .ev-bright  { background: rgba(234,179,8,.12);  border: 1px solid rgba(234,179,8,.3); }
    .ev-dnd     { background: rgba(239,68,68,.12);  border: 1px solid rgba(239,68,68,.3); }
    .ev-reminder{ background: rgba(168,85,247,.12); border: 1px solid rgba(168,85,247,.3); }
    .ev-note    { background: rgba(34,197,94,.12);  border: 1px solid rgba(34,197,94,.3); }
    .ev-reply   { background: rgba(47,109,245,.12); border: 1px solid rgba(47,109,245,.3); }
    .ev-icon { font-size: 1.1rem; margin-bottom: 3px; }
    .ev-label { font-weight: 700; font-size: 0.65rem; text-transform: uppercase;
                letter-spacing: .06em; margin-bottom: 2px; }
    .ev-body  { color: #ccc; }

    /* ── Log panel ── */
    .log-panel { display: flex; flex-direction: column; overflow: hidden; }
    #log { flex: 1; overflow-y: auto; padding: 10px; display: flex;
           flex-direction: column; gap: 6px; }
    .log-entry { background: var(--surface2); border: 1px solid var(--border);
                 border-radius: 8px; padding: 8px 10px; font-size: 0.72rem; }
    .log-entry .le-time  { color: var(--muted); margin-bottom: 2px; }
    .log-entry .le-input { color: var(--text); margin-bottom: 3px; }
    .log-entry .le-action { font-weight: 700; }
    .log-pass { border-left: 3px solid var(--green); }
    .log-fail { border-left: 3px solid var(--red); }
    .log-info { border-left: 3px solid var(--blue); }
    #test-summary { padding: 10px; border-top: 1px solid var(--border);
                    font-size: 0.75rem; color: var(--muted); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>LLM Assistant — Test Lab</h1>
      <span>Llama 3.2 1B · LoRA fine-tuned · running on MPS</span>
    </div>
    <div class="header-actions">
      <button class="btn btn-ghost" onclick="clearAll()">Clear</button>
      <button class="btn btn-primary" id="testBtn" onclick="runTestSuite()">▶ Run Test Suite</button>
    </div>
  </header>

  <div class="layout">
    <!-- Chat -->
    <div class="chat-panel">
      <div class="panel-title">Chat</div>
      <div id="chat"></div>
      <div class="input-row">
        <input id="inp" type="text" placeholder='Try "call mom" or "open Instagram"' autocomplete="off"/>
        <button id="send" onclick="send()">Send</button>
      </div>
    </div>

    <!-- Phone simulator -->
    <div class="phone-panel">
      <div class="panel-title">Phone Simulator</div>
      <div class="phone-wrap">
        <div class="phone">
          <div class="phone-status">
            <span>9:41</span><span>●●● WiFi</span>
          </div>
          <div class="phone-screen" id="phoneScreen">
            <div class="phone-idle" id="phoneIdle">Waiting for command…</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Action log -->
    <div class="log-panel">
      <div class="panel-title">Action Log</div>
      <div id="log"></div>
      <div id="test-summary"></div>
    </div>
  </div>

  <script>
    const chat   = document.getElementById('chat');
    const inp    = document.getElementById('inp');
    const sendBtn = document.getElementById('send');
    const screen = document.getElementById('phoneScreen');
    const log    = document.getElementById('log');
    const summary = document.getElementById('test-summary');

    inp.addEventListener('keydown', e => { if (e.key === 'Enter') send(); });

    function now() {
      return new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit', second:'2-digit'});
    }

    function addBubble(text, cls) {
      const d = document.createElement('div');
      d.className = 'bubble ' + cls;
      d.textContent = text;
      chat.appendChild(d);
      chat.scrollTop = chat.scrollHeight;
      return d;
    }

    function phoneEvent(evClass, icon, label, body) {
      document.getElementById('phoneIdle')?.remove();
      const d = document.createElement('div');
      d.className = `phone-event ${evClass}`;
      d.innerHTML = `<div class="ev-icon">${icon}</div>
                     <div class="ev-label">${label}</div>
                     <div class="ev-body">${body}</div>`;
      screen.appendChild(d);
      screen.scrollTop = screen.scrollHeight;
    }

    function addLog(input, action, payload, pass) {
      const d = document.createElement('div');
      d.className = `log-entry ${pass === null ? 'log-info' : pass ? 'log-pass' : 'log-fail'}`;
      d.innerHTML = `<div class="le-time">${now()}</div>
                     <div class="le-input">"${input}"</div>
                     <div class="le-action" style="color:${pass===false?'#ef4444':'#22c55e'}">${action}</div>`;
      log.appendChild(d);
      log.scrollTop = log.scrollHeight;
    }

    function renderPhoneAction(action, payload, replyText) {
      const p = payload || {};
      switch (action) {
        case 'SET_ALARM':
          phoneEvent('ev-alarm', '⏰', 'Alarm Set',
            `${String(p.hour).padStart(2,'0')}:${String(p.minute||0).padStart(2,'0')} — ${p.label||'alarm'}`);
          return `Alarm set for ${p.hour}:${String(p.minute||0).padStart(2,'0')}`;
        case 'SET_TIMER':
          const m = Math.floor((p.seconds||0)/60), s = (p.seconds||0)%60;
          phoneEvent('ev-timer', '⏱', 'Timer Started', `${m}m ${s}s`);
          return `Timer started: ${m}m ${s}s`;
        case 'SEND_SMS':
          phoneEvent('ev-sms', '💬', `SMS → ${p.contact}`, `"${p.message}"`);
          return `Message sent to ${p.contact}`;
        case 'SEND_EMAIL':
          phoneEvent('ev-email', '📧', `Email → ${p.contact}`, `"${p.message}"`);
          return `Email sent to ${p.contact}`;
        case 'OPEN_APP':
          phoneEvent('ev-app', '📱', `Opening ${p.app}`, 'Launching app…');
          return `Opening ${p.app}`;
        case 'MAKE_CALL':
          phoneEvent('ev-call', '📞', `Calling ${p.contact}`, 'Dialling…');
          return `Calling ${p.contact}…`;
        case 'SEARCH_WEB':
          phoneEvent('ev-search', '🔍', 'Web Search', `"${p.query}"`);
          return `Searching for "${p.query}"`;
        case 'GET_DIRECTIONS':
          phoneEvent('ev-nav', '🗺️', 'Navigation', `To: ${p.destination}`);
          return `Navigating to ${p.destination}`;
        case 'SET_VOLUME':
          phoneEvent('ev-vol', '🔊', 'Volume', p.direction === 'up' ? 'Turned up' : p.direction === 'mute' ? 'Muted' : 'Turned down');
          return `Volume ${p.direction}`;
        case 'TOGGLE_FLASHLIGHT':
          phoneEvent('ev-flash', '🔦', 'Flashlight', p.state === 'on' ? 'Turned ON' : 'Turned OFF');
          return `Flashlight ${p.state}`;
        case 'SET_BRIGHTNESS':
          phoneEvent('ev-bright', '☀️', 'Brightness', p.direction === 'up' ? 'Increased' : 'Decreased');
          return `Brightness ${p.direction}`;
        case 'TOGGLE_DND':
          phoneEvent('ev-dnd', '🔕', 'Do Not Disturb', p.state === 'on' ? 'Enabled' : 'Disabled');
          return `DND ${p.state}`;
        case 'SET_REMINDER':
          phoneEvent('ev-reminder', '🔔', 'Reminder Set',
            `${p.message} at ${String(p.hour).padStart(2,'0')}:${String(p.minute||0).padStart(2,'0')}`);
          return `Reminder: ${p.message}`;
        case 'TAKE_NOTE':
          phoneEvent('ev-note', '📝', 'Note Saved', `"${p.text}"`);
          return `Note: "${p.text}"`;
        default:
          phoneEvent('ev-reply', '🤖', 'Reply', replyText || '—');
          return replyText || '—';
      }
    }

    async function send(msgOverride) {
      const msg = (msgOverride || inp.value).trim();
      if (!msg) return;
      inp.value = '';
      sendBtn.disabled = true;

      addBubble(msg, 'user');
      const thinking = addBubble('thinking…', 'thinking');

      try {
        const res  = await fetch('/chat', { method:'POST',
          headers:{'Content-Type':'application/json'}, body:JSON.stringify({message:msg}) });
        const data = await res.json();
        thinking.remove();

        const botReply = renderPhoneAction(data.action, data.payload, data.text);
        addBubble(botReply, 'bot');
        addLog(msg, data.action, data.payload, null);
      } catch(e) {
        thinking.remove();
        addBubble('Error — check server', 'bot');
      }
      sendBtn.disabled = false;
      inp.focus();
    }

    const TEST_CASES = [
      { input: 'open YouTube',                        expected: 'OPEN_APP' },
      { input: 'can you open Instagram on a new tab', expected: 'OPEN_APP' },
      { input: 'call mom',                            expected: 'MAKE_CALL' },
      { input: 'set an alarm for 7am',                expected: 'SET_ALARM' },
      { input: 'navigate to the airport',             expected: 'GET_DIRECTIONS' },
      { input: 'flashlight on',                       expected: 'TOGGLE_FLASHLIGHT' },
      { input: 'search for best pizza near me',       expected: 'SEARCH_WEB' },
      { input: 'turn up the volume',                  expected: 'SET_VOLUME' },
      { input: 'remind me to take medicine at 8pm',   expected: 'SET_REMINDER' },
      { input: 'what is 2 + 2',                       expected: 'REPLY' },
    ];

    async function runTestSuite() {
      const btn = document.getElementById('testBtn');
      btn.disabled = true;
      btn.textContent = 'Running…';
      summary.textContent = '';
      log.innerHTML = '';

      let passed = 0;
      for (const tc of TEST_CASES) {
        addBubble(tc.input, 'user');
        const thinking = addBubble('thinking…', 'thinking');
        const res  = await fetch('/chat', { method:'POST',
          headers:{'Content-Type':'application/json'}, body:JSON.stringify({message:tc.input}) });
        const data = await res.json();
        thinking.remove();
        const ok = data.action === tc.expected;
        if (ok) passed++;
        const botReply = renderPhoneAction(data.action, data.payload, data.text);
        addBubble((ok ? '✅ ' : '❌ ') + botReply, 'bot');
        addLog(tc.input, data.action, data.payload, ok);
        await new Promise(r => setTimeout(r, 300));
      }

      summary.innerHTML = `<strong>${passed}/${TEST_CASES.length}</strong> passed`;
      summary.style.color = passed === TEST_CASES.length ? '#22c55e' : '#eab308';
      btn.disabled = false;
      btn.textContent = '▶ Run Test Suite';
    }

    function clearAll() {
      chat.innerHTML = '';
      log.innerHTML  = '';
      screen.innerHTML = '<div class="phone-idle" id="phoneIdle">Waiting for command…</div>';
      summary.textContent = '';
    }

    addBubble("Hey! I'm your phone assistant. Type a command or click 'Run Test Suite' to test all actions.", 'bot');
  </script>
</body>
</html>
"""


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
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def parse_response(raw):
    try:
        start = raw.index("{")
        payload = json.loads(raw[start:])
        action  = payload.pop("action", "REPLY")
        if action == "REPLY":
            return {"action": "REPLY", "text": payload.get("text", raw)}
        return {"action": action, "payload": payload}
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
    print("Starting at http://localhost:5000")
    app.run(debug=False, port=5000)
