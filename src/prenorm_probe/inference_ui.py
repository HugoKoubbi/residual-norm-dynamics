"""A small local web page for ``prenorm-inference --ui``: choose a model, type a prompt, read the continuation as it
is generated.

Served with the standard library on 127.0.0.1 only (nothing is reachable from another computer); the model runs in
this process, one at a time. Endpoints: GET / (the page), GET /api/state, POST /api/load, /api/generate (the text,
streamed, then NUL and a JSON summary) and /api/stop.
"""

from __future__ import annotations

import gc
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .inference import (available_memory, load, memory_need, parameter_estimate, pick_dtype, read_models,
                        sampling_kwargs, snapshot_for)


class Session:
    """The model currently loaded and what the page needs to know. One load or generation at a time."""

    def __init__(self, device, dtype: str, download: bool):
        self.device, self.dtype, self.download = device, dtype, download
        self.models = read_models()
        self.snapshots = {mid: snapshot_for(e) for mid, e in self.models.items()}
        self.model = self.tokenizer = self.model_id = None
        self.busy = threading.Lock()
        self.stop = threading.Event()

    def state(self) -> dict:
        free = available_memory(self.device)
        rows = []
        for mid, snap in self.snapshots.items():
            n = parameter_estimate(snap) if snap else None
            rows.append({"id": mid, "here": snap is not None, "params_b": n and round(n / 1e9, 2),
                         "gb": snap and round(memory_need(snap, self.dtype) / 1e9, 1)})
        return {"device": self.device.type, "dtype": self.dtype, "loaded": self.model_id,
                "free_gb": free and round(free / 1e9, 1), "models": rows}

    def release(self) -> None:
        from .device import empty_cache

        self.model = self.tokenizer = self.model_id = None
        gc.collect()
        empty_cache(self.device.type)

    def load(self, model_id: str, force: bool = False) -> dict:
        if model_id not in self.models:
            return {"ok": False, "error": f"Unknown model {model_id!r}."}
        if model_id == self.model_id:
            return {"ok": True, "seconds": 0}
        snap = self.snapshots[model_id] or snapshot_for(self.models[model_id], self.download)
        if snap is None:
            return {"ok": False, "error": f"{model_id} is not on this computer (start with --download to fetch it)."}
        self.release()                                    # the previous model's memory counts as free again
        need, free = memory_need(snap, self.dtype), available_memory(self.device)
        if free is not None and need > 0.8 * free and not force:
            return {"ok": False, "too_large": True,
                    "error": f"{model_id} needs about {need / 1e9:.1f} GB and {free / 1e9:.1f} GB are free. Close "
                             "other applications or choose a smaller model."}
        t0 = time.perf_counter()
        self.model, self.tokenizer = load(model_id, snap, self.device, self.dtype)
        self.model_id = model_id
        return {"ok": True, "seconds": round(time.perf_counter() - t0, 1)}

    def generate(self, req: dict, write) -> None:
        """Stream the continuation of req["prompt"] through `write`, then NUL and a JSON summary."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        stop = self.stop

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), stop.is_set(), dtype=torch.bool, device=input_ids.device)

        ids = self.tokenizer(req["prompt"], return_tensors="pt").to(self.device)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = sampling_kwargs(self.tokenizer, int(req.get("max_new_tokens", 120)),
                                 float(req.get("temperature", 0.7)), float(req.get("top_p", 0.95)),
                                 int(req.get("top_k", 50)), float(req.get("repetition_penalty", 1.1)))
        kwargs |= {"streamer": streamer, "stopping_criteria": StoppingCriteriaList([Stop()])}
        if req.get("seed") not in (None, ""):
            torch.manual_seed(int(req["seed"]))
        stop.clear()
        result: dict = {}

        def run():
            try:
                with torch.no_grad():
                    out = self.model.generate(**ids, **kwargs)
                result["tokens"] = int(out.shape[1] - ids["input_ids"].shape[1])
            except Exception as exc:                     # reported to the page instead of hanging the stream
                result["error"] = f"{type(exc).__name__}: {exc}"
                streamer.end()

        t0 = time.perf_counter()
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            for piece in streamer:
                write(piece)
        except (BrokenPipeError, ConnectionResetError):   # the page was closed or reloaded
            stop.set()
        thread.join()
        dt = time.perf_counter() - t0
        result |= {"seconds": round(dt, 1), "stopped": stop.is_set()}
        if "tokens" in result:
            result["tokens_per_s"] = round(result["tokens"] / dt, 1) if dt > 0 else None
        write("\x00" + json.dumps(result))


def make_handler(session: Session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):                    # keep the terminal quiet
            pass

        def _json(self, obj, code: int = 200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/state":
                self._json(session.state())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/api/stop":
                session.stop.set()
                return self._json({"ok": True})
            req = self._body()
            if not session.busy.acquire(blocking=False):
                return self._json({"ok": False, "error": "Busy: wait for the current load or generation."}, 409)
            try:
                if self.path == "/api/load":
                    try:
                        self._json(session.load(req.get("model", ""), bool(req.get("force"))))
                    except Exception as exc:
                        session.release()
                        self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                elif self.path == "/api/generate":
                    if session.model is None:
                        return self._json({"ok": False, "error": "Load a model first."}, 400)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    def write(text: str):
                        self.wfile.write(text.encode())
                        self.wfile.flush()

                    session.generate(req, write)
                else:
                    self.send_error(404)
            finally:
                session.busy.release()

    return Handler


def serve(device, dtype: str, port: int, open_browser: bool = True, download: bool = False,
          preload: str | None = None) -> None:
    session = Session(device, pick_dtype(dtype, device), download)
    if preload:
        print(f"Loading {preload} ...", flush=True)
        r = session.load(preload)
        print(f"Loaded in {r['seconds']} s." if r["ok"] else r["error"], flush=True)
    server = None
    for p in range(port, port + 20):                     # the next free port if this one is taken
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), make_handler(session))
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit(f"No free port between {port} and {port + 19}.")
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Inference page: {url}  ({device.type}, {session.dtype}; Ctrl-C here to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local inference</title>
<style>
:root {
  --bg: #f7f6f3; --surface: #ffffff; --ink: #1f1e1c; --ink-2: #5f5d58; --muted: #8b8984; --line: #e3e1dc;
  --accent: #2b6cb0; --accent-ink: #ffffff; --prompt: #8b8984; --warn-bg: #fff4e5; --warn-ink: #8a4b00;
  --err-bg: #fdecec; --err-ink: #9b1c1c;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #161615; --surface: #201f1e; --ink: #ecebe8; --ink-2: #b9b7b2; --muted: #8d8b86; --line: #34332f;
    --accent: #6ea8e8; --accent-ink: #10151b; --prompt: #8d8b86; --warn-bg: #3a2a12; --warn-ink: #f2c27b;
    --err-bg: #3b1717; --err-ink: #f5a3a3;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI",
  Roboto, sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 2px; }
.sub { color: var(--ink-2); margin: 0 0 20px; }
section { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 16px;
  margin-bottom: 14px; }
h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: var(--ink-2); margin: 0 0 10px; }
.row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
select, input, textarea, button { font: inherit; color: var(--ink); }
select, input[type=number], textarea { background: var(--bg); border: 1px solid var(--line); border-radius: 7px;
  padding: 7px 9px; }
select { flex: 1 1 320px; min-width: 0; }
textarea { width: 100%; min-height: 96px; resize: vertical; }
button { border: 1px solid var(--line); background: var(--surface); border-radius: 7px; padding: 7px 14px;
  cursor: pointer; }
button.primary { background: var(--accent); border-color: var(--accent); color: var(--accent-ink); font-weight: 600; }
button:disabled { opacity: .45; cursor: default; }
.status { color: var(--ink-2); font-size: 13.5px; margin-top: 8px; min-height: 1.5em; }
.settings { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px; margin-top: 12px; }
.settings label { display: flex; flex-direction: column; font-size: 13px; color: var(--ink-2); gap: 4px; }
.check { display: flex; gap: 8px; align-items: flex-start; margin-top: 10px; font-size: 14px; }
.check small { color: var(--ink-2); display: block; }
.chips { display: flex; gap: 6px; flex-wrap: wrap; margin: 8px 0 0; }
.chips button { font-size: 13px; padding: 3px 10px; border-radius: 999px; color: var(--ink-2); }
.hint { background: var(--warn-bg); color: var(--warn-ink); border-radius: 7px; padding: 7px 10px; font-size: 13.5px;
  margin-top: 10px; }
.error { background: var(--err-bg); color: var(--err-ink); border-radius: 7px; padding: 7px 10px; font-size: 13.5px;
  margin-top: 8px; }
#out { white-space: pre-wrap; word-wrap: break-word; min-height: 3em; font-size: 15.5px; }
#out .p { color: var(--prompt); }
.stats { color: var(--muted); font-size: 13px; margin-top: 10px; }
details { margin-top: 10px; color: var(--ink-2); font-size: 13.5px; }
[hidden] { display: none !important; }
</style>
</head>
<body>
<main>
  <h1>Local inference</h1>
  <p class="sub" id="sub">The checkpoints of models.lock.json, run on this computer.</p>

  <section>
    <h2>Model</h2>
    <div class="row">
      <select id="model" aria-label="Model"></select>
      <button id="load">Load</button>
    </div>
    <div class="status" id="mstatus"></div>
    <div class="error" id="merror" hidden></div>
  </section>

  <section>
    <h2>Prompt</h2>
    <textarea id="prompt" placeholder="The beginning of a text, e.g. “The capital of France is”"></textarea>
    <div class="chips" id="chips"></div>
    <label class="check"><input type="checkbox" id="qa">
      <span>Question → answer<small>Sends your text as “Question: … Answer:”, so the model writes an answer
      instead of continuing your question.</small></span></label>
    <div class="hint" id="qhint" hidden>Your text is a question. These are base models: they continue text rather
      than reply. Tick “Question → answer” to get an answer.</div>
    <div class="settings">
      <label>New tokens (length of the answer)<input type="number" id="max_new_tokens" value="120" min="1" max="2000"></label>
      <label>Temperature (0 = always the likeliest word)<input type="number" id="temperature" value="0.7" min="0" max="2" step="0.1"></label>
      <label>Seed (optional, same seed = same text)<input type="number" id="seed" placeholder="random"></label>
    </div>
    <details><summary>More settings</summary>
      <div class="settings">
        <label>Top-p<input type="number" id="top_p" value="0.95" min="0.05" max="1" step="0.05"></label>
        <label>Top-k<input type="number" id="top_k" value="50" min="1" max="1000"></label>
        <label>Repetition penalty<input type="number" id="repetition_penalty" value="1.1" min="1" max="2" step="0.05"></label>
      </div>
    </details>
    <div class="row" style="margin-top:14px">
      <button class="primary" id="go">Generate</button>
      <button id="stop" disabled>Stop</button>
    </div>
    <div class="error" id="gerror" hidden></div>
  </section>

  <section>
    <h2>Output</h2>
    <div id="out"><span class="p" id="outp"></span><span id="outg"></span></div>
    <div class="stats" id="stats">Your prompt (grey) and the model's continuation will appear here.</div>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
const EXAMPLES = ["The capital of France is", "Once upon a time, in a small village,", "def fibonacci(n):",
                  "The theory of general relativity states that"];
let state = null, busy = false, generating = false;

function setBusy(b, gen = false) {
  busy = b; generating = gen;
  $("load").disabled = b; $("go").disabled = b; $("model").disabled = b; $("stop").disabled = !gen;
}
function showError(id, msg) { $(id).textContent = msg || ""; $(id).hidden = !msg; }
function label(m) {
  const name = m.id.split("/").pop();
  return m.here ? `${name} — ${m.params_b}B parameters, about ${m.gb} GB` : `${name} — not on this computer`;
}
function describe() {
  if (!state) return;
  const free = state.free_gb == null ? "" : ` · ${state.free_gb} GB of memory free`;
  $("sub").textContent = `The checkpoints of models.lock.json, run on this computer (${state.device}, ${state.dtype}${free}).`;
  $("mstatus").textContent = state.loaded ? `Loaded: ${state.loaded}` : "No model loaded yet: choose one and press Load.";
}
async function refresh() {
  state = await (await fetch("/api/state")).json();
  const sel = $("model"), keep = sel.value || state.loaded;
  sel.innerHTML = "";
  for (const m of state.models) {
    const o = document.createElement("option");
    o.value = m.id; o.textContent = label(m); o.disabled = !m.here; sel.appendChild(o);
  }
  if (keep) sel.value = keep;
  else { const first = state.models.find(m => m.here); if (first) sel.value = first.id; }
  describe();
}
async function load(force = false) {
  showError("merror", "");
  setBusy(true);
  $("mstatus").textContent = `Loading ${$("model").value} …`;
  try {
    const r = await (await fetch("/api/load", {method: "POST", body: JSON.stringify({model: $("model").value, force})})).json();
    if (!r.ok) {
      showError("merror", r.error);
      if (r.too_large) {
        const b = document.createElement("button"); b.textContent = "Load anyway"; b.style.marginLeft = "8px";
        b.onclick = () => load(true); $("merror").appendChild(b);
      }
    }
  } catch (e) { showError("merror", String(e)); }
  setBusy(false);
  await refresh();
  if (state.loaded && state.loaded === $("model").value) $("mstatus").textContent = `Loaded: ${state.loaded}`;
}
function settings() {
  const v = id => $(id).value;
  return {max_new_tokens: +v("max_new_tokens"), temperature: +v("temperature"), top_p: +v("top_p"),
          top_k: +v("top_k"), repetition_penalty: +v("repetition_penalty"), seed: v("seed")};
}
async function generate() {
  showError("gerror", "");
  const text = $("prompt").value;
  if (!text.trim()) { showError("gerror", "Type a prompt first."); return; }
  if (state.loaded !== $("model").value) { await load(); if (state.loaded !== $("model").value) return; }
  const prompt = $("qa").checked ? `Question: ${text.trim()}\nAnswer:` : text;
  $("outp").textContent = prompt; $("outg").textContent = ""; $("stats").textContent = "Generating …";
  setBusy(true, true);
  try {
    const r = await fetch("/api/generate", {method: "POST", body: JSON.stringify({prompt, ...settings()})});
    if (!r.ok) { const j = await r.json(); showError("gerror", j.error); }
    else {
      const reader = r.body.getReader(), dec = new TextDecoder();
      let all = "";
      for (;;) {
        const {value, done} = await reader.read();
        if (done) break;
        all += dec.decode(value, {stream: true});
        const cut = all.indexOf("\u0000");
        $("outg").textContent = cut < 0 ? all : all.slice(0, cut);
      }
      const cut = all.indexOf("\u0000");
      const s = cut < 0 ? {} : JSON.parse(all.slice(cut + 1));
      if (s.error) showError("gerror", s.error);
      $("stats").textContent = s.tokens == null ? (s.stopped ? "Stopped." : "") :
        `${s.tokens} tokens in ${s.seconds} s (${s.tokens_per_s} tokens/s)${s.stopped ? " — stopped" : ""}`;
    }
  } catch (e) { showError("gerror", String(e)); $("stats").textContent = ""; }
  setBusy(false);
}
for (const ex of EXAMPLES) {
  const b = document.createElement("button"); b.textContent = ex;
  b.onclick = () => { $("prompt").value = ex; $("qa").checked = false; hint(); };
  $("chips").appendChild(b);
}
function hint() { $("qhint").hidden = $("qa").checked || !$("prompt").value.trim().endsWith("?"); }
$("prompt").addEventListener("input", hint);
$("qa").addEventListener("change", hint);
$("prompt").addEventListener("keydown", e => { if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !busy) generate(); });
$("load").onclick = () => load();
$("go").onclick = generate;
$("stop").onclick = () => fetch("/api/stop", {method: "POST"});
refresh();
</script>
</body>
</html>
"""
