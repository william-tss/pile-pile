"""Local web interface for scripts/play_mac.py: generate, tokens, and loss in a browser.

Exploration tool only. It is NOT an official evaluation and does not replace
scripts/evaluate_loss.py (frozen validation protocol) or scripts/evaluate.py
(benchmarks).

The server listens on 127.0.0.1 only, loads the checkpoint once, and handles one
request at a time. Successful runs are appended to notes/play_log.jsonl unless
"Don't save to log" is ticked in the page.

The page has a model menu: it lists the project checkpoints in MODELS that exist on
this machine (plus --checkpoint if it is not one of them) and swaps the loaded model
without restarting. Only one model is in memory at a time.

Examples:
  .venv/bin/python scripts/play_mac_ui.py
  .venv/bin/python scripts/play_mac_ui.py --port 8000 --dtype fp16
Then open http://127.0.0.1:7860/ in a browser.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import sys
import time
import types

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import play_mac  # noqa: E402

HOST = "127.0.0.1"
MAX_BODY_BYTES = 50 * 1024 * 1024
MAX_TOP_K = 32768
TRACE_MAX_CANDIDATES = 200  # rows per step; top-k 0 with top-p 1 would otherwise keep 32,768
TRACE_DROPPED_ROWS = 10  # removed-by-filter rows shown per step, for context
MAX_SEED = 2**63 - 1  # torch.Generator.manual_seed rejects larger values
# Models offered in the page's menu: (name, checkpoint path relative to the project).
# Only files that exist are listed; the browser can pick a name, never a path.
MODELS = [
    ("R0 (50B, start)", "baselines/50b/final_l3_mix.pt"),
    ("R1", "runs/r1/final.pt"),
    ("R1+replay", "runs/r2/final.pt"),
    ("T", "runs/t/final.pt"),
    ("T+replay", "runs/t_replay/final.pt"),
]
RUN_DEFAULTS = {"prompt": None, "max_new_tokens": 50, "temperature": 0.8, "top_k": 20,
                "top_p": 0.95, "seed": 1337, "text": None, "file": None,
                "show": 60, "show_all": False}


class BadRequest(Exception):
    pass


def _text(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str):
        raise BadRequest(f"'{key}' must be a string")
    return value


def _number(body: dict, key: str, default, kind):
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadRequest(f"'{key}' must be a number")
    if kind is int:
        if not float(value).is_integer():
            raise BadRequest(f"'{key}' must be an integer")
        return int(value)
    if not math.isfinite(value):
        raise BadRequest(f"'{key}' must be a finite number")
    return float(value)


def _flag(body: dict, key: str) -> bool:
    value = body.get(key, False)
    if not isinstance(value, bool):
        raise BadRequest(f"'{key}' must be true or false")
    return value


class App:
    def __init__(self, args):
        self.device = play_mac.pick_device(args.device)
        self.dtype_name = args.dtype
        self.models = available_models(args.checkpoint)
        self.common = {"checkpoint": args.checkpoint, "device": args.device,
                       "dtype": args.dtype, "no_log": False}
        self.tokenizer, _ = play_mac.load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
        self.model = None
        start = next(name for name, path in self.models.items()
                     if path.resolve() == Path(args.checkpoint).resolve())
        self.load(start)

    def load(self, name: str):
        """Load one model of the menu, replacing the current one."""
        path = self.models[name]
        dtype = torch.float16 if self.dtype_name == "fp16" else torch.float32
        self.model = None  # free the old weights before loading the new ones
        if self.device.type == "mps":
            torch.mps.empty_cache()
        load_start = time.perf_counter()
        self.model, self.cfg, self.info = play_mac.load_model(path, self.device, dtype)
        self.load_seconds = round(time.perf_counter() - load_start, 2)
        self.model_name = name
        self.common["checkpoint"] = path
        print(f"[loaded {name}: {self.info['checkpoint']} step={self.info['step']} on {self.device} "
              f"{self.dtype_name} in {self.load_seconds:.1f}s]", file=sys.stderr)

    def handle_model(self, body: dict) -> dict:
        name = _text(body, "model")
        if name not in self.models:
            raise BadRequest(f"Unknown model '{name}'")
        if name != self.model_name:
            self.load(name)
        return self.info_payload()

    def make_args(self, **fields):
        return types.SimpleNamespace(**{**self.common, **RUN_DEFAULTS, **fields})

    def info_payload(self) -> dict:
        payload = {"model": self.model_name, "models": list(self.models),
                   "checkpoint": self.info["checkpoint"], "step": self.info["step"],
                   "device": str(self.device), "dtype": self.dtype_name,
                   "max_seq_len": self.cfg.max_seq_len,
                   "log_path": str(play_mac.LOG_PATH.relative_to(ROOT))}
        if "training_tokens" in self.info:
            payload["training_tokens"] = self.info["training_tokens"]
        return payload

    def finish(self, mode, source, params, result, seconds, body) -> dict:
        if not _flag(body, "no_log"):
            entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode}
            if mode != "tokens":
                entry.update(model={"name": self.model_name, **self.info}, device=str(self.device), dtype=self.dtype_name,
                             load_seconds=self.load_seconds)
            entry.update(input=source, params=params, output=result, seconds=round(seconds, 3),
                         torch_version=torch.__version__, source="ui")
            play_mac.append_log(entry)
        return {"mode": mode, "input": source, "params": params, "output": result,
                "seconds": round(seconds, 3)}

    def generation_args(self, body: dict):
        prompt = _text(body, "prompt")
        max_new_tokens = _number(body, "max_new_tokens", 50, int)
        temperature = _number(body, "temperature", 0.8, float)
        top_k = _number(body, "top_k", 20, int)
        top_p = _number(body, "top_p", 0.95, float)
        seed = _number(body, "seed", 1337, int)
        if max_new_tokens < 1:
            raise BadRequest("max_new_tokens must be >= 1")
        if temperature < 0:
            raise BadRequest("temperature must be >= 0")
        if not 0 < top_p <= 1:
            raise BadRequest("top_p must be in (0, 1]")
        if not 0 <= top_k <= MAX_TOP_K:
            raise BadRequest(f"top_k must be in [0, {MAX_TOP_K}]")
        if not 0 <= seed <= MAX_SEED:
            raise BadRequest(f"seed must be in [0, {MAX_SEED}]")
        prompt_tokens = 1 + len(self.tokenizer.encode(prompt, add_special_tokens=False).ids)
        if prompt_tokens + max_new_tokens > self.cfg.max_seq_len:
            raise BadRequest(f"Prompt ({prompt_tokens} tokens, including <|bos|>) plus max_new_tokens "
                             f"exceeds the {self.cfg.max_seq_len}-token context")
        return self.make_args(prompt=prompt, max_new_tokens=max_new_tokens, temperature=temperature,
                              top_k=top_k, top_p=top_p, seed=seed)

    def handle_generate(self, body: dict) -> dict:
        args = self.generation_args(body)
        source, params, result, seconds = play_mac.run_generate(args, self.model, self.cfg,
                                                                self.tokenizer, self.device)
        return self.finish("generate", source, params, result, seconds, body)

    def piece(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id], skip_special_tokens=False)

    @torch.inference_mode()
    def next_token_logits(self, ids: list[int]) -> torch.Tensor:
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        hidden = self.model._decoder(x)  # same forward pass as play_mac.run_generate
        return F.linear(hidden[0, -1], self.model.token_embedding.weight)

    @staticmethod
    def kept_order(logits: torch.Tensor, args) -> list[int]:
        """Token ids sample_next can draw from, most likely first.

        Uses the same calls as play_mac.sample_next (topk, else sort; then top-p), so
        ties at the top-k boundary resolve to the same tokens and the drawn token is
        always in this list.
        """
        if args.temperature == 0:
            return [int(logits.argmax())]
        scaled = logits / args.temperature
        if args.top_k:
            values, order = scaled.topk(args.top_k)
        else:
            values, order = scaled.sort(descending=True)
        if args.top_p < 1:
            remove = values.softmax(dim=-1).cumsum(dim=-1) > args.top_p
            remove[1:] = remove[:-1].clone()  # keep the token that crosses the threshold
            remove[0] = False
            order = order[~remove]
        return order.tolist()

    def describe_step(self, logits: torch.Tensor, chosen: int, args) -> dict:
        """Kept tokens (up to TRACE_MAX_CANDIDATES), plus the most likely tokens the filters removed."""
        logits = logits.float().cpu()
        scaled = logits / args.temperature if args.temperature > 0 else logits
        probs = scaled.softmax(dim=-1)
        order = self.kept_order(logits, args)
        kept = set(order)
        candidates = [{"id": i, "text": self.piece(i), "prob": round(float(probs[i]), 6),
                       "kept": True, "rank": rank}
                      for rank, i in enumerate(order[:TRACE_MAX_CANDIDATES], start=1)]
        # Context: the most likely tokens that top-k / top-p removed (up to TRACE_DROPPED_ROWS).
        dropped = 0
        for rank, i in enumerate(probs.topk(min(len(kept) + TRACE_DROPPED_ROWS, probs.numel())).indices.tolist(), start=1):
            if dropped >= TRACE_DROPPED_ROWS:
                break
            if i in kept:
                continue
            candidates.append({"id": i, "text": self.piece(i), "prob": round(float(probs[i]), 6),
                               "kept": False, "rank": rank})
            dropped += 1
        kept_rank = order.index(chosen) + 1 if chosen in kept else None
        return {
            "chosen": {"id": chosen, "text": self.piece(chosen),
                       "prob": round(float(probs[chosen]), 6), "rank": kept_rank,
                       "kept": chosen in kept},
            "kept_count": len(kept),
            "skipped": max(0, len(order) - TRACE_MAX_CANDIDATES),
            "candidates": candidates,
        }

    def handle_trace(self, body: dict) -> dict:
        """Same sampling as run_generate, plus the probabilities behind every step."""
        args = self.generation_args(body)
        bos = self.tokenizer.token_to_id("<|bos|>")
        ids = [bos] + self.tokenizer.encode(args.prompt, add_special_tokens=False).ids
        prompt_tokens = len(ids)
        generator = torch.Generator().manual_seed(args.seed)
        steps: list[dict] = []
        new_ids: list[int] = []
        stopped_on_bos = False
        play_mac.sync(self.device)
        start = time.perf_counter()
        for _ in range(args.max_new_tokens):
            logits = self.next_token_logits(ids)
            token = play_mac.sample_next(logits, args.temperature, args.top_k, args.top_p, generator)
            step = self.describe_step(logits, token, args)
            steps.append(step)
            if token == bos:
                stopped_on_bos = True
                step["stop"] = True
                break
            ids.append(token)
            new_ids.append(token)
        play_mac.sync(self.device)
        seconds = time.perf_counter() - start
        result = {
            "continuation": self.tokenizer.decode(new_ids, skip_special_tokens=False),
            "prompt_tokens": prompt_tokens,
            "new_tokens": len(new_ids),
            "stopped_on_bos": stopped_on_bos,
            "tokens_per_second": round(len(new_ids) / seconds, 2) if seconds > 0 else None,
        }
        params = {"max_new_tokens": args.max_new_tokens, "temperature": args.temperature,
                  "top_k": args.top_k, "top_p": args.top_p, "seed": args.seed}
        response = self.finish("generate", {"prompt": args.prompt}, params, result, seconds, body)
        response["steps"] = steps
        return response

    def handle_tokens(self, body: dict) -> dict:
        args = self.make_args(text=_text(body, "text"), show=60, show_all=False)
        source, params, result, seconds = play_mac.run_tokens(args, self.tokenizer)
        return self.finish("tokens", source, params, result, seconds, body)

    def handle_loss(self, body: dict) -> dict:
        args = self.make_args(text=_text(body, "text"))
        source, params, result, seconds = play_mac.run_loss(args, self.model, self.cfg,
                                                            self.tokenizer, self.device)
        return self.finish("loss", source, params, result, seconds, body)


class Handler(BaseHTTPRequestHandler):
    server_version = "MiniPLEUI/1.0"

    def _host_allowed(self) -> bool:
        """Reject DNS-rebinding requests: the Host header must name this machine."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in {"127.0.0.1", "localhost", "::1"}

    def do_GET(self):
        if not self._host_allowed():
            self._json(403, {"error": "Forbidden host"})
        elif self.path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        elif self.path == "/api/info":
            self._json(200, self.server.app.info_payload())
        else:
            self._json(404, {"error": "Not found"})

    def do_POST(self):
        app = self.server.app
        routes = {"/api/generate": app.handle_generate,
                  "/api/tokens": app.handle_tokens,
                  "/api/loss": app.handle_loss,
                  "/api/trace": app.handle_trace,
                  "/api/model": app.handle_model}
        handler = routes.get(self.path)
        if not self._host_allowed():
            self._json(403, {"error": "Forbidden host"})
            return
        if handler is None:
            self._json(404, {"error": "Not found"})
            return
        # Other web pages can send cross-site form/text POSTs without a CORS preflight,
        # but not application/json; requiring it keeps them from driving the model or the log.
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            self._json(415, {"error": "Content-Type must be application/json"})
            return
        try:
            body = self._read_body()
            payload = handler(body)
        except BadRequest as error:
            self._json(400, {"error": str(error)})
        except SystemExit as error:  # play_mac reports user errors this way
            self._json(400, {"error": str(error.code)})
        except Exception as error:  # keep the server running after an unexpected failure
            self._json(500, {"error": f"{type(error).__name__}: {error}"})
        else:
            self._json(200, payload)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            raise BadRequest("Request body is too large")
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            raise BadRequest("Request body must be valid JSON")
        if not isinstance(body, dict):
            raise BadRequest("Request body must be a JSON object")
        return body

    def _json(self, status: int, payload: dict):
        self._send(status, "application/json; charset=utf-8",
                   json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def _send(self, status: int, content_type: str, data: bytes):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MiniPLE playground (Mac)</title>
<style>
body { font-family: -apple-system, system-ui, sans-serif; margin: 0; background: #f6f6f4; color: #1d1d1f; }
main { max-width: 920px; margin: 0 auto; padding: 16px 16px 72px; }
h1 { font-size: 20px; margin: 4px 0 12px; }
.status { display: flex; flex-wrap: wrap; gap: 8px 20px; background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 10px 14px; font-size: 14px; }
.status b { color: #555; font-weight: 600; }
.model-pick { display: inline; margin: 0; font-size: 14px; }
.model-pick select { font-size: 14px; padding: 2px 4px; }
.options { margin: 10px 0 0; font-size: 14px; }
.tabs { display: flex; gap: 4px; margin-top: 16px; }
.tab { border: 1px solid #ccc; border-bottom: none; background: #e9e9e6; padding: 8px 16px; border-radius: 8px 8px 0 0; cursor: pointer; font-size: 14px; }
.tab.active { background: #fff; font-weight: 600; }
.panel { display: none; background: #fff; border: 1px solid #ccc; border-radius: 0 8px 8px 8px; padding: 16px; }
.panel.active { display: block; }
label { display: block; font-size: 13px; color: #333; margin-bottom: 8px; }
textarea { width: 100%; box-sizing: border-box; min-height: 110px; font: 14px/1.4 ui-monospace, Menlo, monospace; padding: 8px; border: 1px solid #bbb; border-radius: 6px; margin-top: 3px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 12px 0; }
.field input { display: block; width: 100%; box-sizing: border-box; padding: 6px; margin-top: 3px; font-size: 14px; }
.hint { display: block; font-size: 12px; color: #777; margin-top: 2px; }
button { font-size: 14px; padding: 7px 14px; border-radius: 6px; border: 1px solid #888; background: #f0f0f0; cursor: pointer; }
button.primary { background: #2a6fdb; color: #fff; border-color: #2a6fdb; }
button:disabled { opacity: .5; cursor: default; }
.row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 10px; }
.running { color: #555; font-size: 13px; display: none; }
.running.on { display: inline; }
.error { background: #fdecec; border: 1px solid #e0a0a0; color: #8a1f1f; padding: 8px 10px; border-radius: 6px; margin-top: 12px; display: none; white-space: pre-wrap; }
.result { margin-top: 14px; }
.output { white-space: pre-wrap; font: 15px/1.5 Georgia, serif; border: 1px solid #e2e2e2; border-radius: 6px; padding: 12px; background: #fcfcfb; min-height: 40px; }
.output .prompt { color: #8a8a8a; }
.output .cont { color: #000; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin-top: 12px; }
.card { border: 1px solid #e2e2e2; border-radius: 6px; padding: 8px 10px; }
.card .v { font-size: 20px; font-weight: 600; }
.card .k { font-size: 12px; color: #666; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.chip { font: 13px ui-monospace, Menlo, monospace; border: 1px solid #bbb; background: #f3f7ff; border-radius: 12px; padding: 2px 8px; white-space: pre; }
.chip i { font-style: normal; color: #999; font-size: 11px; margin-right: 4px; }
.note { font-size: 13px; color: #555; margin: 10px 0 0; }
.vis-text { min-height: 60px; }
.vtok { border-radius: 3px; }
.cursor { color: #2a6fdb; font-weight: 700; }
.vis-bars { margin-top: 10px; }
.bar-row { display: grid; grid-template-columns: 120px 1fr 70px; gap: 8px; align-items: center; font-size: 13px; padding: 3px 6px; border-radius: 4px; }
.bar-text { font: 13px ui-monospace, Menlo, monospace; white-space: pre; overflow: hidden; }
.bar-track { background: #eee; height: 12px; border-radius: 6px; overflow: hidden; }
.bar-fill { background: #2a6fdb; height: 100%; }
.bar-pct { text-align: right; font-variant-numeric: tabular-nums; }
.bar-row.dropped { color: #aaa; }
.bar-row.dropped .bar-fill { background: #d0d0d0; }
.bar-row.chosen { background: #fff4d6; font-weight: 600; }
.bar-row.chosen .bar-fill { background: #e08a00; }
.history { margin-top: 16px; background: #fff; border: 1px solid #ccc; border-radius: 8px; padding: 12px 16px; }
.history ol { margin: 6px 0 0; padding-left: 22px; font-size: 13px; }
.history li { margin: 3px 0; }
.history a { color: #2a6fdb; cursor: pointer; text-decoration: underline; }
footer { position: fixed; left: 0; right: 0; bottom: 0; background: #ecece8; border-top: 1px solid #ccc; font-size: 12px; color: #555; text-align: center; padding: 8px; }
</style>
</head>
<body>
<main>
<h1>MiniPLE playground (Mac)</h1>

<div class="status">
  <label class="model-pick"><b>Model</b> <select id="model" disabled></select>
    <span class="running" id="model-loading">loading…</span></label>
  <span><b>Checkpoint</b> <span id="ck">loading…</span></span>
  <span><b>Step</b> <span id="step">–</span></span>
  <span><b>Device</b> <span id="dev">–</span></span>
  <span><b>Dtype</b> <span id="dtype">–</span></span>
  <span><b>Context</b> <span id="ctx">–</span></span>
</div>
<label class="options"><input type="checkbox" id="nolog"> Don't save to log</label>
<div class="note">Logs are appended (one JSON line per run) to <b id="logp">notes/play_log.jsonl</b>, relative to the project folder.</div>

<div class="tabs">
  <button class="tab active" data-tab="generate">Generate</button>
  <button class="tab" data-tab="tokens">Tokens</button>
  <button class="tab" data-tab="loss">Loss</button>
  <button class="tab" data-tab="visualize">Visualize</button>
</div>

<section class="panel active" id="panel-generate">
  <label>Prompt<textarea id="gen-prompt">The capital of France is</textarea></label>
  <div class="grid">
    <label class="field">Max new tokens<input type="number" id="gen-max" value="50" min="1" step="1">
      <span class="hint">How many tokens (word pieces) to generate. Min 1. <span id="gen-max-hint">Max: context length minus prompt tokens.</span></span></label>
    <label class="field">Temperature<input type="number" id="gen-temp" value="0.8" min="0" step="0.05">
      <span class="hint">Randomness. 0 = greedy (always the most likely token); higher = more varied and less predictable. Min 0, no maximum; about 0.5–1.0 is typical.</span></label>
    <label class="field">Top-k<input type="number" id="gen-topk" value="20" min="0" max="32768" step="1">
      <span class="hint">Only the k most likely tokens are candidates at each step. 0 = off. Min 0, max 32768 (vocabulary size).</span></label>
    <label class="field">Top-p<input type="number" id="gen-topp" value="0.95" min="0.01" max="1" step="0.05">
      <span class="hint">Nucleus sampling: keep the smallest set of tokens whose probabilities sum to p. 1 = off. Range (0, 1].</span></label>
    <label class="field">Seed<input type="number" id="gen-seed" value="1337" step="1">
      <span class="hint">Fixes the random choices: same seed and settings give the same text. Integer from 0 to 2^63 − 1.</span></label>
  </div>
  <div class="row">
    <button class="primary run" id="gen-run">Generate</button>
    <button class="run" id="gen-visualize">Visualize decisions</button>
    <button id="gen-seed-btn">Random seed</button>
    <span class="running">running…</span>
  </div>
  <div class="error"></div>
  <div class="result"></div>
</section>

<section class="panel" id="panel-tokens">
  <label>Text<textarea id="tok-text">Il gatto dorme sul divano.</textarea>
    <span class="hint">Shows how the tokenizer splits the text into pieces. No length limit in the page.</span></label>
  <div class="row">
    <button class="primary run" id="tok-run">Show tokens</button>
    <span class="running">running…</span>
  </div>
  <div class="error"></div>
  <div class="result"></div>
</section>

<section class="panel" id="panel-loss">
  <label>Text<textarea id="loss-text">The river crosses the city from north to south.</textarea>
    <span class="hint">Average surprise of the model on this text (lower is better). Texts longer than 2048 tokens are split into blocks. No limit in the page; the request size limit is 50 MB.</span></label>
  <div class="row">
    <input type="file" id="loss-file" accept=".txt,text/plain">
    <span class="note" id="file-info"></span>
  </div>
  <div class="row">
    <button class="primary run" id="loss-run">Measure loss</button>
    <span class="running">running…</span>
  </div>
  <div class="error"></div>
  <div class="result"></div>
</section>

<section class="panel" id="panel-visualize">
  <p class="note">At every step the model gives a score (a logit) to each of the 32,768 tokens in its vocabulary.
    Softmax turns the scores into probabilities, divided by the temperature. Top-k and top-p remove unlikely
    candidates, and one token is drawn at random using the seed. The drawn token is added to the text, and the
    process starts again. The page shows every token that survives top-k / top-p, plus a few removed ones marked
    with ✕. Run <b>Visualize decisions</b> in the Generate tab first.</p>
  <div class="error"></div>
  <div class="note" id="vis-empty">No trace yet.</div>
  <div id="vis-body" hidden>
    <div class="output vis-text" id="vis-text"></div>
    <div class="row">
      <button id="vis-reset">Reset</button>
      <button id="vis-prev">◀ Back</button>
      <button class="primary" id="vis-play">Play</button>
      <button id="vis-next">Next ▶</button>
      <label>Show <select id="vis-show">
        <option value="10">10 rows</option>
        <option value="20">20 rows</option>
        <option value="50">50 rows</option>
        <option value="100">100 rows</option>
        <option value="9999" selected>all kept rows</option>
      </select></label>
      <label>Speed <select id="vis-speed">
        <option value="1500">slow</option>
        <option value="700" selected>normal</option>
        <option value="250">fast</option>
      </select></label>
      <span class="note" id="vis-pos"></span>
    </div>
    <input type="range" id="vis-slider" min="0" max="0" value="0" style="width: 100%; margin-top: 8px;">
    <h3 id="vis-title" style="margin: 14px 0 4px; font-size: 16px;"></h3>
    <div class="note" id="vis-chosen"></div>
    <div class="vis-bars" id="vis-bars"></div>
    <div class="note" id="vis-kept"></div>
  </div>
</section>

<section class="history">
  <b>History (this session, last 10 runs)</b>
  <ol id="history"></ol>
  <div class="note" id="hist-empty">No runs yet. Clicking a run restores its parameters.</div>
</section>
</main>

<footer>Exploration tool, not an official evaluation (use scripts/evaluate_loss.py and scripts/evaluate.py).</footer>

<script>
const PATHS = { generate: "/api/generate", tokens: "/api/tokens", loss: "/api/loss" };
const TEXT_IDS = { tokens: "#tok-text", loss: "#loss-text" };
const GEN_IDS = { prompt: "#gen-prompt", max_new_tokens: "#gen-max", temperature: "#gen-temp",
                  top_k: "#gen-topk", top_p: "#gen-topp", seed: "#gen-seed" };
const runs = [];
let busy = false;

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function num(sel) {
  const value = $(sel).value;
  return value === "" ? null : Number(value);
}

function showTab(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === "panel-" + name));
}

function setBusy(on) {
  busy = on;
  $$("button.run").forEach((b) => { b.disabled = on; });
  $("#model").disabled = on;
}

async function post(path, payload) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  let data;
  try {
    data = await res.json();
  } catch (e) {
    throw new Error("Invalid response from server (HTTP " + res.status + ")");
  }
  if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
  return data;
}

function cards(items) {
  const wrap = el("div", "cards");
  for (const [key, value] of items) {
    const card = el("div", "card");
    card.append(el("div", "v", String(value)), el("div", "k", key));
    wrap.append(card);
  }
  return wrap;
}

function renderGenerate(out, data) {
  const o = data.output;
  const box = el("div", "output");
  box.append(el("span", "prompt", data.input.prompt), el("span", "cont", o.continuation));
  out.replaceChildren(box, cards([
    ["new tokens", o.new_tokens],
    ["seconds", data.seconds],
    ["tokens / s", o.tokens_per_second ?? "–"],
    ["stopped on <|bos|>", o.stopped_on_bos ? "yes" : "no"],
  ]));
}

function showPiece(piece) {
  if (piece === "") return "∅";
  return piece.replace(/ /g, "·").replace(/\n/g, "↵");
}

function renderTokens(out, data) {
  const o = data.output;
  const chips = el("div", "chips");
  o.pieces.forEach((piece, i) => {
    const chip = el("span", "chip");
    chip.append(el("i", "", String(i)), document.createTextNode(showPiece(piece)));
    chips.append(chip);
  });
  const shown = o.pieces.length < o.tokens
    ? `Showing the first ${o.pieces.length} of ${o.tokens} tokens.`
    : `All ${o.tokens} tokens shown.`;
  out.replaceChildren(
    cards([
      ["tokens", o.tokens],
      ["characters", o.chars],
      ["words", o.words],
      ["tokens / char", o.tokens_per_char ?? "–"],
      ["tokens / word", o.tokens_per_word ?? "–"],
      ["seconds", data.seconds],
    ]),
    el("div", "note", shown),
    chips,
  );
}

function renderLoss(out, data) {
  const o = data.output;
  out.replaceChildren(
    cards([
      ["loss (nats/token)", o.loss_nats_per_token.toFixed(4)],
      ["perplexity", o.perplexity],
      ["bits_per_byte", o.bits_per_byte],
      ["tokens", o.predicted_tokens],
      ["blocks", o.blocks],
      ["seconds", data.seconds],
    ]),
    el("div", "note", "To compare different languages, use bits_per_byte."),
    el("div", "note", `Loss and perplexity are per token. Block size ${o.block_size}; ${o.utf8_bytes} UTF-8 bytes.`),
  );
}

const RENDER = { generate: renderGenerate, tokens: renderTokens, loss: renderLoss };
const OUT_SEL = { generate: "#panel-generate", tokens: "#panel-tokens", loss: "#panel-loss" };

function summarize(mode, data) {
  const o = data.output;
  if (mode === "generate") return `${o.new_tokens} new tokens, ${o.tokens_per_second ?? "–"} tokens/s`;
  if (mode === "tokens") return `${o.tokens} tokens`;
  return `${o.loss_nats_per_token.toFixed(4)} nats/token, ${o.bits_per_byte} bits_per_byte`;
}

function shorten(text) {
  return text.length > 40 ? text.slice(0, 40) + "…" : text;
}

function addRun(mode, payload, data) {
  const source = mode === "generate" ? payload.prompt : payload.text;
  runs.unshift({ mode, payload, data, label: `[${currentModel}] ${mode}: ${shorten(source)}`, summary: summarize(mode, data) });
  runs.length = Math.min(runs.length, 10);
  renderHistory();
}

function renderHistory() {
  const list = $("#history");
  list.replaceChildren();
  $("#hist-empty").style.display = runs.length ? "none" : "block";
  runs.forEach((run) => {
    const item = el("li");
    const link = el("a", "", run.label);
    link.addEventListener("click", () => restoreRun(run));
    item.append(link, document.createTextNode("  " + run.summary));
    list.append(item);
  });
}

function restoreRun(run) {
  showTab(run.mode);
  const panel = $(OUT_SEL[run.mode]);
  if (run.mode === "generate") {
    for (const [key, sel] of Object.entries(GEN_IDS)) $(sel).value = run.payload[key];
  } else {
    $(TEXT_IDS[run.mode]).value = run.payload.text;
  }
  $(".error", panel).style.display = "none";
  RENDER[run.mode]($(".result", panel), run.data);
}

function payloadFor(mode) {
  const no_log = $("#nolog").checked;
  if (mode === "generate") {
    return {
      prompt: $("#gen-prompt").value,
      max_new_tokens: num("#gen-max"),
      temperature: num("#gen-temp"),
      top_k: num("#gen-topk"),
      top_p: num("#gen-topp"),
      seed: num("#gen-seed"),
      no_log,
    };
  }
  return { text: $(TEXT_IDS[mode]).value, no_log };
}

async function runMode(mode) {
  if (busy) return;
  const panel = $(OUT_SEL[mode]);
  const errorBox = $(".error", panel);
  const spinner = $(".running", panel);
  const payload = payloadFor(mode);
  errorBox.style.display = "none";
  setBusy(true);
  spinner.classList.add("on");
  try {
    const data = await post(PATHS[mode], payload);
    RENDER[mode]($(".result", panel), data);
    addRun(mode, payload, data);
  } catch (e) {
    errorBox.textContent = e.message;
    errorBox.style.display = "block";
  } finally {
    setBusy(false);
    spinner.classList.remove("on");
  }
}

let currentModel = "";

function showInfo(info) {
    currentModel = info.model;
    const pick = $("#model");
    pick.replaceChildren(...info.models.map((name) => {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      return option;
    }));
    pick.value = info.model;
    pick.disabled = busy;
    $("#ck").textContent = info.checkpoint;
    $("#step").textContent = info.training_tokens !== undefined
      ? `${info.step} (${info.training_tokens.toLocaleString("en-US")} training tokens)`
      : String(info.step);
    $("#dev").textContent = info.device;
    $("#dtype").textContent = info.dtype;
    $("#ctx").textContent = `${info.max_seq_len} tokens`;
    $("#logp").textContent = info.log_path;
    $("#gen-max").max = info.max_seq_len;
    $("#gen-max-hint").textContent = `Max: ${info.max_seq_len} minus the prompt tokens (context length).`;
}

async function loadInfo() {
  try {
    const res = await fetch("/api/info");
    const info = await res.json();
    if (!res.ok) throw new Error(info.error || ("HTTP " + res.status));
    showInfo(info);
  } catch (e) {
    $("#ck").textContent = "unavailable: " + e.message;
  }
}

async function switchModel(name) {
  setBusy(true);
  $("#model-loading").classList.add("on");
  $("#ck").textContent = "loading " + name + "…";
  try {
    showInfo(await post("/api/model", { model: name }));
    // Results on screen came from the previous model: clear them (the history keeps them, labelled).
    $$(".result").forEach((box) => box.replaceChildren());
  } catch (e) {
    $("#ck").textContent = "could not load " + name + ": " + e.message;
    $("#model").value = currentModel;
  } finally {
    setBusy(false);
    $("#model-loading").classList.remove("on");
  }
}

$("#model").addEventListener("change", (event) => switchModel(event.target.value));
$$(".tab").forEach((btn) => btn.addEventListener("click", () => showTab(btn.dataset.tab)));
$("#gen-run").addEventListener("click", () => runMode("generate"));
$("#tok-run").addEventListener("click", () => runMode("tokens"));
$("#loss-run").addEventListener("click", () => runMode("loss"));
$("#gen-seed-btn").addEventListener("click", () => {
  $("#gen-seed").value = Math.floor(Math.random() * 2147483647);
});
$("#loss-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    $("#loss-text").value = reader.result;
    $("#file-info").textContent = `Loaded ${file.name} (${reader.result.length} characters)`;
  };
  reader.onerror = () => {
    $("#file-info").textContent = "Could not read the file.";
  };
  reader.readAsText(file, "utf-8");
});

const vis = { data: null, pos: 0, timer: null };

function stopVis() {
  if (vis.timer !== null) clearInterval(vis.timer);
  vis.timer = null;
  $("#vis-play").textContent = "Play";
}

function drawVis() {
  const steps = vis.data.steps;
  const n = steps.length;
  vis.pos = Math.max(0, Math.min(vis.pos, n));
  $("#vis-slider").value = vis.pos;
  $("#vis-pos").textContent = `position ${vis.pos} / ${n}`;

  const text = $("#vis-text");
  text.replaceChildren(el("span", "prompt", vis.data.input.prompt));
  steps.slice(0, vis.pos).forEach((step) => {
    if (step.stop) return;
    const span = el("span", "vtok", step.chosen.text);
    span.style.background = `rgba(42, 111, 219, ${(0.12 + 0.6 * step.chosen.prob).toFixed(3)})`;
    span.title = `probability ${(step.chosen.prob * 100).toFixed(1)}%`;
    text.append(span);
  });
  if (vis.pos < n) text.append(el("span", "cursor", "▌"));

  const title = $("#vis-title");
  const chosen = $("#vis-chosen");
  const bars = $("#vis-bars");
  const kept = $("#vis-kept");
  bars.replaceChildren();
  kept.textContent = "";

  if (vis.pos >= n) {
    const o = vis.data.output;
    title.textContent = `Finished: ${o.new_tokens} tokens generated` +
      (o.stopped_on_bos ? ", stopped on <|bos|>." : ".");
    chosen.textContent = "No more decisions to show. Use Back or the slider to replay the steps.";
    return;
  }

  const step = steps[vis.pos];
  const greedy = vis.data.params.temperature === 0;
  const limit = Number($("#vis-show").value);
  const keptRows = step.candidates.filter((c) => c.kept);
  const shownKept = keptRows.slice(0, limit);
  const keptSum = keptRows.reduce((sum, c) => sum + c.prob, 0) || 1;
  title.textContent = step.stop
    ? `Step ${vis.pos + 1}: the model drew <|bos|>, which ends the text.`
    : `Step ${vis.pos + 1} of ${n}: which token comes next?`;
  const pct = (step.chosen.prob * 100).toFixed(2);
  chosen.textContent = greedy
    ? `Greedy (temperature 0): the most likely token is always chosen. Chosen "${step.chosen.text}" with probability ${pct}%.`
    : `Chosen "${step.chosen.text}" with probability ${pct}% (rank ${step.chosen.rank} among the ${step.kept_count} kept).` +
      ` Probabilities are shown at the chosen temperature.`;

  // Kept rows first (in sampling order), then a few rows removed by the filters.
  const rows = shownKept.concat(keptRows.length > limit ? [] : step.candidates.filter((c) => !c.kept));
  for (const c of rows) {
    const isChosen = c.id === step.chosen.id;
    const row = el("div", "bar-row" + (c.kept ? "" : " dropped") + (isChosen ? " chosen" : ""));
    row.title = `#${c.rank} of the distribution, probability ${(c.prob * 100).toFixed(3)}%` +
      (c.kept ? "" : ", removed by top-k / top-p");
    // Widths are each token's share of the total kept probability.
    const fill = el("div", "bar-fill");
    fill.style.width = (c.prob / keptSum * 100).toFixed(2) + "%";
    const track = el("div", "bar-track");
    track.append(fill);
    const label = (c.kept ? "" : "✕ ") + showPiece(c.text);
    row.append(el("span", "bar-text", label), track,
               el("span", "bar-pct", (c.prob * 100).toFixed(2) + "%"));
    bars.append(row);
  }

  const notes = [];
  if (greedy) {
    notes.push("Greedy decoding keeps only the top token.");
  } else {
    notes.push(`Tokens left after top-k / top-p: ${step.kept_count} of 32,768 (grey rows with ✕ are removed).`);
  }
  if (keptRows.length > shownKept.length) {
    notes.push(`Showing the ${shownKept.length} most likely of the ${keptRows.length} kept tokens; choose more under "Show".`);
  }
  if (step.skipped > 0) {
    notes.push(`${step.skipped} kept tokens are not sent to the page: the server sends at most ${200} rows per step, because drawing all 32,768 would be unreadable.`);
  }
  kept.textContent = notes.join(" ");
}

function renderVis(data) {
  stopVis();
  vis.data = data;
  vis.pos = 0;
  $("#vis-slider").max = data.steps.length;
  $("#vis-empty").hidden = true;
  $("#vis-body").hidden = false;
  drawVis();
}

function playVis() {
  if (vis.timer !== null) {
    stopVis();
    return;
  }
  if (vis.pos >= vis.data.steps.length) vis.pos = 0;
  $("#vis-play").textContent = "Pause";
  vis.timer = setInterval(() => {
    if (vis.pos >= vis.data.steps.length) {
      stopVis();
      return;
    }
    vis.pos += 1;
    drawVis();
  }, Number($("#vis-speed").value));
}

async function visualize() {
  if (busy) return;
  const panel = $("#panel-generate");
  const errorBox = $(".error", panel);
  const spinner = $(".running", panel);
  errorBox.style.display = "none";
  setBusy(true);
  spinner.classList.add("on");
  try {
    const data = await post("/api/trace", payloadFor("generate"));
    showTab("visualize");
    renderVis(data);
  } catch (e) {
    errorBox.textContent = e.message;
    errorBox.style.display = "block";
  } finally {
    setBusy(false);
    spinner.classList.remove("on");
  }
}

$("#gen-visualize").addEventListener("click", visualize);
$("#vis-play").addEventListener("click", playVis);
$("#vis-reset").addEventListener("click", () => { stopVis(); vis.pos = 0; drawVis(); });
$("#vis-prev").addEventListener("click", () => { stopVis(); vis.pos -= 1; drawVis(); });
$("#vis-next").addEventListener("click", () => { stopVis(); vis.pos += 1; drawVis(); });
$("#vis-show").addEventListener("change", () => { if (vis.data) drawVis(); });
$("#vis-slider").addEventListener("input", (event) => {
  stopVis();
  vis.pos = Number(event.target.value);
  drawVis();
});

renderHistory();
loadInfo();
</script>
</body>
</html>
"""


def available_models(checkpoint) -> dict:
    """Menu name -> checkpoint path, for the MODELS present here plus --checkpoint."""
    models = {name: ROOT / rel for name, rel in MODELS if (ROOT / rel).is_file()}
    checkpoint = Path(checkpoint)
    if not any(path.resolve() == checkpoint.resolve() for path in models.values()):
        shown = checkpoint.resolve()
        shown = shown.relative_to(ROOT) if shown.is_relative_to(ROOT) else shown
        models[f"Custom: {shown}"] = checkpoint
    return models


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=play_mac.DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32",
                        help="fp32 is safest; fp16 is faster on MPS but less precise")
    parser.add_argument("--port", type=int, default=7860, help="Port on 127.0.0.1 (default 7860)")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return args


def main():
    args = parse_args()
    app = App(args)
    server = HTTPServer((HOST, args.port), Handler)  # single-threaded: one model call at a time
    server.app = app
    print(f"Serving on http://{HOST}:{args.port}/ (Ctrl+C to stop)", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
