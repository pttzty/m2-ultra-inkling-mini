#!/usr/bin/env python3
"""
Lightweight OpenAI-compatible HTTP server for thinkingmachines/Inkling-2-Mini
powered by the native Apple Silicon Metal engine (with native DFlash 2 / DSpark
speculative decoding, real-time SSE streaming, and automatic Hybrid Prefix Cache).

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream=true SSE & stream=false JSON)

Usage:
  python apps/server.py --host 127.0.0.1 --port 8080
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from transformers import AutoTokenizer

from engines.metal_engine import MetalInklingEngine

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
SPECIAL_RE = re.compile(
    r"<\|(?:message_model|message_user|message_system|message_tool|"
    r"content_text|content_thinking|end_message|content_model_end_sampling)\|>"
)


def parse_model_output(raw: str) -> Tuple[str, str]:
    thinking_parts = re.findall(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", raw, flags=re.S)
    text_parts = re.findall(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", raw, flags=re.S)
    thinking = "\n".join(p.strip() for p in thinking_parts if p.strip())
    if text_parts:
        content = "".join(text_parts).strip()
    else:
        content = SPECIAL_RE.sub("", raw).strip()
    return thinking, content


class EngineRuntime:
    def __init__(self, model_dir: str, max_seq_len: int = 40960, default_effort: str = "none"):
        t0 = time.perf_counter()
        self.model_dir = model_dir
        self.default_effort = default_effort
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.engine = MetalInklingEngine(
            model_dir=model_dir,
            max_seq_len=max_seq_len,
            prefill_chunk=2048,
        )
        self.lock = threading.Lock()
        self.cached_prefix_ids: List[int] = []
        self.prefix_handle: Any = None
        self.load_time_s = time.perf_counter() - t0

    def encode_messages(self, messages: List[dict], effort: Optional[str]) -> List[int]:
        eff = self.default_effort if effort is None else effort
        if self.tokenizer.chat_template:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=eff,
            )
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _select_prefix(self, full_ids: List[int], messages: List[dict], effort: Optional[str]):
        """Check if cached prefix handle matches a strict prefix of full_ids; return (handle, input_ids, hit_len)."""
        if (
            self.prefix_handle is not None
            and len(self.cached_prefix_ids) > 0
            and len(full_ids) > len(self.cached_prefix_ids)
            and full_ids[: len(self.cached_prefix_ids)] == self.cached_prefix_ids
        ):
            return self.prefix_handle, full_ids[len(self.cached_prefix_ids) :], len(self.cached_prefix_ids)

        # If this request has >= 2 messages and a substantial shared prefix (> 256 tokens),
        # cache everything up to the last user message so subsequent turns hit immediately!
        if len(messages) >= 2:
            prefix_ids = self.encode_messages(messages[:-1], effort)
            if 256 <= len(prefix_ids) < len(full_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
                self.prefix_handle = self.engine.prepare_prefix_cache(prefix_ids)
                self.cached_prefix_ids = prefix_ids
                return self.prefix_handle, full_ids[len(prefix_ids) :], len(prefix_ids)

        return None, full_ids, 0


def make_handler(runtime: EngineRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args):
            ts = time.strftime("%H:%M:%S")
            print(f"[{ts}] {self.address_string()} {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: Dict[str, Any]):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                mem = runtime.engine.get_memory_stats()
                self._send_json(200, {
                    "status": "ok",
                    "model": MODEL_ID,
                    "supports_mtp": runtime.engine.supports_mtp,
                    "gpu_active_gb": round(mem["gpu_active_gb"], 3),
                    "cached_prefix_tokens": len(runtime.cached_prefix_ids),
                })
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "thinkingmachines",
                    }],
                })
            else:
                self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "'messages' must be a non-empty list"}})
                return

            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 512)
            stream = bool(req.get("stream", False))
            use_mtp = bool(req.get("use_mtp", True)) and runtime.engine.supports_mtp
            effort = req.get("reasoning_effort", None)
            model_name = req.get("model") or MODEL_ID
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            with runtime.lock:
                try:
                    full_ids = runtime.encode_messages(messages, effort)
                    prefix_handle, input_ids, hit_len = runtime._select_prefix(full_ids, messages, effort)
                except Exception as exc:
                    self._send_json(400, {"error": {"message": f"Prompt encoding error: {exc}"}})
                    return

                if not stream:
                    res = runtime.engine.generate_stream(
                        input_ids,
                        max_new_tokens=max_tokens,
                        on_tokens=None,
                        use_mtp=use_mtp,
                        stop_on_eos=True,
                        prefix_handle=prefix_handle,
                    )
                    raw_text = runtime.tokenizer.decode(res.token_ids, skip_special_tokens=False)
                    thinking, content = parse_model_output(raw_text)
                    finish = "stop" if (res.token_ids and res.token_ids[-1] == runtime.engine.eos_token_id) else "length"
                    msg: Dict[str, Any] = {"role": "assistant", "content": content}
                    if thinking:
                        msg["reasoning_content"] = thinking
                    pp_tps = res.prefill_tokens / max(res.prefill_time_s, 1e-9)
                    tg_tps = res.decode_tokens / max(res.decode_time_s, 1e-9) if res.decode_tokens > 0 else 0.0
                    self._send_json(200, {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                        "usage": {
                            "prompt_tokens": len(full_ids),
                            "completion_tokens": len(res.token_ids),
                            "total_tokens": len(full_ids) + len(res.token_ids),
                        },
                        "timings": {
                            "ttft_ms": round(res.ttft_s * 1000.0, 2),
                            "prefill_tok_s": round(pp_tps, 2),
                            "decode_tok_s": round(tg_tps, 2),
                            "mean_accepted_tokens": round(res.mean_accepted_tokens, 3) if res.mean_accepted_tokens else 1.0,
                            "prefix_cache_hit_tokens": hit_len,
                        },
                    })
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()

                    def send_sse(obj: Dict[str, Any]):
                        line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()

                    # Initial role chunk
                    send_sse({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    })

                    gen_ids: List[int] = []
                    emitted_len = 0

                    def on_tokens(new_toks: List[int]):
                        nonlocal emitted_len
                        gen_ids.extend(new_toks)
                        decoded = runtime.tokenizer.decode(gen_ids, skip_special_tokens=True)
                        if len(decoded) > emitted_len:
                            delta_text = decoded[emitted_len:]
                            emitted_len = len(decoded)
                            send_sse({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {"content": delta_text}, "finish_reason": None}],
                            })

                    res = runtime.engine.generate_stream(
                        input_ids,
                        max_new_tokens=max_tokens,
                        on_tokens=on_tokens,
                        use_mtp=use_mtp,
                        stop_on_eos=True,
                        prefix_handle=prefix_handle,
                    )
                    finish = "stop" if (res.token_ids and res.token_ids[-1] == runtime.engine.eos_token_id) else "length"
                    pp_tps = res.prefill_tokens / max(res.prefill_time_s, 1e-9)
                    tg_tps = res.decode_tokens / max(res.decode_time_s, 1e-9) if res.decode_tokens > 0 else 0.0
                    send_sse({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        "usage": {
                            "prompt_tokens": len(full_ids),
                            "completion_tokens": len(res.token_ids),
                            "total_tokens": len(full_ids) + len(res.token_ids),
                        },
                        "timings": {
                            "ttft_ms": round(res.ttft_s * 1000.0, 2),
                            "prefill_tok_s": round(pp_tps, 2),
                            "decode_tok_s": round(tg_tps, 2),
                            "mean_accepted_tokens": round(res.mean_accepted_tokens, 3) if res.mean_accepted_tokens else 1.0,
                            "prefix_cache_hit_tokens": hit_len,
                        },
                    })
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Inkling-2-Mini OpenAI-Compatible Metal HTTP Server")
    ap.add_argument("--model", default="models/Inkling-2-Mini")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-seq-len", type=int, default=40960)
    ap.add_argument("--effort", default="none", help="Default thinking effort (none|minimal|low|medium|high)")
    args = ap.parse_args()

    runtime = EngineRuntime(args.model, max_seq_len=args.max_seq_len, default_effort=args.effort)
    print(
        f"Inkling-2-Mini Metal Server ready on http://{args.host}:{args.port} "
        f"(loaded in {runtime.load_time_s:.2f}s, MTP={'ON' if runtime.engine.supports_mtp else 'OFF'})",
        flush=True,
    )
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
