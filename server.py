#!/usr/bin/env python3
"""
OpenAI-compatible HTTP server for thinkingmachines/Inkling-2-Mini powered by
the Apple M2 Ultra native Metal engine (v10-attn128b: DFlash 2 MTP, chunk=2048
prefill megakernels, exact Leviathan temp/top_p streaming, and 2-slot Hybrid
Prefix Cache).

Fully compatible with OpenCode, Cline, Continue, and standard OpenAI SDKs:
  - OpenAI tools / function calling (single & parallel tool calls)
  - Streaming SSE with split `reasoning_content` + `content` + `tool_calls`
  - `stream_options.include_usage`
  - Exact temperature / top_p speculative streaming
  - Automatic 2-slot prefix cache (system+tools slot + multi-turn slot)

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream=true SSE & stream=false JSON)

Usage:
  .venv/bin/python server.py --host 127.0.0.1 --port 8080 --effort low
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

from transformers import AutoTokenizer

from engines.metal_engine import MetalInklingEngine

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
SPECIAL_RE = re.compile(
    r"<\|(?:message_model|message_user|message_system|message_tool|"
    r"content_text|content_thinking|content_invoke_tool_json|"
    r"content_invoke_tool_text|content_tool_error|content_xml|"
    r"end_message|content_model_end_sampling)\|>"
)


def _flatten_content(content: Any) -> Tuple[str, str]:
    """Normalize OpenAI content (None | str | list[part]) into (text, reasoning)."""
    if content is None:
        return "", ""
    if isinstance(content, str):
        return content, ""
    if isinstance(content, list):
        texts: List[str] = []
        reasonings: List[str] = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict):
                ptype = part.get("type", "text")
                if ptype in ("text", "input_text", "output_text"):
                    t = part.get("text")
                    if isinstance(t, str):
                        texts.append(t)
                elif ptype in ("reasoning", "thinking"):
                    t = part.get("text") or part.get("thinking") or ""
                    if isinstance(t, str) and t:
                        reasonings.append(t)
        return "".join(texts), "".join(reasonings)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False), ""
    return str(content), ""


def _parse_args_obj(raw_args: Any) -> Dict[str, Any]:
    """chat_template.jinja requires tool_call.function.arguments to be a dict."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except Exception:
            return {"raw": s}
    if raw_args is None:
        return {}
    return {"value": raw_args}


def normalize_messages(messages: List[dict]) -> List[dict]:
    """Convert OpenAI / OpenCode messages into Inkling-2 chat_template.jinja format."""
    # First pass: map tool_call_id -> function name for tool responses
    id_to_name: Dict[str, str] = {}
    for m in messages:
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                if isinstance(tc, dict):
                    tc_id = tc.get("id")
                    fn = tc.get("function") or {}
                    fname = fn.get("name")
                    if tc_id and fname:
                        id_to_name[str(tc_id)] = str(fname)

    out: List[dict] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"

        text, part_reasoning = _flatten_content(m.get("content"))
        nm: Dict[str, Any] = {"role": role, "content": text}

        if role == "assistant":
            rc = m.get("reasoning_content") or m.get("reasoning") or part_reasoning
            if isinstance(rc, str) and rc:
                nm["reasoning_content"] = rc

            raw_tcs = m.get("tool_calls")
            if isinstance(raw_tcs, list) and raw_tcs:
                norm_tcs = []
                for tc in raw_tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") or {}
                    fname = str(fn.get("name") or "")
                    if not fname:
                        continue
                    norm_tcs.append({
                        "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": fname,
                            "arguments": _parse_args_obj(fn.get("arguments")),
                        },
                    })
                if norm_tcs:
                    nm["tool_calls"] = norm_tcs
            elif m.get("name"):
                nm["name"] = str(m["name"])

        elif role == "tool":
            tc_id = m.get("tool_call_id")
            if tc_id:
                nm["tool_call_id"] = str(tc_id)
            tname = m.get("name") or (id_to_name.get(str(tc_id)) if tc_id else None)
            if tname:
                nm["name"] = str(tname)

        out.append(nm)
    return out


def normalize_tools(tools: Any, tool_choice: Any = None) -> Optional[List[dict]]:
    if tool_choice == "none":
        return None
    if not isinstance(tools, list) or not tools:
        return None
    norm: List[dict] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not name:
            continue
        norm.append({
            "type": t.get("type") or "function",
            "function": {
                "name": str(name),
                "description": str(fn.get("description") or ""),
                "parameters": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}},
            },
        })
    return norm or None


def _parse_tool_json_payload(raw_json: str, fallback_name: str = "") -> Optional[Tuple[str, str]]:
    """Parse Inkling-2 tool invocation JSON: {"name": "...", "args": {...}}."""
    s = raw_json.strip()
    if not s:
        return None
    obj = None
    try:
        obj = json.loads(s)
    except Exception:
        # Try extracting first JSON object if trailing garbage exists
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(s[start : end + 1])
            except Exception:
                obj = None
    if not isinstance(obj, dict):
        return None
    name = str(obj.get("name") or fallback_name or "").strip()
    if not name:
        return None
    args = obj.get("args")
    if args is None:
        args = obj.get("arguments")
    if args is None:
        args = {k: v for k, v in obj.items() if k != "name"}
    if isinstance(args, str):
        args_str = args
    else:
        args_str = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
    return name, args_str


class InklingStreamParser:
    """
    Token-ID state machine matching Inkling-2-Mini's official response_template:
      <|message_model|>[opt_name]<|content_thinking|> ... <|end_message|>
      <|message_model|>[opt_name]<|content_text|>     ... <|end_message|>
      <|message_model|>[opt_name]<|content_invoke_tool_json|> {"name":...,"args":...} <|end_message|>
      <|content_model_end_sampling|>  (EOS)
    """

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.id_msg_model = self._tid("<|message_model|>")
        self.id_thinking = self._tid("<|content_thinking|>")
        self.id_text = self._tid("<|content_text|>")
        self.id_tool_err = self._tid("<|content_tool_error|>")
        self.id_tool_text = self._tid("<|content_invoke_tool_text|>")
        self.id_tool_json = self._tid("<|content_invoke_tool_json|>")
        self.id_end_msg = self._tid("<|end_message|>")
        self.id_eos = self._tid("<|content_model_end_sampling|>")
        self.text_open_ids = {i for i in (self.id_text, self.id_tool_err, self.id_tool_text) if i is not None}

        self.mode = "HEADER"  # HEADER | THINKING | TEXT | TOOL_JSON
        self.header_toks: List[int] = []
        self.block_toks: List[int] = []
        self.emitted_len: int = 0
        self.tool_call_index: int = 0

        # Accumulated full fields (for non-streaming mode & logging)
        self.thinking_parts: List[str] = []
        self.content_parts: List[str] = []
        self.tool_calls: List[Dict[str, Any]] = []

    def _tid(self, token_str: str) -> Optional[int]:
        tid = self.tok.convert_tokens_to_ids(token_str)
        if tid is None or tid == self.tok.unk_token_id:
            return None
        return int(tid)

    def _flush_block(self) -> List[Dict[str, Any]]:
        deltas: List[Dict[str, Any]] = []
        if self.mode == "THINKING":
            full = self.tok.decode(self.block_toks, skip_special_tokens=True)
            if len(full) > self.emitted_len:
                deltas.append({"reasoning_content": full[self.emitted_len :]})
            if full:
                self.thinking_parts.append(full)
        elif self.mode == "TEXT":
            full = self.tok.decode(self.block_toks, skip_special_tokens=True)
            if len(full) > self.emitted_len:
                deltas.append({"content": full[self.emitted_len :]})
            if full:
                self.content_parts.append(full)
        elif self.mode == "TOOL_JSON":
            raw_json = self.tok.decode(self.block_toks, skip_special_tokens=True)
            fallback_name = self.tok.decode(self.header_toks, skip_special_tokens=True).strip()
            parsed = _parse_tool_json_payload(raw_json, fallback_name=fallback_name)
            if parsed is not None:
                name, args_str = parsed
                tc_id = f"call_{uuid.uuid4().hex[:16]}"
                idx = self.tool_call_index
                self.tool_call_index += 1
                self.tool_calls.append({
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                })
                deltas.append({
                    "tool_calls": [{
                        "index": idx,
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }]
                })
            elif raw_json.strip():
                # Fallback if malformed tool JSON: surface as text rather than dropping silently
                self.content_parts.append(raw_json)
                deltas.append({"content": raw_json})

        self.block_toks = []
        self.emitted_len = 0
        self.header_toks = []
        self.mode = "HEADER"
        return deltas

    def feed(self, new_toks: List[int]) -> List[Dict[str, Any]]:
        deltas: List[Dict[str, Any]] = []
        for tid in new_toks:
            if tid == self.id_eos:
                deltas.extend(self._flush_block())
                continue
            if tid == self.id_end_msg:
                deltas.extend(self._flush_block())
                continue
            if tid == self.id_msg_model:
                if self.mode != "HEADER":
                    deltas.extend(self._flush_block())
                self.header_toks = []
                self.mode = "HEADER"
                continue
            if tid == self.id_thinking:
                if self.mode != "HEADER":
                    deltas.extend(self._flush_block())
                self.mode = "THINKING"
                self.block_toks = []
                self.emitted_len = 0
                continue
            if tid in self.text_open_ids:
                if self.mode != "HEADER":
                    deltas.extend(self._flush_block())
                self.mode = "TEXT"
                self.block_toks = []
                self.emitted_len = 0
                continue
            if tid == self.id_tool_json:
                saved_header = list(self.header_toks)
                if self.mode != "HEADER":
                    deltas.extend(self._flush_block())
                self.header_toks = saved_header
                self.mode = "TOOL_JSON"
                self.block_toks = []
                self.emitted_len = 0
                continue

            if self.mode == "HEADER":
                self.header_toks.append(tid)
                # Safety fallback: if model emits plain text without any <|content_*|> tag
                hdr_str = self.tok.decode(self.header_toks, skip_special_tokens=True)
                if len(self.header_toks) > 10 or "\n" in hdr_str or " " in hdr_str:
                    self.mode = "TEXT"
                    self.block_toks = list(self.header_toks)
                    self.header_toks = []
                    self.emitted_len = 0
            else:
                self.block_toks.append(tid)

        # Emit incremental decoded text for THINKING or TEXT (hold back replacement char U+FFFD)
        if self.mode in ("THINKING", "TEXT") and self.block_toks:
            decoded = self.tok.decode(self.block_toks, skip_special_tokens=True)
            safe_end = len(decoded)
            while safe_end > self.emitted_len and decoded[safe_end - 1] == "\ufffd":
                safe_end -= 1
            if safe_end > self.emitted_len:
                chunk = decoded[self.emitted_len : safe_end]
                self.emitted_len = safe_end
                field = "reasoning_content" if self.mode == "THINKING" else "content"
                deltas.append({field: chunk})

        return deltas

    def finish(self) -> List[Dict[str, Any]]:
        return self._flush_block()


class EngineRuntime:
    def __init__(
        self,
        model_dir: str,
        max_seq_len: int = 40960,
        prefill_chunk: int = 2048,
        default_effort: str = "low",
        default_temperature: float = 0.7,
        default_top_p: float = 0.95,
    ):
        t0 = time.perf_counter()
        self.model_dir = model_dir
        self.max_seq_len = max_seq_len
        self.default_effort = default_effort
        self.default_temperature = max(0.01, float(default_temperature))
        self.default_top_p = float(default_top_p)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.engine = MetalInklingEngine(
            model_dir=model_dir,
            max_seq_len=max_seq_len,
            prefill_chunk=prefill_chunk,
        )
        self.lock = threading.Lock()
        # Single active prefix cache handle matching engine's `last_prefix_owner`.
        # Any non-prefix generation calls `eng->reset_state()`, which invalidates the
        # global KV cache, so we explicitly clear `prefix_handle` whenever `prefix_handle is None`.
        self.prefix_ids: List[int] = []
        self.prefix_handle: Any = None
        self.load_time_s = time.perf_counter() - t0

    def encode_messages(
        self,
        messages: List[dict],
        tools: Optional[List[dict]],
        effort: Optional[str],
    ) -> List[int]:
        eff = self.default_effort if effort is None else effort
        if self.tokenizer.chat_template:
            kwargs: Dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
                "reasoning_effort": eff,
            }
            if tools:
                kwargs["tools"] = tools
            text = self.tokenizer.apply_chat_template(messages, **kwargs)
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "
        return self.tokenizer.encode(text, add_special_tokens=False)

    def invalidate_prefix(self) -> None:
        self.prefix_handle = None
        self.prefix_ids = []

    def _select_prefix(
        self,
        full_ids: List[int],
        norm_messages: List[dict],
        norm_tools: Optional[List[dict]],
        effort: Optional[str],
    ) -> Tuple[Any, List[int], int, str]:
        """Select or incrementally extend the engine's active prefix cache handle."""
        best_handle = None
        best_len = 0
        cache_note = "COLD"

        if (
            self.prefix_handle is not None
            and 0 < len(self.prefix_ids) < len(full_ids)
            and full_ids[: len(self.prefix_ids)] == self.prefix_ids
        ):
            best_handle = self.prefix_handle
            best_len = len(self.prefix_ids)
            cache_note = f"HIT({best_len})"

        # Prepare or incrementally extend the active prefix cache when:
        #   - We have >= 2 messages and a meaningful shared prefix (>= 256 tokens), AND
        #   - Either there is no active hit yet (and prompt >= 1024 tokens, skipping tiny
        #     side-requests like title generation), OR the conversation grew by >= 512 uncached
        #     tokens (which now extends incrementally in O(delta) instead of re-prefilling from 0!).
        uncached = len(full_ids) - best_len
        if len(norm_messages) >= 2 and (
            (best_handle is None and len(full_ids) >= 1024)
            or (best_handle is not None and uncached >= 512)
        ):
            try:
                cand_ids = self.encode_messages(norm_messages[:-1], norm_tools, effort)
            except Exception:
                cand_ids = []
            if (
                256 <= len(cand_ids) < len(full_ids)
                and len(cand_ids) > best_len + 128
                and full_ids[: len(cand_ids)] == cand_ids
            ):
                t_c0 = time.perf_counter()
                if best_handle is not None and cand_ids[:best_len] == self.prefix_ids:
                    delta_ids = cand_ids[best_len:]
                    new_h = self.engine.extend_prefix_cache(best_handle, delta_ids)
                    self.prefix_handle = new_h
                    self.prefix_ids = cand_ids
                    dt_ms = (time.perf_counter() - t_c0) * 1000.0
                    cache_note = f"EXTEND({best_len}+{len(delta_ids)} in {dt_ms:.0f}ms)"
                else:
                    self.prefix_handle = None
                    self.prefix_ids = []
                    self.prefix_handle = self.engine.prepare_prefix_cache(cand_ids)
                    self.prefix_ids = cand_ids
                    dt_ms = (time.perf_counter() - t_c0) * 1000.0
                    cache_note = f"PREP({len(cand_ids)} in {dt_ms:.0f}ms)"
                best_handle = self.prefix_handle
                best_len = len(cand_ids)

        if best_handle is not None and best_len > 0:
            return best_handle, full_ids[best_len:], best_len, cache_note

        # No prefix hit: upcoming `generate_stream(prefix_handle=None)` will call `reset_state()`,
        # which invalidates any previous prefix owner in the Metal engine's global KV cache.
        self.invalidate_prefix()
        return None, full_ids, 0, "MISS"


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
            path = self.path.split("?", 1)[0]
            if path == "/health":
                mem = runtime.engine.get_memory_stats()
                self._send_json(200, {
                    "status": "ok",
                    "model": MODEL_ID,
                    "supports_mtp": runtime.engine.supports_mtp,
                    "max_seq_len": runtime.max_seq_len,
                    "default_temperature": runtime.default_temperature,
                    "default_top_p": runtime.default_top_p,
                    "gpu_active_gb": round(mem["gpu_active_gb"], 3),
                    "cached_prefix_tokens": len(runtime.prefix_ids),
                })
            elif path in ("/v1/models", "/models"):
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
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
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

            req_max = req.get("max_completion_tokens") or req.get("max_tokens")
            max_tokens = int(req_max) if req_max else 8192
            stream = bool(req.get("stream", False))
            stream_opts = req.get("stream_options") or {}
            include_usage = bool(stream_opts.get("include_usage", False))
            use_mtp = bool(req.get("use_mtp", True)) and runtime.engine.supports_mtp
            effort = req.get("reasoning_effort") or req.get("reasoningEffort")
            if effort is None and isinstance(req.get("reasoning"), dict):
                effort = req["reasoning"].get("effort")
            raw_temp = req.get("temperature")
            temperature = float(raw_temp) if (raw_temp is not None and float(raw_temp) > 0.0) else runtime.default_temperature
            raw_top_p = req.get("top_p")
            top_p = float(raw_top_p) if (raw_top_p is not None and 0.0 < float(raw_top_p) <= 1.0) else runtime.default_top_p
            seed = int(req["seed"]) if req.get("seed") is not None else None
            model_name = req.get("model") or MODEL_ID
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            norm_messages = normalize_messages(messages)
            norm_tools = normalize_tools(req.get("tools"), req.get("tool_choice"))

            with runtime.lock:
                try:
                    full_ids = runtime.encode_messages(norm_messages, norm_tools, effort)
                except Exception as exc:
                    self._send_json(400, {"error": {"message": f"Prompt encoding error: {exc}"}})
                    return

                avail = runtime.max_seq_len - len(full_ids) - 16
                if avail <= 0:
                    self._send_json(400, {
                        "error": {
                            "type": "invalid_request_error",
                            "code": "context_length_exceeded",
                            "message": f"Prompt length {len(full_ids)} exceeds max_seq_len {runtime.max_seq_len}",
                        }
                    })
                    return
                max_tokens = min(max_tokens, avail)

                try:
                    prefix_handle, input_ids, hit_len, cache_note = runtime._select_prefix(
                        full_ids, norm_messages, norm_tools, effort
                    )
                except Exception as exc:
                    self._send_json(500, {"error": {"message": f"Prefix cache error: {exc}"}})
                    return

                parser = InklingStreamParser(runtime.tokenizer)

                if not stream:
                    res = runtime.engine.generate_stream(
                        input_ids,
                        max_new_tokens=max_tokens,
                        on_tokens=None,
                        use_mtp=use_mtp,
                        stop_on_eos=True,
                        prefix_handle=prefix_handle,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                    )
                    parser.feed(res.token_ids)
                    parser.finish()

                    thinking = "".join(parser.thinking_parts).strip()
                    content = "".join(parser.content_parts).strip()
                    has_tools = len(parser.tool_calls) > 0
                    if has_tools:
                        finish = "tool_calls"
                    elif res.token_ids and res.token_ids[-1] == runtime.engine.eos_token_id:
                        finish = "stop"
                    else:
                        finish = "length"

                    msg: Dict[str, Any] = {
                        "role": "assistant",
                        "content": content if (content or not has_tools) else None,
                    }
                    if thinking:
                        msg["reasoning_content"] = thinking
                    if has_tools:
                        msg["tool_calls"] = parser.tool_calls

                    pp_tps = res.prefill_tokens / max(res.prefill_time_s, 1e-9)
                    tg_tps = res.decode_tokens / max(res.decode_time_s, 1e-9) if res.decode_tokens > 0 else 0.0
                    print(
                        f"[{time.strftime('%H:%M:%S')}] DONE prompt={len(full_ids)} {cache_note} "
                        f"gen={len(res.token_ids)} tools={len(parser.tool_calls)} "
                        f"PP={pp_tps:.0f} TG={tg_tps:.1f} tok/s TTFT={res.ttft_s*1000:.0f}ms",
                        flush=True,
                    )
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
                            "prompt_tokens_details": {"cached_tokens": hit_len},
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

                    client_gone = False

                    def send_sse(obj: Dict[str, Any]):
                        nonlocal client_gone
                        if client_gone:
                            return
                        try:
                            line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(line)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            client_gone = True

                    # Initial role chunk
                    send_sse({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    })

                    def on_tokens(new_toks: List[int]):
                        if client_gone:
                            return
                        for delta in parser.feed(new_toks):
                            send_sse({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            })

                    res = runtime.engine.generate_stream(
                        input_ids,
                        max_new_tokens=max_tokens,
                        on_tokens=on_tokens,
                        use_mtp=use_mtp,
                        stop_on_eos=True,
                        prefix_handle=prefix_handle,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                    )

                    for delta in parser.finish():
                        send_sse({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        })

                    has_tools = len(parser.tool_calls) > 0
                    if has_tools:
                        finish = "tool_calls"
                    elif res.token_ids and res.token_ids[-1] == runtime.engine.eos_token_id:
                        finish = "stop"
                    else:
                        finish = "length"

                    pp_tps = res.prefill_tokens / max(res.prefill_time_s, 1e-9)
                    tg_tps = res.decode_tokens / max(res.decode_time_s, 1e-9) if res.decode_tokens > 0 else 0.0
                    usage_obj = {
                        "prompt_tokens": len(full_ids),
                        "completion_tokens": len(res.token_ids),
                        "total_tokens": len(full_ids) + len(res.token_ids),
                        "prompt_tokens_details": {"cached_tokens": hit_len},
                    }
                    timings_obj = {
                        "ttft_ms": round(res.ttft_s * 1000.0, 2),
                        "prefill_tok_s": round(pp_tps, 2),
                        "decode_tok_s": round(tg_tps, 2),
                        "mean_accepted_tokens": round(res.mean_accepted_tokens, 3) if res.mean_accepted_tokens else 1.0,
                        "prefix_cache_hit_tokens": hit_len,
                    }

                    final_chunk: Dict[str, Any] = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        "timings": timings_obj,
                    }
                    if not include_usage:
                        final_chunk["usage"] = usage_obj
                    send_sse(final_chunk)

                    if include_usage:
                        send_sse({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": usage_obj,
                        })

                    if not client_gone:
                        try:
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            pass
                    self.close_connection = True
                    print(
                        f"[{time.strftime('%H:%M:%S')}] STREAM prompt={len(full_ids)} {cache_note} "
                        f"gen={len(res.token_ids)} tools={len(parser.tool_calls)} "
                        f"temp={temperature:.2f} top_p={top_p:.2f} "
                        f"PP={pp_tps:.0f} TG={tg_tps:.1f} tok/s TTFT={res.ttft_s*1000:.0f}ms",
                        flush=True,
                    )

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Inkling-2-Mini OpenAI/OpenCode Metal HTTP Server")
    ap.add_argument("--model", default="models/Inkling-2-Mini")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-seq-len", type=int, default=40960)
    ap.add_argument("--prefill-chunk", type=int, default=2048)
    ap.add_argument("--effort", default="low", help="Default thinking effort (none|minimal|low|medium|high)")
    ap.add_argument("--default-temp", type=float, default=0.7, help="Default sampling temperature (never greedy; <=0 falls back here)")
    ap.add_argument("--default-top-p", type=float, default=0.95, help="Default nucleus top_p")
    args = ap.parse_args()

    runtime = EngineRuntime(
        args.model,
        max_seq_len=args.max_seq_len,
        prefill_chunk=args.prefill_chunk,
        default_effort=args.effort,
        default_temperature=args.default_temp,
        default_top_p=args.default_top_p,
    )
    print(
        f"Inkling-2-Mini Metal Server ready on http://{args.host}:{args.port} "
        f"(loaded in {runtime.load_time_s:.2f}s, chunk={args.prefill_chunk}, "
        f"effort={args.effort}, temp={runtime.default_temperature}, top_p={runtime.default_top_p}, "
        f"MTP={'ON' if runtime.engine.supports_mtp else 'OFF'})",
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
