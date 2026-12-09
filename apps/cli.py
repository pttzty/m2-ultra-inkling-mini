#!/usr/bin/env python3
"""
Interactive & single-shot CLI for the native Apple Silicon Metal engine
running thinkingmachines/Inkling-2-Mini (with native DFlash 2 / DSpark
speculative decoding and Hybrid Prefix Cache).

Usage:
  python apps/cli.py --prompt "Write a Python binary search." --max-tokens 256
  python apps/cli.py --effort low          # Interactive multi-turn chat
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from transformers import AutoTokenizer

from engines.metal_engine import MetalInklingEngine

SPECIAL_RE = re.compile(
    r"<\|(?:message_model|message_user|message_system|message_tool|"
    r"content_text|content_thinking|end_message|content_model_end_sampling)\|>"
)


def format_chat_ids(tokenizer, messages: List[dict], effort: str) -> List[int]:
    if tokenizer.chat_template:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
    else:
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "
    return tokenizer.encode(text, add_special_tokens=False)


def parse_model_output(raw: str) -> Tuple[str, str]:
    """Split raw Inkling-2 output into (reasoning_content, visible_content)."""
    thinking_parts = re.findall(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", raw, flags=re.S)
    text_parts = re.findall(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", raw, flags=re.S)
    thinking = "\n".join(p.strip() for p in thinking_parts if p.strip())
    if text_parts:
        content = "".join(text_parts).strip()
    else:
        content = SPECIAL_RE.sub("", raw).strip()
    return thinking, content


def run_once(
    engine: MetalInklingEngine,
    tokenizer,
    token_ids: List[int],
    max_tokens: int,
    use_mtp: bool,
    prefix_handle=None,
    suffix_ids: Optional[List[int]] = None,
    show_raw: bool = False,
) -> Tuple[str, dict]:
    generated_ids: List[int] = []
    printed_len = 0

    def on_tokens(new_toks: List[int]):
        nonlocal printed_len
        generated_ids.extend(new_toks)
        decoded = tokenizer.decode(generated_ids, skip_special_tokens=(not show_raw))
        if len(decoded) > printed_len:
            sys.stdout.write(decoded[printed_len:])
            sys.stdout.flush()
            printed_len = len(decoded)

    input_ids = suffix_ids if (prefix_handle is not None and suffix_ids is not None) else token_ids
    res = engine.generate_stream(
        input_ids,
        max_new_tokens=max_tokens,
        on_tokens=on_tokens,
        use_mtp=use_mtp,
        stop_on_eos=True,
        prefix_handle=prefix_handle,
    )
    sys.stdout.write("\n")
    sys.stdout.flush()

    raw_text = tokenizer.decode(res.token_ids, skip_special_tokens=False)
    pp_tps = res.prefill_tokens / max(res.prefill_time_s, 1e-9)
    tg_tps = res.decode_tokens / max(res.decode_time_s, 1e-9) if res.decode_tokens > 0 else 0.0
    mem = engine.get_memory_stats()
    stats = {
        "prefill_tokens": res.prefill_tokens,
        "decode_tokens": len(res.token_ids),
        "ttft_ms": res.ttft_s * 1000.0,
        "prefill_tok_s": pp_tps,
        "decode_tok_s": tg_tps,
        "mean_acc": res.mean_accepted_tokens,
        "gpu_gb": mem["gpu_active_gb"],
    }
    return raw_text, stats


def print_stats(stats: dict, use_mtp: bool, cached_prefix: int = 0):
    mtp_str = f" | MTP acc={stats['mean_acc']:.2f}" if (use_mtp and stats["mean_acc"]) else " | MTP=OFF"
    pc_str = f" | prefix_hit={cached_prefix}" if cached_prefix > 0 else ""
    print(
        f"[stats] PP={stats['prefill_tok_s']:.1f} tok/s ({stats['prefill_tokens']} tok, "
        f"TTFT={stats['ttft_ms']:.1f} ms) | TG={stats['decode_tok_s']:.2f} tok/s "
        f"({stats['decode_tokens']} tok){mtp_str}{pc_str} | GPU={stats['gpu_gb']:.2f} GB",
        file=sys.stderr,
    )


def main():
    ap = argparse.ArgumentParser(description="Inkling-2-Mini M2 Ultra Metal CLI")
    ap.add_argument("--model", default="models/Inkling-2-Mini", help="Path to Inkling-2-Mini weights")
    ap.add_argument("--prompt", default=None, help="Single-shot chat prompt")
    ap.add_argument("--raw-prompt", default=None, help="Single-shot raw text prompt (no chat template)")
    ap.add_argument("--system", default=None, help="Optional system prompt")
    ap.add_argument("--effort", default="none", help="Thinking effort: none|minimal|low|medium|high|0.0..0.99")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max tokens to generate")
    ap.add_argument("--max-seq-len", type=int, default=40960, help="KV cache max sequence length")
    ap.add_argument("--no-mtp", action="store_true", help="Disable speculative decoding (DFlash 2 / DSpark)")
    ap.add_argument("--show-raw", action="store_true", help="Show raw special tokens while streaming")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    engine = MetalInklingEngine(
        model_dir=args.model,
        max_seq_len=args.max_seq_len,
        prefill_chunk=2048,
    )
    use_mtp = (not args.no_mtp) and engine.supports_mtp
    print(
        f"Loaded Inkling-2-Mini Metal Engine in {time.perf_counter() - t0:.2f}s "
        f"(MTP={'ON' if use_mtp else 'OFF'}, max_seq={args.max_seq_len})",
        file=sys.stderr,
    )

    if args.raw_prompt is not None:
        toks = tokenizer.encode(args.raw_prompt, add_special_tokens=False)
        _, stats = run_once(engine, tokenizer, toks, args.max_tokens, use_mtp, show_raw=args.show_raw)
        print_stats(stats, use_mtp)
        return

    if args.prompt is not None:
        msgs = []
        if args.system:
            msgs.append({"role": "system", "content": args.system})
        msgs.append({"role": "user", "content": args.prompt})
        toks = format_chat_ids(tokenizer, msgs, args.effort)
        _, stats = run_once(engine, tokenizer, toks, args.max_tokens, use_mtp, show_raw=args.show_raw)
        print_stats(stats, use_mtp)
        return

    # Interactive multi-turn REPL with automatic Hybrid Prefix Cache reuse
    messages: List[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    cached_ids: List[int] = []
    prefix_handle = None

    print("Interactive Inkling-2-Mini CLI. Commands: /reset, /mtp, /quit", file=sys.stderr)
    while True:
        try:
            user_text = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.", file=sys.stderr)
            break
        if not user_text:
            continue
        if user_text in ("/quit", "/exit"):
            break
        if user_text == "/reset":
            messages = [{"role": "system", "content": args.system}] if args.system else []
            cached_ids = []
            prefix_handle = None
            engine.reset_cache()
            print("[reset] Conversation & KV cache cleared.", file=sys.stderr)
            continue
        if user_text == "/mtp":
            use_mtp = (not use_mtp) and engine.supports_mtp
            print(f"[mtp] Speculative decoding is now {'ON' if use_mtp else 'OFF'}.", file=sys.stderr)
            continue

        messages.append({"role": "user", "content": user_text})
        full_ids = format_chat_ids(tokenizer, messages, args.effort)

        sys.stdout.write("Assistant> ")
        sys.stdout.flush()

        # Check Hybrid Prefix Cache hit
        hit_len = 0
        if prefix_handle is not None and len(cached_ids) > 0 and full_ids[: len(cached_ids)] == cached_ids:
            suffix = full_ids[len(cached_ids) :]
            if len(suffix) > 0:
                hit_len = len(cached_ids)
                raw_text, stats = run_once(
                    engine, tokenizer, full_ids, args.max_tokens, use_mtp,
                    prefix_handle=prefix_handle, suffix_ids=suffix, show_raw=args.show_raw
                )
            else:
                raw_text, stats = run_once(
                    engine, tokenizer, full_ids, args.max_tokens, use_mtp, show_raw=args.show_raw
                )
        else:
            raw_text, stats = run_once(
                engine, tokenizer, full_ids, args.max_tokens, use_mtp, show_raw=args.show_raw
            )

        print_stats(stats, use_mtp, cached_prefix=hit_len)
        thinking, content = parse_model_output(raw_text)
        asst_msg = {"role": "assistant", "content": content}
        if thinking:
            asst_msg["reasoning_content"] = thinking
        messages.append(asst_msg)

        # Prepare prefix cache for the completed conversation turn (for instant next-turn TTFT!)
        turn_ids = format_chat_ids(tokenizer, messages, args.effort)
        if len(turn_ids) <= args.max_seq_len - 512:
            prefix_handle = engine.prepare_prefix_cache(turn_ids)
            cached_ids = turn_ids


if __name__ == "__main__":
    main()
