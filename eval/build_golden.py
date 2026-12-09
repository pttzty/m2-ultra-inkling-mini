"""Phase 0: Build immutable prompts, golden references, and SHA-256 checksums."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.abspath("."))
from engines.mlx_baseline import MLXBaselineEngine


EVAL_DIR = Path("eval")
GOLDEN_DIR = EVAL_DIR / "golden"


def format_chat(tokenizer, user_text: str, reasoning_effort: str = "none") -> List[int]:
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort
    )
    prompt = prompt + "<|message_model|><|content_text|>"
    return tokenizer.encode(prompt, add_special_tokens=False)


def build_haystack_corpus(tokenizer) -> List[int]:
    """Deterministic realistic technical/engineering corpus for exact-length long context tests."""
    paragraphs = [
        (
            "In distributed systems engineering, consensus protocols such as Raft and Paxos "
            "separate leader election from log replication to maintain linearizability across "
            "asynchronous networks. Each state machine replica applies committed entries in "
            "strictly increasing index order, persisting term metadata before acknowledging votes.\n\n"
        ),
        (
            "Modern GPU memory hierarchies rely on coalesced global loads, banked shared memory, "
            "and warp-level matrix multiply-accumulate instructions. When memory bandwidth bounds "
            "single-token decoding, fusing elementwise normalization, gating, and quantized weight "
            "dequantization avoids round-tripping intermediate activations to DRAM.\n\n"
        ),
        (
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    intervals.sort(key=lambda pair: pair[0])\n"
            "    merged = [intervals[0]]\n"
            "    for start, end in intervals[1:]:\n"
            "        prev_start, prev_end = merged[-1]\n"
            "        if start <= prev_end:\n"
            "            merged[-1] = (prev_start, max(prev_end, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n\n"
        ),
        (
            "Compilers transform high-level intermediate representations through static single "
            "assignment passes, loop-invariant code motion, dead code elimination, and graph "
            "coloring register allocation. On vector architectures, instruction scheduling hides "
            "load-to-use latency by interleaving independent arithmetic chains.\n\n"
        ),
        (
            "Numeric stability in softmax and layer normalization requires subtracting the row "
            "maximum before exponentiation and accumulating variances in single precision. "
            "Online FlashAttention tiles the key-value sequence in SRAM, rescaling running "
            "accumulators whenever a new tile increases the maximum attention logit.\n\n"
        ),
        (
            "struct RingBuffer {\n"
            "    uint32_t capacity;\n"
            "    uint32_t head = 0;\n"
            "    uint32_t count = 0;\n"
            "    std::vector<float> storage;\n"
            "    void push(float v) {\n"
            "        storage[head] = v;\n"
            "        head = (head + 1) % capacity;\n"
            "        if (count < capacity) ++count;\n"
            "    }\n"
            "};\n\n"
        ),
    ]
    # Build varied numbered sections so tokens aren't identically repeating
    chunks = []
    for i in range(900):
        p = paragraphs[i % len(paragraphs)]
        chunks.append(f"### Section {i:04d} (rev {(i * 37) % 997})\n{p}")
    full_text = "".join(chunks)
    return tokenizer.encode(full_text, add_special_tokens=False)


def build_exact_niah_prompt(
    tokenizer, corpus_ids: List[int], target_len: int, needle_code: str, seed_offset: int
) -> List[int]:
    """Construct a prompt of EXACT token length `target_len` with a needle planted near the start
    (well outside 1024 sliding window for lengths >= 2048) and a direct retrieval question at the end.
    Disable long thinking via assistant prefill so recall appears immediately within 32 tokens.
    """
    prefix_text = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Read the following technical archive carefully. "
        "Near the beginning there is a secret authorization code. Remember it.\n\n"
    )
    needle_text = (
        f"\n[CONFIDENTIAL RECORD] The secret authorization code for Archive-{target_len} is: "
        f"{needle_code}. Do not confuse it with any section numbers.\n\n"
    )
    suffix_text = (
        f"\n\nBased on the confidential record near the beginning of the archive above, "
        f"what is the exact secret authorization code for Archive-{target_len}? "
        f"Reply with ONLY the code and nothing else.<|end_message|>"
        f"<|message_model|><|content_text|>"
    )

    p_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    n_ids = tokenizer.encode(needle_text, add_special_tokens=False)
    s_ids = tokenizer.encode(suffix_text, add_special_tokens=False)

    # Plant needle around token ~100 (after ~60 filler tokens)
    lead_filler = 60
    remaining = target_len - len(p_ids) - lead_filler - len(n_ids) - len(s_ids)
    assert remaining > 0, f"target_len {target_len} too small"

    start_idx = (seed_offset * 97) % max(1, len(corpus_ids) - (lead_filler + remaining + 100))
    fill1 = corpus_ids[start_idx : start_idx + lead_filler]
    fill2 = corpus_ids[start_idx + lead_filler : start_idx + lead_filler + remaining]
    ids = p_ids + fill1 + n_ids + fill2 + s_ids
    assert len(ids) == target_len, f"Expected {target_len}, got {len(ids)}"
    return ids


def build_exact_coding_prompt(tokenizer, corpus_ids: List[int], target_len: int, question: str) -> List[int]:
    prefix_text = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Here is a codebase context:\n\n"
    )
    suffix_text = (
        f"\n\nTask: {question}<|end_message|><|message_model|><|content_text|>"
    )
    p_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    s_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
    rem = target_len - len(p_ids) - len(s_ids)
    assert rem > 0
    ids = p_ids + corpus_ids[:rem] + s_ids
    assert len(ids) == target_len
    return ids


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading MLX baseline engine...")
    engine = MLXBaselineEngine("./models/Inkling-2-Mini", prefill_chunk=1024)
    tok = engine.tokenizer

    print("Building deterministic corpus...")
    corpus_ids = build_haystack_corpus(tok)
    print(f"Corpus length: {len(corpus_ids)} tokens")
    assert len(corpus_ids) > 70000

    # --- Gate 1 prompts (short/medium) ---
    gate1_texts = [
        "Explain the difference between L1 cache and unified memory bandwidth on Apple Silicon in three concise bullet points.",
        "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq.",
        "Solve step by step: If 3x + 7 = 28 and 2y - x = 5, what is x^2 + y^2?",
        "Translate into idiomatic Chinese: 'Premature optimization is the root of all evil, yet mechanical sympathy separates fast kernels from slow ones.'",
        "Given a JSON schema for a calendar event with title, start_iso, end_iso, and attendees list, output a valid JSON tool call to schedule a 30-minute design review.",
    ]
    gate1_prompts = []
    for idx, txt in enumerate(gate1_texts):
        ids = format_chat(tok, txt)
        gate1_prompts.append({"id": f"g1_{idx}", "text": txt, "token_ids": ids})

    # --- Gate 2 prompts (5 canonical greedy generation prompts, 192 tokens each) ---
    gate2_specs = [
        (
            "python_algo",
            "Write a complete, well-commented Python 3 implementation of an LRU Cache with O(1) get and put using a doubly linked list and hash map, plus a short self-test.",
        ),
        (
            "cpp_metal",
            "Write an Apple Metal compute shader (.metal) that computes row-wise RMSNorm on a BF16 matrix with FP32 accumulation using simd_sum and threadgroup memory.",
        ),
        (
            "math_reasoning",
            "Prove why the sum of the first n odd positive integers equals n^2, and then compute the exact sum of all odd integers between 101 and 999 inclusive.",
        ),
        (
            "tool_json",
            "You are a coding agent with tools `read_file(path, start_line, end_line)`, `grep(pattern, dir)`, and `run_tests(suite)`. Output a JSON array of 3 sequential tool calls to diagnose and verify a failing test in `tests/test_router.py`.",
        ),
        (
            "chinese_qa",
            "请用中文详细解释混合专家模型（MoE）在单机推理时为什么主要是显存带宽受限（Memory-Bandwidth Bound），以及投机解码（Speculative Decoding）为什么能显著提升解码吞吐。",
        ),
    ]
    gate2_prompts = []
    for name, txt in gate2_specs:
        ids = format_chat(tok, txt, reasoning_effort="none")
        gate2_prompts.append({"id": name, "text": txt, "token_ids": ids, "max_new_tokens": 192})

    # --- Gate 3 cases (sliding window & long context boundaries + NIAH) ---
    gate3_lengths = [
        (1020, "COBALT-7391-QUARTZ"),
        (1025, "AMBER-4826-FALCON"),
        (2048, "ZEPHYR-9154-ORBIT"),
        (8192, "CRIMSON-6042-PRISM"),
        (32768, "TITAN-8473-VECTOR"),
    ]
    gate3_cases = []
    for i, (length, needle) in enumerate(gate3_lengths):
        ids = build_exact_niah_prompt(tok, corpus_ids, length, needle, seed_offset=i + 1)
        gate3_cases.append(
            {
                "id": f"len_{length}",
                "length": length,
                "needle": needle,
                "token_ids": ids,
                "max_new_tokens": 32,
            }
        )

    # --- Gate 4 prompts (MTP exactness, greedy 128 tokens) ---
    gate4_prompts = [
        {"id": "mtp_code", "token_ids": gate2_prompts[0]["token_ids"], "max_new_tokens": 128},
        {"id": "mtp_metal", "token_ids": gate2_prompts[1]["token_ids"], "max_new_tokens": 128},
        {"id": "mtp_chinese", "token_ids": gate2_prompts[4]["token_ids"], "max_new_tokens": 128},
    ]

    # --- Gate 5 cases (Prefix Cache consistency: 16K+2K and 32K+2K) ---
    gate5_cases = []
    for prefix_len, suffix_len, tag in [(16384, 2048, "16k_plus_2k"), (32768, 2048, "32k_plus_2k")]:
        total = prefix_len + suffix_len
        full_ids = build_exact_coding_prompt(
            tok,
            corpus_ids,
            total,
            "Summarize the RingBuffer and merge_intervals utilities above and suggest one bug fix.",
        )
        gate5_cases.append(
            {
                "id": tag,
                "prefix_len": prefix_len,
                "suffix_len": suffix_len,
                "prefix_ids": full_ids[:prefix_len],
                "suffix_ids": full_ids[prefix_len:],
            }
        )

    # --- Benchmark suite S1, S2, S3, S4 ---
    s1_ids = build_exact_coding_prompt(
        tok,
        corpus_ids,
        512,
        "Write an optimized Python implementation of A* pathfinding on a 2D weighted grid with diagonal movement.",
    )
    # S2: ~2K real code context (use actual mlx_lm/models/inkling2/layers.py source!)
    import inspect
    import mlx_lm.models.inkling2.layers as ref_layers

    real_code = inspect.getsource(ref_layers)
    s2_prefix = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Review the following Python/MLX transformer implementation:\n```python\n"
    )
    s2_suffix = (
        "\n```\nRefactor `DynamicShortConvolution` and `SoftcappedSwiGLU` into a clean, well-typed "
        "Python module with detailed docstrings and unit tests.<|end_message|>"
        "<|message_model|><|content_text|>"
    )
    p2 = tok.encode(s2_prefix, add_special_tokens=False)
    s2 = tok.encode(s2_suffix, add_special_tokens=False)
    code_ids = tok.encode(real_code, add_special_tokens=False)
    s2_ids = p2 + code_ids[: 2048 - len(p2) - len(s2)] + s2
    assert len(s2_ids) == 2048

    # S3: 32K prefix + 2K new tool output -> generate 256 tokens
    s3_full = build_exact_coding_prompt(
        tok,
        corpus_ids,
        32768 + 2048,
        "Based on the newly appended tool output, write a complete patch and test plan.",
    )
    s3_prefix_ids = s3_full[:32768]
    s3_suffix_ids = s3_full[32768:]

    # S4: 32K cold prefill -> generate 32 tokens
    s4_ids = build_exact_coding_prompt(
        tok,
        corpus_ids[1000:],
        32768,
        "Provide a concise 3-line executive summary of the architecture notes above.",
    )

    prompts_doc = {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "unpadded_vocab_size": 200058,
        "eos_token_id": engine.eos_token_id,
        "gate1_prompts": gate1_prompts,
        "gate2_prompts": gate2_prompts,
        "gate3_cases": gate3_cases,
        "gate4_prompts": gate4_prompts,
        "gate5_cases": gate5_cases,
        "bench_suite": {
            "S1": {"prompt_ids": s1_ids, "max_new_tokens": 256},
            "S2": {"prompt_ids": s2_ids, "max_new_tokens": 512},
            "S3": {
                "prefix_ids": s3_prefix_ids,
                "suffix_ids": s3_suffix_ids,
                "max_new_tokens": 256,
            },
            "S4": {"prompt_ids": s4_ids, "max_new_tokens": 32},
        },
    }
    with open(EVAL_DIR / "prompts.json", "w") as f:
        json.dump(prompts_doc, f)
    print(f"Wrote {EVAL_DIR / 'prompts.json'}")

    # ================= GENERATE GOLDEN OUTPUTS =================
    print("\n--- Generating Gate 1 Golden Logits & Checkpoints ---")
    g1_npz: Dict[str, np.ndarray] = {}
    g1_summary = []
    for idx, p in enumerate(gate1_prompts):
        t0 = time.perf_counter()
        logits, ckpts = engine.prefill_logits(p["token_ids"], capture_checkpoints=(idx == 0))
        dt = time.perf_counter() - t0
        g1_npz[f"{p['id']}_logits"] = logits.astype(np.float32)
        if ckpts:
            for ck, cv in ckpts.items():
                g1_npz[f"{p['id']}_{ck}"] = cv.astype(np.float32)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        top10_ids = np.argsort(-logits)[:10].tolist()
        top10_probs = probs[top10_ids].tolist()
        g1_summary.append(
            {
                "id": p["id"],
                "len": len(p["token_ids"]),
                "top1_id": top10_ids[0],
                "top1_str": tok.decode([top10_ids[0]]),
                "top10_ids": top10_ids,
                "top10_probs": top10_probs,
            }
        )
        print(f"  {p['id']} (len={len(p['token_ids'])}): top1={top10_ids[0]} ({tok.decode([top10_ids[0]])!r}) [{dt:.2f}s]")
    np.savez(GOLDEN_DIR / "golden_gate1.npz", **g1_npz)
    with open(GOLDEN_DIR / "golden_gate1.json", "w") as f:
        json.dump(g1_summary, f, indent=2, ensure_ascii=False)

    print("\n--- Generating Gate 2 Golden Greedy Outputs (5 x 192 tokens) ---")
    g2_out = []
    for p in gate2_prompts:
        res = engine.generate_greedy(p["token_ids"], p["max_new_tokens"], use_mtp=False, stop_on_eos=False)
        text = tok.decode(res.token_ids)
        tok_s = res.decode_tokens / res.decode_time_s if res.decode_time_s > 0 else 0
        print(f"  {p['id']}: {len(res.token_ids)} toks ({tok_s:.1f} tok/s) | preview: {text[:100]!r}")
        g2_out.append(
            {
                "id": p["id"],
                "token_ids": res.token_ids,
                "text": text,
            }
        )
    with open(GOLDEN_DIR / "golden_gate2.json", "w") as f:
        json.dump(g2_out, f, indent=2, ensure_ascii=False)

    print("\n--- Generating Gate 3 Golden Long-Context Logits & NIAH ---")
    g3_npz: Dict[str, np.ndarray] = {}
    g3_out = []
    for c in gate3_cases:
        t0 = time.perf_counter()
        cache = engine.model.make_cache()
        first_logits_mx = engine._prefill_into_cache(c["token_ids"], cache)
        logits = np.array(first_logits_mx)
        res = engine._decode_loop(
            cache, first_logits_mx, c["max_new_tokens"], 0.0, len(c["token_ids"]), False
        )
        del cache
        engine.reset_cache()
        dt = time.perf_counter() - t0
        text = tok.decode(res.token_ids)
        found = c["needle"] in text
        g3_npz[f"{c['id']}_logits"] = logits.astype(np.float32)
        g3_out.append(
            {
                "id": c["id"],
                "length": c["length"],
                "needle": c["needle"],
                "top1_id": int(np.argmax(logits)),
                "token_ids": res.token_ids,
                "text": text,
                "needle_recalled": found,
            }
        )
        print(f"  {c['id']}: needle={c['needle']} recalled={found} | out={text[:60]!r} [{dt:.1f}s]")
        assert found, f"Golden model FAILED NIAH on {c['id']}! Output was: {text!r}"
    np.savez(GOLDEN_DIR / "golden_gate3.npz", **g3_npz)
    with open(GOLDEN_DIR / "golden_gate3.json", "w") as f:
        json.dump(g3_out, f, indent=2, ensure_ascii=False)

    print("\n--- Generating Gate 5 Golden Cold Logits (16K+2K and 32K+2K) ---")
    g5_npz: Dict[str, np.ndarray] = {}
    g5_meta = []
    for c in gate5_cases:
        full_ids = c["prefix_ids"] + c["suffix_ids"]
        t0 = time.perf_counter()
        cold_logits, _ = engine.prefill_logits(full_ids, capture_checkpoints=False)
        inc_logits = engine.incremental_logits(c["prefix_ids"], c["suffix_ids"])
        dt = time.perf_counter() - t0
        cos = float(np.dot(cold_logits, inc_logits) / (np.linalg.norm(cold_logits) * np.linalg.norm(inc_logits)))
        g5_npz[f"{c['id']}_cold_logits"] = cold_logits.astype(np.float32)
        g5_meta.append(
            {
                "id": c["id"],
                "cold_top1": int(np.argmax(cold_logits)),
                "baseline_inc_top1": int(np.argmax(inc_logits)),
                "baseline_inc_cos": cos,
            }
        )
        print(f"  {c['id']}: cold_top1={np.argmax(cold_logits)} inc_top1={np.argmax(inc_logits)} cos={cos:.6f} [{dt:.1f}s]")
    np.savez(GOLDEN_DIR / "golden_gate5.npz", **g5_npz)
    with open(GOLDEN_DIR / "golden_gate5.json", "w") as f:
        json.dump(g5_meta, f, indent=2)

    print("\nGolden reference generation complete!")


if __name__ == "__main__":
    main()
