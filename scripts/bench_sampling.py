"""Benchmark & verify exact stochastic sampling (e.g., temp=0.7, top_p=0.95)
with native Metal DFlash 2 + 100% lossless Leviathan Speculative Rejection Sampling.

Reads prompts (read-only) from eval/prompts.json so numbers are 100% apples-to-apples
with the immutable Greedy benchmark suite!
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from transformers import AutoTokenizer
from engines.metal_engine import MetalInklingEngine


def run_bench(
    engine: MetalInklingEngine,
    prompts_doc: dict,
    tokenizer,
    temperature: float,
    top_p: float,
    seeds: list[int],
    scenarios: list[str],
    check_sanity: bool = True,
):
    print(f"\n================ SAMPLING BENCHMARK (temp={temperature}, top_p={top_p}, seeds={seeds}) ================")

    if check_sanity:
        print("\n[1] Near-zero temperature parity check (temp=1e-4, top_p=1.0 vs Greedy):")
        g4_code = next(c for c in prompts_doc["gate4_prompts"] if c["id"] == "mtp_code")
        toks = g4_code["token_ids"]
        r_g = engine.generate_greedy(toks, 64, use_mtp=False)
        r_s0 = engine.generate_sampled(toks, 64, use_mtp=False, temperature=1e-4, top_p=1.0, seed=42)
        r_s1 = engine.generate_sampled(toks, 64, use_mtp=True, temperature=1e-4, top_p=1.0, seed=42)
        match_no = sum(a == b for a, b in zip(r_g.token_ids, r_s0.token_ids))
        match_mtp = sum(a == b for a, b in zip(r_g.token_ids, r_s1.token_ids))
        print(f"    no-MTP vs greedy : {match_no}/64 exact match")
        print(f"    MTP    vs greedy : {match_mtp}/64 exact match (mean_acc={r_s1.mean_accepted_tokens:.2f})")

        print(f"\n[2] Quality preview at temp={temperature}, top_p={top_p} (mtp_code, 96 tokens):")
        r_q0 = engine.generate_sampled(toks, 96, use_mtp=False, temperature=temperature, top_p=top_p, seed=42)
        r_q1 = engine.generate_sampled(toks, 96, use_mtp=True, temperature=temperature, top_p=top_p, seed=42)
        tps_q0 = r_q0.decode_tokens / r_q0.decode_time_s
        tps_q1 = r_q1.decode_tokens / r_q1.decode_time_s
        print(f"    no-MTP : {tps_q0:6.2f} tok/s | text={tokenizer.decode(r_q0.token_ids[:40])!r}")
        print(f"    MTP    : {tps_q1:6.2f} tok/s (mean_acc={r_q1.mean_accepted_tokens:.2f}) | text={tokenizer.decode(r_q1.token_ids[:40])!r}")

    suite = prompts_doc["bench_suite"]

    def measure_sampled(label: str, run_seed_fn):
        # 1 warmup run
        run_seed_fn(999)
        dec_tps = []
        accs = []
        for sd in seeds:
            r = run_seed_fn(sd)
            dec_tps.append(r.decode_tokens / r.decode_time_s if r.decode_time_s > 0 else 0.0)
            if r.mean_accepted_tokens is not None:
                accs.append(r.mean_accepted_tokens)
        med_tps = statistics.median(dec_tps)
        mean_tps = statistics.mean(dec_tps)
        acc_s = f" | mean_acc={statistics.mean(accs):.2f} (runs={[round(a,2) for a in accs]})" if accs else ""
        runs_s = [round(x, 2) for x in dec_tps]
        print(f"  {label:20s}: median={med_tps:6.2f} tok/s (mean={mean_tps:6.2f}, runs={runs_s}){acc_s}")
        return {"median_tps": med_tps, "mean_tps": mean_tps, "runs_tps": dec_tps, "runs_acc": accs}

    results = {}
    if "code" in scenarios:
        g4_code = next(c for c in prompts_doc["gate4_prompts"] if c["id"] == "mtp_code")
        results["code_no_mtp"] = measure_sampled(
            "mtp_code (no MTP)",
            lambda sd: engine.generate_sampled(g4_code["token_ids"], 256, use_mtp=False, temperature=temperature, top_p=top_p, seed=sd),
        )
        results["code_mtp"] = measure_sampled(
            "mtp_code (DFlash2)",
            lambda sd: engine.generate_sampled(g4_code["token_ids"], 256, use_mtp=True, temperature=temperature, top_p=top_p, seed=sd),
        )

    if "S1" in scenarios:
        s1 = suite["S1"]
        results["S1_no_mtp"] = measure_sampled(
            "S1 (no MTP)",
            lambda sd: engine.generate_sampled(s1["prompt_ids"], s1["max_new_tokens"], use_mtp=False, temperature=temperature, top_p=top_p, seed=sd),
        )
        results["S1_mtp"] = measure_sampled(
            "S1 (DFlash2)",
            lambda sd: engine.generate_sampled(s1["prompt_ids"], s1["max_new_tokens"], use_mtp=True, temperature=temperature, top_p=top_p, seed=sd),
        )

    if "S2" in scenarios:
        s2 = suite["S2"]
        results["S2_no_mtp"] = measure_sampled(
            "S2 (no MTP)",
            lambda sd: engine.generate_sampled(s2["prompt_ids"], s2["max_new_tokens"], use_mtp=False, temperature=temperature, top_p=top_p, seed=sd),
        )
        results["S2_mtp"] = measure_sampled(
            "S2 (DFlash2)",
            lambda sd: engine.generate_sampled(s2["prompt_ids"], s2["max_new_tokens"], use_mtp=True, temperature=temperature, top_p=top_p, seed=sd),
        )

    if "S3" in scenarios:
        s3 = suite["S3"]
        print("  Preparing S3 32K Prefix Cache...")
        ph = engine.prepare_prefix_cache(s3["prefix_ids"])
        results["S3_no_mtp"] = measure_sampled(
            "S3 32K+2K (no MTP)",
            lambda sd: engine.generate_from_prefix_sampled(ph, s3["suffix_ids"], s3["max_new_tokens"], use_mtp=False, temperature=temperature, top_p=top_p, seed=sd),
        )
        results["S3_mtp"] = measure_sampled(
            "S3 32K+2K (DFlash2)",
            lambda sd: engine.generate_from_prefix_sampled(ph, s3["suffix_ids"], s3["max_new_tokens"], use_mtp=True, temperature=temperature, top_p=top_p, seed=sd),
        )
        del ph
        engine.reset_cache()

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--scenarios", default="code,S1,S2,S3")
    ap.add_argument("--seeds", default="42,123,2026")
    ap.add_argument("--no-sanity", action="store_true")
    ap.add_argument("--output-json", default=None)
    args = ap.parse_args()

    prompts_doc = json.loads(Path("eval/prompts.json").read_text())
    tok = AutoTokenizer.from_pretrained("./models/Inkling-2-Mini")
    eng = MetalInklingEngine()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    scenarios = [x.strip() for x in args.scenarios.split(",") if x.strip()]

    res = run_bench(eng, prompts_doc, tok, args.temp, args.top_p, seeds, scenarios, check_sanity=not args.no_sanity)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps({"temp": args.temp, "top_p": args.top_p, "seeds": seeds, "results": res}, indent=2))
        print(f"\nSaved to {args.output_json}")


if __name__ == "__main__":
    main()
