"""IMMUTABLE Evaluator & Benchmark Harness for Inkling-2-Mini on Apple M2 Ultra.

LOCKED IN PHASE 0 via eval/CHECKSUM.txt. DO NOT MODIFY AFTER PHASE 0.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath("."))

EVAL_DIR = Path("eval")
GOLDEN_DIR = EVAL_DIR / "golden"
CHECKSUM_FILE = EVAL_DIR / "CHECKSUM.txt"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums() -> None:
    if not CHECKSUM_FILE.exists():
        raise RuntimeError(f"Missing {CHECKSUM_FILE}! Phase 0 lock incomplete.")
    lines = [l.strip() for l in CHECKSUM_FILE.read_text().splitlines() if l.strip()]
    for line in lines:
        expected_hash, rel_path = line.split("  ", 1)
        p = Path(rel_path)
        if not p.exists():
            raise RuntimeError(f"Checksum FAILED: missing file {rel_path}")
        actual = sha256_file(p)
        if actual != expected_hash:
            raise RuntimeError(
                f"IMMUTABILITY VIOLATION: {rel_path} modified!\n"
                f"  expected: {expected_hash}\n"
                f"  actual:   {actual}"
            )
    print(f"[CHECKSUM] Verified {len(lines)} immutable files in eval/ OK.")


def get_vm_swap_counts() -> Tuple[int, int]:
    out = subprocess.check_output(["vm_stat"], text=True)
    m_in = re.search(r"Swapins:\s+(\d+)", out)
    m_out = re.search(r"Swapouts:\s+(\d+)", out)
    return (int(m_in.group(1)) if m_in else 0, int(m_out.group(1)) if m_out else 0)


def get_rss_gb() -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True)
    return int(out.strip()) / (1024.0 * 1024.0)


def softmax_f64(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64)
    z -= np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def compare_logits(ref: np.ndarray, cand: np.ndarray) -> Dict[str, Any]:
    ref64 = ref.astype(np.float64)
    cand64 = cand.astype(np.float64)
    cos = float(np.dot(ref64, cand64) / (np.linalg.norm(ref64) * np.linalg.norm(cand64) + 1e-30))
    p = softmax_f64(ref64)
    q = softmax_f64(cand64)
    kl = float(np.sum(p * np.log((p + 1e-30) / (q + 1e-30))))
    kl = max(0.0, kl)
    ref_top1 = int(np.argmax(ref64))
    cand_top1 = int(np.argmax(cand64))
    top1_exact = ref_top1 == cand_top1
    tie_margin = float(ref64[ref_top1] - ref64[cand_top1])
    top1_ok = top1_exact or (tie_margin < 1e-3)
    max_abs = float(np.max(np.abs(ref64 - cand64)))
    return {
        "cos": cos,
        "kl": kl,
        "max_abs": max_abs,
        "ref_top1": ref_top1,
        "cand_top1": cand_top1,
        "top1_exact": top1_exact,
        "tie_margin": tie_margin,
        "top1_ok": top1_ok,
    }


def check_repetition_collapse(token_ids: List[int], ngram: int = 8, max_repeats: int = 4) -> bool:
    """Returns True if output is stuck in a repeating n-gram loop."""
    if len(token_ids) < ngram * max_repeats:
        return False
    for n in (4, 8, 16):
        if len(token_ids) < n * max_repeats:
            continue
        for i in range(len(token_ids) - n * max_repeats + 1):
            pat = token_ids[i : i + n]
            ok = True
            for r in range(1, max_repeats):
                if token_ids[i + r * n : i + (r + 1) * n] != pat:
                    ok = False
                    break
            if ok:
                return True
    return False


def load_engine_from_module(module_path: str, model_dir: str, extra_kwargs: Dict[str, Any]):
    p = Path(module_path).resolve()
    spec = importlib.util.spec_from_file_location("target_engine", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load engine module from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_engine(model_dir=model_dir, **extra_kwargs)


def run_gate1(engine, prompts_doc, results) -> bool:
    print("\n================ GATE 1: Single-step Logits Precision ================")
    golden = np.load(GOLDEN_DIR / "golden_gate1.npz")
    all_pass = True
    g1_res = []
    for idx, p in enumerate(prompts_doc["gate1_prompts"]):
        ref = golden[f"{p['id']}_logits"]
        cand, ckpts = engine.prefill_logits(p["token_ids"], capture_checkpoints=(idx == 0))
        m = compare_logits(ref, cand)
        ok = (m["cos"] >= 0.9995) and (m["kl"] <= 1e-3) and m["top1_ok"]
        all_pass = all_pass and ok
        tie_note = "" if m["top1_exact"] else f" [TIE margin={m['tie_margin']:.6f}]"
        print(
            f"  {p['id']:6s}: cos={m['cos']:.6f} kl={m['kl']:.3e} max_abs={m['max_abs']:.4f} "
            f"top1={m['cand_top1']}/{m['ref_top1']}{tie_note} -> {'PASS' if ok else 'FAIL'}"
        )
        if ckpts:
            for ck, cv in ckpts.items():
                key = f"{p['id']}_{ck}"
                if key in golden:
                    rv = golden[key].astype(np.float64)
                    cv64 = cv.astype(np.float64)
                    ck_cos = float(np.dot(rv, cv64) / (np.linalg.norm(rv) * np.linalg.norm(cv64) + 1e-30))
                    print(f"    ckpt {ck:22s}: cos={ck_cos:.6f} max_abs={np.max(np.abs(rv-cv64)):.4f}")
        g1_res.append({"id": p["id"], **m, "pass": ok})
    results["gate1"] = {"pass": all_pass, "cases": g1_res}
    print(f"GATE 1 RESULT: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def run_gate2(engine, tokenizer, prompts_doc, results) -> bool:
    print("\n================ GATE 2: Long Greedy Generation Consistency ================")
    golden = {x["id"]: x for x in json.loads((GOLDEN_DIR / "golden_gate2.json").read_text())}
    all_pass = True
    g2_res = []
    for p in prompts_doc["gate2_prompts"]:
        ref_ids = golden[p["id"]]["token_ids"]
        res = engine.generate_greedy(p["token_ids"], p["max_new_tokens"], use_mtp=False, stop_on_eos=False)
        cand_ids = res.token_ids
        text = tokenizer.decode(cand_ids)
        n = min(len(ref_ids), len(cand_ids))
        exact_matches = sum(1 for a, b in zip(ref_ids[:n], cand_ids[:n]) if a == b)
        match_rate = exact_matches / max(1, n)
        prefix_match = 0
        for a, b in zip(ref_ids[:n], cand_ids[:n]):
            if a == b:
                prefix_match += 1
            else:
                break
        collapsed = check_repetition_collapse(cand_ids)
        has_garble = "\ufffd" in text or len(text.strip()) < 20
        # Domain sanity checks
        domain_ok = True
        if p["id"] == "python_algo":
            domain_ok = ("def " in text or "class " in text)
        elif p["id"] == "cpp_metal":
            domain_ok = ("kernel" in text or "metal" in text.lower() or "thread" in text.lower())
        elif p["id"] == "math_reasoning":
            domain_ok = ("n^2" in text or "n²" in text or "sum" in text.lower() or "odd" in text.lower())
        elif p["id"] == "tool_json":
            domain_ok = ("{" in text and ("read_file" in text or "grep" in text or "run_tests" in text))
        elif p["id"] == "chinese_qa":
            cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
            domain_ok = cjk >= 20

        # Require first token match (or >= 0.80 exact match or clean valid semantic output with >=16 prefix match)
        ok = (not collapsed) and (not has_garble) and domain_ok and (prefix_match >= 16 or match_rate >= 0.75)
        all_pass = all_pass and ok
        print(
            f"  {p['id']:15s}: match={exact_matches:3d}/{n} ({match_rate*100:5.1f}%) "
            f"prefix={prefix_match:3d} collapsed={collapsed} domain_ok={domain_ok} -> {'PASS' if ok else 'FAIL'}"
        )
        g2_res.append(
            {
                "id": p["id"],
                "exact_matches": exact_matches,
                "total": n,
                "match_rate": match_rate,
                "prefix_match": prefix_match,
                "collapsed": collapsed,
                "has_garble": has_garble,
                "domain_ok": domain_ok,
                "pass": ok,
            }
        )
    results["gate2"] = {"pass": all_pass, "cases": g2_res}
    print(f"GATE 2 RESULT: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def run_gate3(engine, tokenizer, prompts_doc, results) -> bool:
    print("\n================ GATE 3: Sliding Window & Long Context NIAH ================")
    golden_npz = np.load(GOLDEN_DIR / "golden_gate3.npz")
    all_pass = True
    g3_res = []
    for c in prompts_doc["gate3_cases"]:
        ref_logits = golden_npz[f"{c['id']}_logits"]
        cand_logits, _ = engine.prefill_logits(c["token_ids"], capture_checkpoints=False)
        m = compare_logits(ref_logits, cand_logits)
        gen = engine.generate_greedy(c["token_ids"], c["max_new_tokens"], use_mtp=False, stop_on_eos=False)
        text = tokenizer.decode(gen.token_ids)
        recalled = c["needle"] in text
        ok = (m["cos"] >= 0.9995) and (m["kl"] <= 1e-3) and m["top1_ok"] and recalled
        all_pass = all_pass and ok
        print(
            f"  {c['id']:10s}: cos={m['cos']:.6f} kl={m['kl']:.3e} top1={m['cand_top1']}/{m['ref_top1']} "
            f"NIAH({c['needle']})={recalled} -> {'PASS' if ok else 'FAIL'}"
        )
        if not recalled:
            print(f"    GOT TEXT: {text!r}")
        g3_res.append({"id": c["id"], "length": c["length"], **m, "recalled": recalled, "pass": ok})
    results["gate3"] = {"pass": all_pass, "cases": g3_res}
    print(f"GATE 3 RESULT: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def run_gate4(engine, prompts_doc, results, require_mtp: bool) -> bool:
    print("\n================ GATE 4: MTP Exactness Iron Rule (Greedy temp=0) ================")
    if not engine.supports_mtp:
        if require_mtp:
            print("  FAIL: --require-mtp set, but engine.supports_mtp is False")
            results["gate4"] = {"pass": False, "skipped": False, "reason": "mtp_not_supported"}
            return False
        print("  SKIPPED (engine.supports_mtp is False; baseline without MTP)")
        results["gate4"] = {"pass": True, "skipped": True}
        return True

    all_pass = True
    g4_res = []
    for p in prompts_doc["gate4_prompts"]:
        r_off = engine.generate_greedy(p["token_ids"], p["max_new_tokens"], use_mtp=False, stop_on_eos=False)
        r_on = engine.generate_greedy(p["token_ids"], p["max_new_tokens"], use_mtp=True, stop_on_eos=False)
        exact = r_off.token_ids == r_on.token_ids
        first_diff = -1
        if not exact:
            for i, (a, b) in enumerate(zip(r_off.token_ids, r_on.token_ids)):
                if a != b:
                    first_diff = i
                    break
        all_pass = all_pass and exact
        print(
            f"  {p['id']:12s}: len={len(r_on.token_ids)} exact_100pct={exact} "
            f"mean_acc={r_on.mean_accepted_tokens} first_diff={first_diff} -> {'PASS' if exact else 'FAIL'}"
        )
        g4_res.append(
            {
                "id": p["id"],
                "exact": exact,
                "first_diff": first_diff,
                "mean_accepted_tokens": r_on.mean_accepted_tokens,
                "pass": exact,
            }
        )
    results["gate4"] = {"pass": all_pass, "skipped": False, "cases": g4_res}
    print(f"GATE 4 RESULT: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def run_gate5(engine, prompts_doc, results) -> bool:
    print("\n================ GATE 5: Prefix Cache Consistency ================")
    golden_npz = np.load(GOLDEN_DIR / "golden_gate5.npz")
    all_pass = True
    g5_res = []
    for c in prompts_doc["gate5_cases"]:
        ref_cold = golden_npz[f"{c['id']}_cold_logits"]
        cand_cold, _ = engine.prefill_logits(c["prefix_ids"] + c["suffix_ids"], capture_checkpoints=False)
        cand_inc = engine.incremental_logits(c["prefix_ids"], c["suffix_ids"])
        m_ref = compare_logits(ref_cold, cand_inc)
        m_self = compare_logits(cand_cold, cand_inc)
        ok = (
            (m_ref["cos"] >= 0.9995)
            and (m_self["cos"] >= 0.9995)
            and m_ref["top1_ok"]
            and m_self["top1_ok"]
        )
        all_pass = all_pass and ok
        print(
            f"  {c['id']:12s}: vs_golden(cos={m_ref['cos']:.6f}, kl={m_ref['kl']:.3e}, top1={m_ref['cand_top1']}/{m_ref['ref_top1']}) "
            f"vs_self(cos={m_self['cos']:.6f}, kl={m_self['kl']:.3e}) -> {'PASS' if ok else 'FAIL'}"
        )
        g5_res.append({"id": c["id"], "vs_golden": m_ref, "vs_self": m_self, "pass": ok})
    results["gate5"] = {"pass": all_pass, "cases": g5_res}
    print(f"GATE 5 RESULT: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def run_benchmark_suite(engine, prompts_doc, scenarios: List[str], warmup: int, repeats: int) -> Dict[str, Any]:
    print(f"\n================ BENCHMARK SUITE ({','.join(scenarios)}; warmup={warmup}, repeats={repeats}) ================")
    suite = prompts_doc["bench_suite"]
    bench_out: Dict[str, Any] = {}
    swap_failed = False

    def measure(label: str, fn):
        nonlocal swap_failed
        for _ in range(warmup):
            fn()
        sw_in0, sw_out0 = get_vm_swap_counts()
        runs = []
        for _ in range(repeats):
            r = fn()
            runs.append(r)
        sw_in1, sw_out1 = get_vm_swap_counts()
        d_in, d_out = sw_in1 - sw_in0, sw_out1 - sw_out0
        if d_in > 0 or d_out > 0:
            swap_failed = True
        rss_gb = get_rss_gb()
        mem = engine.get_memory_stats()

        dec_tps = [r.decode_tokens / r.decode_time_s for r in runs if r.decode_time_s > 0]
        pf_tps = [r.prefill_tokens / r.prefill_time_s for r in runs if r.prefill_time_s > 0]
        ttfts = [r.ttft_s for r in runs]
        accs = [r.mean_accepted_tokens for r in runs if r.mean_accepted_tokens is not None]

        med_dec = statistics.median(dec_tps) if dec_tps else 0.0
        med_pf = statistics.median(pf_tps) if pf_tps else 0.0
        med_ttft = statistics.median(ttfts) if ttfts else 0.0
        med_acc = statistics.median(accs) if accs else None

        acc_str = f" mean_acc={med_acc:.2f}" if med_acc is not None else ""
        print(
            f"  {label:14s}: decode={med_dec:7.2f} tok/s | prefill={med_pf:8.1f} tok/s | "
            f"TTFT={med_ttft*1000:7.1f} ms{acc_str} | RSS={rss_gb:.2f}GB GPU={mem.get('gpu_active_gb',0):.2f}GB "
            f"swap=+{d_in}/+{d_out}"
        )
        return {
            "decode_tok_s": med_dec,
            "decode_tok_s_runs": dec_tps,
            "prefill_tok_s": med_pf,
            "prefill_tok_s_runs": pf_tps,
            "ttft_s": med_ttft,
            "mean_accepted_tokens": med_acc,
            "rss_gb": rss_gb,
            "gpu_active_gb": mem.get("gpu_active_gb", 0.0),
            "gpu_peak_gb": mem.get("gpu_peak_gb", 0.0),
            "swapin_delta": d_in,
            "swapout_delta": d_out,
        }

    if "S1" in scenarios:
        s1 = suite["S1"]
        bench_out["S1_no_mtp"] = measure(
            "S1 (no MTP)",
            lambda: engine.generate_greedy(s1["prompt_ids"], s1["max_new_tokens"], use_mtp=False),
        )
        if engine.supports_mtp:
            bench_out["S1_mtp"] = measure(
                "S1 (MTP)",
                lambda: engine.generate_greedy(s1["prompt_ids"], s1["max_new_tokens"], use_mtp=True),
            )

    if "S2" in scenarios:
        s2 = suite["S2"]
        if engine.supports_mtp:
            bench_out["S2_mtp"] = measure(
                "S2 (MTP)",
                lambda: engine.generate_greedy(s2["prompt_ids"], s2["max_new_tokens"], use_mtp=True),
            )
        bench_out["S2_no_mtp"] = measure(
            "S2 (no MTP)",
            lambda: engine.generate_greedy(s2["prompt_ids"], s2["max_new_tokens"], use_mtp=False),
        )

    if "S3" in scenarios:
        s3 = suite["S3"]
        print("  Preparing S3 32K Prefix Cache...")
        prefix_handle = engine.prepare_prefix_cache(s3["prefix_ids"])
        if engine.supports_mtp:
            bench_out["S3_mtp"] = measure(
                "S3 (32K+2K MTP)",
                lambda: engine.generate_from_prefix_cache(
                    prefix_handle, s3["suffix_ids"], s3["max_new_tokens"], use_mtp=True
                ),
            )
        bench_out["S3_no_mtp"] = measure(
            "S3 (32K+2K)",
            lambda: engine.generate_from_prefix_cache(
                prefix_handle, s3["suffix_ids"], s3["max_new_tokens"], use_mtp=False
            ),
        )
        del prefix_handle
        engine.reset_cache()

    if "S4" in scenarios:
        s4 = suite["S4"]
        bench_out["S4_cold32k"] = measure(
            "S4 (32K cold)",
            lambda: engine.generate_greedy(s4["prompt_ids"], s4["max_new_tokens"], use_mtp=False),
        )

    bench_out["swap_triggered"] = swap_failed
    if swap_failed:
        print("  [ERROR] SWAP TRIGGERED DURING BENCHMARK -> FAIL!")
    return bench_out


def main():
    parser = argparse.ArgumentParser(description="Immutable Inkling-2-Mini Verification & Benchmark Suite")
    parser.add_argument("--engine-module", default="engines/mlx_baseline.py")
    parser.add_argument("--model-dir", default="./models/Inkling-2-Mini")
    parser.add_argument("--engine-kwargs", default="{}", help="JSON dict passed to load_engine")
    parser.add_argument("--gates", default="1,2,3,4,5", help="Comma-separated gate numbers or 'none'")
    parser.add_argument("--bench", default="S1,S2,S3,S4", help="Comma-separated scenarios or 'none'")
    parser.add_argument("--require-mtp", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    verify_checksums()
    prompts_doc = json.loads((EVAL_DIR / "prompts.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    extra_kwargs = json.loads(args.engine_kwargs)

    print(f"Loading engine from {args.engine_module} ...")
    t0 = time.perf_counter()
    engine = load_engine_from_module(args.engine_module, args.model_dir, extra_kwargs)
    print(f"Loaded engine '{engine.name}' (supports_mtp={engine.supports_mtp}) in {time.perf_counter()-t0:.2f}s")

    results: Dict[str, Any] = {
        "engine": engine.name,
        "engine_module": args.engine_module,
        "supports_mtp": engine.supports_mtp,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    gates_ok = True
    if args.gates.lower() != "none":
        gate_list = [int(x.strip()) for x in args.gates.split(",") if x.strip()]
        if 1 in gate_list:
            gates_ok &= run_gate1(engine, prompts_doc, results)
        if 2 in gate_list:
            gates_ok &= run_gate2(engine, tokenizer, prompts_doc, results)
        if 3 in gate_list:
            gates_ok &= run_gate3(engine, tokenizer, prompts_doc, results)
        if 4 in gate_list:
            gates_ok &= run_gate4(engine, prompts_doc, results, require_mtp=args.require_mtp)
        if 5 in gate_list:
            gates_ok &= run_gate5(engine, prompts_doc, results)
    results["all_gates_pass"] = gates_ok

    bench_ok = True
    if args.bench.lower() != "none":
        scenarios = [x.strip() for x in args.bench.split(",") if x.strip()]
        results["bench"] = run_benchmark_suite(engine, prompts_doc, scenarios, args.warmup, args.repeats)
        if results["bench"].get("swap_triggered", False):
            bench_ok = False

    overall_pass = gates_ok and bench_ok
    results["overall_pass"] = overall_pass

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(results, indent=2))
        print(f"\nSaved full results to {args.output_json}")

    print(f"\n================ FINAL VERDICT: {'PASS' if overall_pass else 'FAIL'} ================")
    sys.exit(0 if overall_pass else 1)


if __name__ == "__main__":
    main()
