"""Baseline 0: Official mlx-lm (PR #2086) Inkling-2-Mini engine."""
from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.inkling2.layers import unweighted_rms_norm

from engines.base import BaseInklingEngine, GenerateResult


def _clone_cache(cache):
    """Deep-copy MLX CacheList so prefix cache can be reused non-destructively."""
    cloned = []
    for cl in cache:
        # CacheList holds [kv_cache, conv_arrays_cache]
        new_sub = []
        for sub in cl.caches:
            new_c = copy.copy(sub)
            if hasattr(sub, "keys") and sub.keys is not None:
                new_c.keys = mx.array(sub.keys)
            if hasattr(sub, "values") and sub.values is not None:
                new_c.values = mx.array(sub.values)
            if hasattr(sub, "cache") and sub.cache is not None:
                new_c.cache = [mx.array(a) if a is not None else None for a in sub.cache]
            if hasattr(sub, "lengths") and sub.lengths is not None:
                new_c.lengths = mx.array(sub.lengths)
            new_sub.append(new_c)
        new_cl = copy.copy(cl)
        new_cl.caches = new_sub
        cloned.append(new_cl)
    mx.eval([x for cl in cloned for x in cl.state if x is not None])
    return cloned


class MLXBaselineEngine(BaseInklingEngine):
    name = "mlx_lm_baseline"
    supports_mtp = False
    supports_prefix_cache = True

    def __init__(self, model_dir: str = "./models/Inkling-2-Mini", prefill_chunk: int = 1024):
        self.model_dir = model_dir
        self.prefill_chunk = prefill_chunk
        self.model, self.tokenizer = load(model_dir)
        # Drop vision tower to keep RAM clean (text-only inference)
        if hasattr(self.model.model, "vision_tower"):
            del self.model.model.vision_tower
        mx.eval(self.model.parameters())
        mx.clear_cache()
        self.eos_token_id = getattr(self.tokenizer, "eos_token_id", 200006)

    def reset_cache(self) -> None:
        mx.clear_cache()

    def _prefill_into_cache(self, token_ids: List[int], cache) -> mx.array:
        """Chunked prefill returning last-token logits mx.array [vocab] (float32)."""
        n = len(token_ids)
        arr = mx.array([token_ids], dtype=mx.int32)
        chunk = self.prefill_chunk
        pos = 0
        # Process all full chunks before the last chunk without computing lm_head on intermediate chunks
        while pos + chunk < n:
            _ = self.model.model.language_model(arr[:, pos : pos + chunk], cache=cache)
            mx.eval([x for cl in cache for x in cl.state if x is not None])
            pos += chunk
        logits = self.model(arr[:, pos:n], cache=cache)[0, -1].astype(mx.float32)
        mx.eval(logits)
        return logits

    def _prefill_with_checkpoints(self, token_ids: List[int]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Run full language model while capturing last-token hidden states at visits 5, 17, 29, 41, 48."""
        lm = self.model.model.language_model
        arr = mx.array([token_ids], dtype=mx.int32)
        cache = self.model.make_cache()
        hidden_states = lm.embed(arr)
        dtype = hidden_states.dtype
        conv_mask = cache[0][1].make_mask(hidden_states.shape[1])

        core = lm.args.loop_core
        caches = iter(cache)
        ckpts: Dict[str, np.ndarray] = {}
        visit_idx = 0

        def run(layers, h, bs, bank=None):
            nonlocal visit_idx
            for i, layer in enumerate(layers):
                if visit_idx in (5, 17, 23, 29, 41):
                    mx.eval(h)
                    ckpts[f"visit_{visit_idx}_in"] = np.array(h[0, -1].astype(mx.float32))
                messages = None if bank is None else lm.message_input(bank, i)
                h, bs = layer(h, bs, cache=next(caches), conv_mask=conv_mask, messages=messages)
                visit_idx += 1
            return h, bs

        prelude = run(lm.layers[: core.start], hidden_states, None)
        hidden_states, block_states = prelude
        for loop_pass in range(lm.args.loop_config["num_passes"]):
            bank = None
            if loop_pass > 0:
                bank = (
                    block_states[prelude[1].shape[0] + 1 :],
                    unweighted_rms_norm(hidden_states.astype(mx.float32)),
                )
                hidden_states, block_states = prelude
            hidden_states, block_states = run(
                lm.layers[core.start : core.stop], hidden_states, block_states, bank
            )
        hidden_states, block_states = run(lm.layers[core.stop :], hidden_states, block_states)
        normed_states = unweighted_rms_norm(hidden_states.astype(mx.float32))
        hidden_states = lm.final_input(block_states, normed_states)[..., 0, :]
        hidden_states = lm.norm(hidden_states).astype(dtype)
        mx.eval(hidden_states)
        ckpts["visit_48_final_norm"] = np.array(hidden_states[0, -1].astype(mx.float32))

        logits = self.model.lm_head(hidden_states[:, -1:, :])[0, 0].astype(mx.float32)
        softcap = self.model.args.text.final_logit_softcapping
        logits = mx.tanh(logits / softcap) * softcap
        logits = logits[: self.model.args.text.unpadded_vocab_size]
        mx.eval(logits)
        return np.array(logits), ckpts

    def prefill_logits(
        self,
        token_ids: List[int],
        capture_checkpoints: bool = False,
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        if capture_checkpoints:
            return self._prefill_with_checkpoints(token_ids)
        cache = self.model.make_cache()
        logits = self._prefill_into_cache(token_ids, cache)
        out = np.array(logits)
        del cache
        mx.clear_cache()
        return out, None

    def incremental_logits(self, prefix_ids: List[int], suffix_ids: List[int]) -> np.ndarray:
        cache = self.model.make_cache()
        self._prefill_into_cache(prefix_ids, cache)
        logits = self._prefill_into_cache(suffix_ids, cache)
        out = np.array(logits)
        del cache
        mx.clear_cache()
        return out

    def _decode_loop(
        self,
        cache,
        first_logits: mx.array,
        max_new_tokens: int,
        prefill_time_s: float,
        prefill_tokens: int,
        stop_on_eos: bool,
    ) -> GenerateResult:
        tok = int(mx.argmax(first_logits).item())
        generated = [tok]
        if max_new_tokens <= 1 or (stop_on_eos and tok == self.eos_token_id):
            return GenerateResult(
                token_ids=generated,
                prefill_time_s=prefill_time_s,
                decode_time_s=0.0,
                ttft_s=prefill_time_s,
                prefill_tokens=prefill_tokens,
                decode_tokens=len(generated),
            )

        t_dec0 = time.perf_counter()
        cur = mx.array([[tok]], dtype=mx.int32)
        for _ in range(max_new_tokens - 1):
            logits = self.model(cur, cache=cache)[0, -1]
            nxt = mx.argmax(logits)
            mx.eval(nxt)
            tok = int(nxt.item())
            generated.append(tok)
            if stop_on_eos and tok == self.eos_token_id:
                break
            cur = mx.array([[tok]], dtype=mx.int32)
        t_dec1 = time.perf_counter()

        return GenerateResult(
            token_ids=generated,
            prefill_time_s=prefill_time_s,
            decode_time_s=t_dec1 - t_dec0,
            ttft_s=prefill_time_s,
            prefill_tokens=prefill_tokens,
            decode_tokens=len(generated) - 1,  # timed decode tokens after first token
        )

    def generate_greedy(
        self,
        token_ids: List[int],
        max_new_tokens: int,
        use_mtp: bool = False,
        stop_on_eos: bool = False,
    ) -> GenerateResult:
        if use_mtp:
            raise NotImplementedError("MLXBaselineEngine does not support MTP")
        cache = self.model.make_cache()
        t0 = time.perf_counter()
        first_logits = self._prefill_into_cache(token_ids, cache)
        t1 = time.perf_counter()
        res = self._decode_loop(
            cache, first_logits, max_new_tokens, t1 - t0, len(token_ids), stop_on_eos
        )
        del cache
        mx.clear_cache()
        return res

    def prepare_prefix_cache(self, prefix_ids: List[int]) -> Any:
        cache = self.model.make_cache()
        self._prefill_into_cache(prefix_ids, cache)
        return cache

    def generate_from_prefix_cache(
        self,
        prefix_handle: Any,
        suffix_ids: List[int],
        max_new_tokens: int,
        use_mtp: bool = False,
        stop_on_eos: bool = False,
    ) -> GenerateResult:
        if use_mtp:
            raise NotImplementedError("MLXBaselineEngine does not support MTP")
        cache = _clone_cache(prefix_handle)
        t0 = time.perf_counter()
        first_logits = self._prefill_into_cache(suffix_ids, cache)
        t1 = time.perf_counter()
        res = self._decode_loop(
            cache, first_logits, max_new_tokens, t1 - t0, len(suffix_ids), stop_on_eos
        )
        del cache
        mx.clear_cache()
        return res

    def get_memory_stats(self) -> Dict[str, float]:
        return {
            "gpu_active_gb": mx.get_active_memory() / 1e9,
            "gpu_peak_gb": mx.get_peak_memory() / 1e9,
        }


def load_engine(model_dir: str = "./models/Inkling-2-Mini", **kwargs) -> BaseInklingEngine:
    return MLXBaselineEngine(model_dir=model_dir, **kwargs)
