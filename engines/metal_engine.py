"""Thin ctypes wrapper around our pure C++/Objective-C++/Metal Inkling-2-Mini engine.
Zero Python executes inside the token decode loop!
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from engines.base import BaseInklingEngine, GenerateResult


class _GenResultC(ctypes.Structure):
    _fields_ = [
        ("out_tokens", ctypes.POINTER(ctypes.c_int32)),
        ("num_generated", ctypes.c_int32),
        ("prefill_time_s", ctypes.c_double),
        ("decode_time_s", ctypes.c_double),
        ("ttft_s", ctypes.c_double),
        ("mean_accepted_tokens", ctypes.c_double),
        ("draft_steps", ctypes.c_int32),
    ]


class _MemStatsC(ctypes.Structure):
    _fields_ = [
        ("gpu_active_gb", ctypes.c_double),
        ("gpu_peak_gb", ctypes.c_double),
    ]


class _ProfileStatsC(ctypes.Structure):
    _fields_ = [
        ("attn_proj_ms", ctypes.c_double),
        ("attn_core_ms", ctypes.c_double),
        ("o_proj_ms", ctypes.c_double),
        ("moe_router_ms", ctypes.c_double),
        ("moe_w13_ms", ctypes.c_double),
        ("moe_w2_ms", ctypes.c_double),
        ("ctrl_norm_ms", ctypes.c_double),
        ("lm_head_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("steps", ctypes.c_int32),
    ]


class _PrefixHandleWrapper:
    def __init__(self, lib, ptr):
        self._lib = lib
        self.ptr = ptr

    def __del__(self):
        if getattr(self, "ptr", None):
            self._lib.inkling_free_prefix_cache(self.ptr)
            self.ptr = None


class MetalInklingEngine(BaseInklingEngine):
    name = "inkling_metal_v1"
    supports_prefix_cache = True

    def __init__(
        self,
        model_dir: str = "./models/Inkling-2-Mini",
        lib_path: str = "./build/libinkling_metal.dylib",
        max_seq_len: int = 40960,
        prefill_chunk: int = 2048,
        mtp_k: int = 0,
    ):
        self._lib = ctypes.CDLL(str(Path(lib_path).resolve()))
        self._setup_signatures()
        self._eng = self._lib.inkling_create(
            model_dir.encode("utf-8"), int(max_seq_len), int(prefill_chunk)
        )
        if not self._eng:
            raise RuntimeError(f"Failed to initialize MetalInklingEngine from {model_dir}")
        self.supports_mtp = bool(self._lib.inkling_supports_mtp(self._eng))
        if mtp_k > 0 and self.supports_mtp:
            self._lib.inkling_set_mtp_k(self._eng, int(mtp_k))
        self.eos_token_id = 200006
        self.vocab_size = 200058

    def _setup_signatures(self):
        L = self._lib
        c_void_p = ctypes.c_void_p
        c_int32 = ctypes.c_int32
        c_int32_p = ctypes.POINTER(c_int32)
        c_float_p = ctypes.POINTER(ctypes.c_float)

        L.inkling_create.argtypes = [ctypes.c_char_p, c_int32, c_int32]
        L.inkling_create.restype = c_void_p
        L.inkling_destroy.argtypes = [c_void_p]
        L.inkling_reset_cache.argtypes = [c_void_p]
        L.inkling_supports_mtp.argtypes = [c_void_p]
        L.inkling_supports_mtp.restype = c_int32
        L.inkling_set_mtp_k.argtypes = [c_void_p, c_int32]

        L.inkling_prefill_logits.argtypes = [c_void_p, c_int32_p, c_int32, c_float_p, c_int32, c_float_p]
        L.inkling_prefill_logits.restype = c_int32

        L.inkling_incremental_logits.argtypes = [c_void_p, c_int32_p, c_int32, c_int32_p, c_int32, c_float_p]
        L.inkling_incremental_logits.restype = c_int32

        c_tok_cb = ctypes.CFUNCTYPE(None, c_int32_p, c_int32, c_void_p)
        self._c_tok_cb = c_tok_cb

        L.inkling_generate_greedy.argtypes = [
            c_void_p, c_int32_p, c_int32, c_int32, c_int32, c_int32, c_int32, ctypes.POINTER(_GenResultC)
        ]
        L.inkling_generate_greedy.restype = c_int32

        L.inkling_generate_stream.argtypes = [
            c_void_p, c_int32_p, c_int32, c_int32, c_int32, c_int32, c_int32,
            c_tok_cb, c_void_p, ctypes.POINTER(_GenResultC)
        ]
        L.inkling_generate_stream.restype = c_int32

        L.inkling_prepare_prefix_cache.argtypes = [c_void_p, c_int32_p, c_int32]
        L.inkling_prepare_prefix_cache.restype = c_void_p
        L.inkling_extend_prefix_cache.argtypes = [c_void_p, c_void_p, c_int32_p, c_int32]
        L.inkling_extend_prefix_cache.restype = c_void_p
        L.inkling_free_prefix_cache.argtypes = [c_void_p]

        L.inkling_generate_from_prefix.argtypes = [
            c_void_p, c_void_p, c_int32_p, c_int32, c_int32, c_int32, c_int32, c_int32, ctypes.POINTER(_GenResultC)
        ]
        L.inkling_generate_from_prefix.restype = c_int32

        L.inkling_generate_from_prefix_stream.argtypes = [
            c_void_p, c_void_p, c_int32_p, c_int32, c_int32, c_int32, c_int32, c_int32,
            c_tok_cb, c_void_p, ctypes.POINTER(_GenResultC)
        ]
        L.inkling_generate_from_prefix_stream.restype = c_int32

        L.inkling_generate_sampled.argtypes = [
            c_void_p, c_int32_p, c_int32, c_int32, c_int32, c_int32, c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.POINTER(_GenResultC)
        ]
        L.inkling_generate_sampled.restype = c_int32

        L.inkling_generate_from_prefix_sampled.argtypes = [
            c_void_p, c_void_p, c_int32_p, c_int32, c_int32, c_int32, c_int32, c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.POINTER(_GenResultC)
        ]
        L.inkling_generate_from_prefix_sampled.restype = c_int32

        L.inkling_generate_sampled_stream.argtypes = [
            c_void_p, c_int32_p, c_int32, c_int32, c_int32, c_int32, c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
            c_tok_cb, c_void_p, ctypes.POINTER(_GenResultC)
        ]
        L.inkling_generate_sampled_stream.restype = c_int32

        L.inkling_generate_from_prefix_sampled_stream.argtypes = [
            c_void_p, c_void_p, c_int32_p, c_int32, c_int32, c_int32, c_int32, c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
            c_tok_cb, c_void_p, ctypes.POINTER(_GenResultC)
        ]
        L.inkling_generate_from_prefix_sampled_stream.restype = c_int32

        L.inkling_get_mem_stats.argtypes = [c_void_p, ctypes.POINTER(_MemStatsC)]
        L.inkling_profile_decode.argtypes = [c_void_p, c_int32_p, c_int32, c_int32, ctypes.POINTER(_ProfileStatsC)]

    def __del__(self):
        if getattr(self, "_eng", None):
            self._lib.inkling_destroy(self._eng)
            self._eng = None

    def reset_cache(self) -> None:
        self._lib.inkling_reset_cache(self._eng)

    def prefill_logits(
        self,
        token_ids: List[int],
        capture_checkpoints: bool = False,
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        tok_arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        logits = np.empty(self.vocab_size, dtype=np.float32)
        ck_arr = np.empty((6, 2304), dtype=np.float32) if capture_checkpoints else None
        rc = self._lib.inkling_prefill_logits(
            self._eng,
            tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(tok_arr),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1 if capture_checkpoints else 0,
            ck_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if capture_checkpoints else None,
        )
        if rc != 0:
            raise RuntimeError("inkling_prefill_logits failed")
        if capture_checkpoints:
            names = ["visit_5_in", "visit_17_in", "visit_23_in", "visit_29_in", "visit_41_in", "visit_48_final_norm"]
            return logits, {n: ck_arr[i].copy() for i, n in enumerate(names)}
        return logits, None

    def incremental_logits(self, prefix_ids: List[int], suffix_ids: List[int]) -> np.ndarray:
        p_arr = np.ascontiguousarray(prefix_ids, dtype=np.int32)
        s_arr = np.ascontiguousarray(suffix_ids, dtype=np.int32)
        logits = np.empty(self.vocab_size, dtype=np.float32)
        rc = self._lib.inkling_incremental_logits(
            self._eng,
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(p_arr),
            s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(s_arr),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError("inkling_incremental_logits failed")
        return logits

    def generate_greedy(
        self,
        token_ids: List[int],
        max_new_tokens: int,
        use_mtp: bool = False,
        stop_on_eos: bool = False,
    ) -> GenerateResult:
        tok_arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        out_arr = np.empty(max_new_tokens, dtype=np.int32)
        res_c = _GenResultC()
        res_c.out_tokens = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        rc = self._lib.inkling_generate_greedy(
            self._eng,
            tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(tok_arr),
            int(max_new_tokens),
            1 if use_mtp else 0,
            1 if stop_on_eos else 0,
            self.eos_token_id,
            ctypes.byref(res_c),
        )
        if rc != 0:
            raise RuntimeError("inkling_generate_greedy failed")
        n_gen = int(res_c.num_generated)
        return GenerateResult(
            token_ids=out_arr[:n_gen].tolist(),
            prefill_time_s=float(res_c.prefill_time_s),
            decode_time_s=float(res_c.decode_time_s),
            ttft_s=float(res_c.ttft_s),
            prefill_tokens=len(tok_arr),
            decode_tokens=max(0, n_gen - 1),
            mean_accepted_tokens=float(res_c.mean_accepted_tokens) if use_mtp else None,
            draft_steps=int(res_c.draft_steps) if use_mtp else None,
        )

    def prepare_prefix_cache(self, prefix_ids: List[int]) -> Any:
        p_arr = np.ascontiguousarray(prefix_ids, dtype=np.int32)
        ptr = self._lib.inkling_prepare_prefix_cache(
            self._eng,
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(p_arr),
        )
        if not ptr:
            raise RuntimeError("inkling_prepare_prefix_cache failed")
        return _PrefixHandleWrapper(self._lib, ptr)

    def extend_prefix_cache(self, old_handle: Any, delta_ids: List[int]) -> Any:
        d_arr = np.ascontiguousarray(delta_ids, dtype=np.int32)
        ptr = self._lib.inkling_extend_prefix_cache(
            self._eng,
            old_handle.ptr,
            d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(d_arr),
        )
        if not ptr:
            raise RuntimeError("inkling_extend_prefix_cache failed")
        return _PrefixHandleWrapper(self._lib, ptr)

    def generate_from_prefix_cache(
        self,
        prefix_handle: Any,
        suffix_ids: List[int],
        max_new_tokens: int,
        use_mtp: bool = False,
        stop_on_eos: bool = False,
    ) -> GenerateResult:
        s_arr = np.ascontiguousarray(suffix_ids, dtype=np.int32)
        out_arr = np.empty(max_new_tokens, dtype=np.int32)
        res_c = _GenResultC()
        res_c.out_tokens = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        rc = self._lib.inkling_generate_from_prefix(
            self._eng,
            prefix_handle.ptr,
            s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(s_arr),
            int(max_new_tokens),
            1 if use_mtp else 0,
            1 if stop_on_eos else 0,
            self.eos_token_id,
            ctypes.byref(res_c),
        )
        if rc != 0:
            raise RuntimeError("inkling_generate_from_prefix failed")
        n_gen = int(res_c.num_generated)
        return GenerateResult(
            token_ids=out_arr[:n_gen].tolist(),
            prefill_time_s=float(res_c.prefill_time_s),
            decode_time_s=float(res_c.decode_time_s),
            ttft_s=float(res_c.ttft_s),
            prefill_tokens=len(s_arr),
            decode_tokens=max(0, n_gen - 1),
            mean_accepted_tokens=float(res_c.mean_accepted_tokens) if use_mtp else None,
            draft_steps=int(res_c.draft_steps) if use_mtp else None,
        )

    def generate_stream(
        self,
        token_ids: List[int],
        max_new_tokens: int,
        on_tokens,
        use_mtp: bool = True,
        stop_on_eos: bool = True,
        prefix_handle: Any = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: Optional[int] = None,
    ) -> GenerateResult:
        tok_arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        out_arr = np.empty(max_new_tokens, dtype=np.int32)
        res_c = _GenResultC()
        res_c.out_tokens = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        def _cb(ptr, n, _user):
            if on_tokens is not None and n > 0:
                on_tokens([int(ptr[i]) for i in range(n)])

        c_cb = self._c_tok_cb(_cb)
        if temperature > 0.0:
            use_seed = int(seed) if seed is not None else int.from_bytes(os.urandom(8), "little")
            if prefix_handle is not None:
                rc = self._lib.inkling_generate_from_prefix_sampled_stream(
                    self._eng,
                    prefix_handle.ptr,
                    tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    len(tok_arr),
                    int(max_new_tokens),
                    1 if use_mtp else 0,
                    1 if stop_on_eos else 0,
                    self.eos_token_id,
                    float(temperature),
                    float(top_p),
                    use_seed,
                    c_cb,
                    None,
                    ctypes.byref(res_c),
                )
            else:
                rc = self._lib.inkling_generate_sampled_stream(
                    self._eng,
                    tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    len(tok_arr),
                    int(max_new_tokens),
                    1 if use_mtp else 0,
                    1 if stop_on_eos else 0,
                    self.eos_token_id,
                    float(temperature),
                    float(top_p),
                    use_seed,
                    c_cb,
                    None,
                    ctypes.byref(res_c),
                )
        elif prefix_handle is not None:
            rc = self._lib.inkling_generate_from_prefix_stream(
                self._eng,
                prefix_handle.ptr,
                tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(tok_arr),
                int(max_new_tokens),
                1 if use_mtp else 0,
                1 if stop_on_eos else 0,
                self.eos_token_id,
                c_cb,
                None,
                ctypes.byref(res_c),
            )
        else:
            rc = self._lib.inkling_generate_stream(
                self._eng,
                tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(tok_arr),
                int(max_new_tokens),
                1 if use_mtp else 0,
                1 if stop_on_eos else 0,
                self.eos_token_id,
                c_cb,
                None,
                ctypes.byref(res_c),
            )
        if rc != 0:
            raise RuntimeError("inkling_generate_stream failed")
        n_gen = int(res_c.num_generated)
        return GenerateResult(
            token_ids=out_arr[:n_gen].tolist(),
            prefill_time_s=float(res_c.prefill_time_s),
            decode_time_s=float(res_c.decode_time_s),
            ttft_s=float(res_c.ttft_s),
            prefill_tokens=len(tok_arr),
            decode_tokens=max(0, n_gen - 1),
            mean_accepted_tokens=float(res_c.mean_accepted_tokens) if use_mtp else None,
            draft_steps=int(res_c.draft_steps) if use_mtp else None,
        )

    def generate_sampled(
        self,
        token_ids: List[int],
        max_new_tokens: int,
        use_mtp: bool = True,
        stop_on_eos: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.95,
        seed: int = 42,
    ) -> GenerateResult:
        tok_arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        out_arr = np.empty(max_new_tokens, dtype=np.int32)
        res_c = _GenResultC()
        res_c.out_tokens = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        rc = self._lib.inkling_generate_sampled(
            self._eng,
            tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(tok_arr),
            int(max_new_tokens),
            1 if use_mtp else 0,
            1 if stop_on_eos else 0,
            self.eos_token_id,
            float(temperature),
            float(top_p),
            int(seed),
            ctypes.byref(res_c),
        )
        if rc != 0:
            raise RuntimeError("inkling_generate_sampled failed")
        n_gen = int(res_c.num_generated)
        return GenerateResult(
            token_ids=out_arr[:n_gen].tolist(),
            prefill_time_s=float(res_c.prefill_time_s),
            decode_time_s=float(res_c.decode_time_s),
            ttft_s=float(res_c.ttft_s),
            prefill_tokens=len(tok_arr),
            decode_tokens=max(0, n_gen - 1),
            mean_accepted_tokens=float(res_c.mean_accepted_tokens) if use_mtp else None,
            draft_steps=int(res_c.draft_steps) if use_mtp else None,
        )

    def generate_from_prefix_sampled(
        self,
        prefix_handle: Any,
        suffix_ids: List[int],
        max_new_tokens: int,
        use_mtp: bool = True,
        stop_on_eos: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.95,
        seed: int = 42,
    ) -> GenerateResult:
        s_arr = np.ascontiguousarray(suffix_ids, dtype=np.int32)
        out_arr = np.empty(max_new_tokens, dtype=np.int32)
        res_c = _GenResultC()
        res_c.out_tokens = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        rc = self._lib.inkling_generate_from_prefix_sampled(
            self._eng,
            prefix_handle.ptr,
            s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(s_arr),
            int(max_new_tokens),
            1 if use_mtp else 0,
            1 if stop_on_eos else 0,
            self.eos_token_id,
            float(temperature),
            float(top_p),
            int(seed),
            ctypes.byref(res_c),
        )
        if rc != 0:
            raise RuntimeError("inkling_generate_from_prefix_sampled failed")
        n_gen = int(res_c.num_generated)
        return GenerateResult(
            token_ids=out_arr[:n_gen].tolist(),
            prefill_time_s=float(res_c.prefill_time_s),
            decode_time_s=float(res_c.decode_time_s),
            ttft_s=float(res_c.ttft_s),
            prefill_tokens=len(s_arr),
            decode_tokens=max(0, n_gen - 1),
            mean_accepted_tokens=float(res_c.mean_accepted_tokens) if use_mtp else None,
            draft_steps=int(res_c.draft_steps) if use_mtp else None,
        )

    def get_memory_stats(self) -> Dict[str, float]:
        ms = _MemStatsC()
        self._lib.inkling_get_mem_stats(self._eng, ctypes.byref(ms))
        return {
            "gpu_active_gb": float(ms.gpu_active_gb),
            "gpu_peak_gb": float(ms.gpu_peak_gb),
        }


def load_engine(model_dir: str = "./models/Inkling-2-Mini", **kwargs) -> BaseInklingEngine:
    return MetalInklingEngine(model_dir=model_dir, **kwargs)
