"""Common engine interface for immutable eval/verify_and_bench.py."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class GenerateResult:
    token_ids: List[int]
    prefill_time_s: float
    decode_time_s: float
    ttft_s: float
    prefill_tokens: int
    decode_tokens: int
    mean_accepted_tokens: Optional[float] = None
    draft_steps: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseInklingEngine:
    """Protocol implemented by every Inkling-2-Mini engine backend."""

    name: str = "base"
    supports_mtp: bool = False
    supports_prefix_cache: bool = True

    def reset_cache(self) -> None:
        raise NotImplementedError

    def prefill_logits(
        self,
        token_ids: List[int],
        capture_checkpoints: bool = False,
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        """Run cold prefill on token_ids and return last-token FP32 logits [unpadded_vocab].
        If capture_checkpoints is True, also return dict of intermediate FP32 vectors at last token.
        """
        raise NotImplementedError

    def incremental_logits(
        self,
        prefix_ids: List[int],
        suffix_ids: List[int],
    ) -> np.ndarray:
        """Prefill prefix_ids into cache, snapshot/reuse prefix cache, then prefill suffix_ids
        and return last-token FP32 logits [unpadded_vocab].
        """
        raise NotImplementedError

    def generate_greedy(
        self,
        token_ids: List[int],
        max_new_tokens: int,
        use_mtp: bool = False,
        stop_on_eos: bool = False,
    ) -> GenerateResult:
        """Cold prefill + greedy decode max_new_tokens."""
        raise NotImplementedError

    def prepare_prefix_cache(self, prefix_ids: List[int]) -> Any:
        """Pre-populate and return a reusable prefix cache handle for prefix_ids."""
        raise NotImplementedError

    def generate_from_prefix_cache(
        self,
        prefix_handle: Any,
        suffix_ids: List[int],
        max_new_tokens: int,
        use_mtp: bool = False,
        stop_on_eos: bool = False,
    ) -> GenerateResult:
        """Reuse prefix_handle (non-destructively), prefill suffix_ids, and greedy decode."""
        raise NotImplementedError

    def get_memory_stats(self) -> Dict[str, float]:
        """Return dict with at least gpu_active_gb and gpu_peak_gb."""
        return {"gpu_active_gb": 0.0, "gpu_peak_gb": 0.0}
