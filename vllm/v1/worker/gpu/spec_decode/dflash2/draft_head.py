# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-precision screening and BF16 scoring for the DFlash2 draft only."""

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor, _topk
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

logger = init_logger(__name__)


class DraftHead:
    """Privately cache a low-precision index of a shared, unquantized LM head.

    The draft reads the compressed copy once per proposal and gathers just the
    shortlisted BF16 rows. The shortlist is approximate. Only the target,
    which still uses the full original weight, may verify emitted tokens.
    """

    @torch.no_grad()
    def __init__(
        self,
        lm_head: VocabParallelEmbedding,
        processor: LogitsProcessor,
        top_k: int,
        shortlist: int = 64,
        head_format: str = "fp8",
    ) -> None:
        weight = getattr(lm_head, "weight", None)
        if (
            lm_head.tp_size != 1
            or lm_head.shard_indices.num_added_elements
            or lm_head.shard_indices.org_vocab_start_index != 0
            or weight is None
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or processor.head_dtype not in (None, torch.bfloat16)
            or not weight.is_contiguous()
            or weight.shape[0] % 16
            or weight.shape[1] % 16
            or processor.org_vocab_size > weight.size(0)
        ):
            raise ValueError(
                "DFlash2 screening requires a TP1 BF16 LM head without "
                "added tokens, with both dimensions divisible by 16."
            )
        if not 0 < top_k <= shortlist <= processor.org_vocab_size:
            raise ValueError("Expected 0 < selector_top_k <= shortlist <= vocab size.")
        if not weight.is_cuda or torch.version.cuda is None:
            raise ValueError("DFlash2 compressed draft heads require CUDA.")
        capability = torch.cuda.get_device_capability(weight.device)
        self.nvfp4 = head_format == "nvfp4"
        if self.nvfp4:
            if (
                capability < (10, 0)
                or any(n % 128 for n in weight.shape)
                or not hasattr(torch.ops._C, "cutlass_scaled_fp4_mm")
                or not hasattr(torch.ops._C, "scaled_fp4_quant")
            ):
                raise ValueError(
                    "DFlash2 NVFP4 screening requires SM100+, CUTLASS FP4 and "
                    "LM head dimensions divisible by 128."
                )
        elif head_format != "fp8" or capability < (8, 9):
            raise ValueError("DFlash2 FP8 screening requires CUDA SM89 or newer.")
        self.weight = weight
        self.processor = processor
        self.top_k = top_k
        self.shortlist = shortlist
        self.one = torch.ones(1, device=weight.device, dtype=torch.float32)
        lo, hi = torch.aminmax(weight)
        peak = torch.maximum(-lo, hi).float().clamp_min(1e-12)
        if self.nvfp4:
            # Match CUTLASS's swizzled scale layout for both operands.
            # E2M1 max 6 and E4M3 block scale max 448.
            self.packed, self.block_scales = ops.scaled_fp4_quant(
                weight,
                (6 * 448.0 / peak).reshape(1),
                is_sf_swizzled_layout=True,
                backend="cutlass",
            )
            self.x_scale = self.one * 64
            extra = self.packed.nbytes + self.block_scales.nbytes
        else:
            # Bound temporary memory when indexing a gigabyte-sized matrix.
            self.packed = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
            inv_scale = 448.0 / peak
            for dest, src in zip(self.packed.split(8192), weight.split(8192)):
                dest.copy_((src.float() * inv_scale).clamp_(-448.0, 448.0))
            extra = self.packed.nbytes
        logger.info(
            "DFlash2 %s draft head: %.2f MiB, BF16 rerank top %d to %d.",
            head_format,
            extra / 2**20,
            shortlist,
            top_k,
        )

    def __call__(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # A separate scale per row keeps padding from affecting live queries.
        # Only the ordering within that row is used at screening time.
        x = hidden_states.float()
        peak = x.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-12)
        if self.nvfp4:
            # Map each row into [-32, 32]. The quantizer's fixed multiplier
            # of 64 keeps even the largest block scale below 448.
            x_fp4, x_sf = ops.scaled_fp4_quant(
                (x * (32.0 / peak)).bfloat16().contiguous(),
                self.x_scale,
                is_sf_swizzled_layout=True,
                backend="cutlass",
            )
            approx = ops.cutlass_scaled_fp4_mm(
                x_fp4,
                self.packed,
                x_sf,
                self.block_scales,
                self.one,
                torch.bfloat16,
            )
        else:
            x_fp8 = (x * (448.0 / peak)).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
            approx = torch._scaled_mm(
                x_fp8.contiguous(),
                self.packed.t(),
                scale_a=self.one,
                scale_b=self.one,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )
        if self.processor.org_vocab_size < approx.size(1):
            approx[:, self.processor.org_vocab_size :] = -torch.inf
        _, ids = _topk(approx, self.shortlist)
        return self._rerank(hidden_states, ids)

    def _rerank(
        self, hidden_states: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Break BF16 ties by vocabulary index regardless of shortlist order.
        ids = ids.long().sort(dim=-1).values
        projected = torch.bmm(self.weight[ids], hidden_states.unsqueeze(-1)).squeeze(-1)
        vals, rank = projected.sort(dim=-1, descending=True, stable=True)
        ids = ids.gather(1, rank[:, : self.top_k])
        # Same order of scale and softcap as LogitsProcessor.get_top_k_tokens.
        scores = vals[:, : self.top_k].float()
        if self.processor.scale != 1.0:
            scores = scores * self.processor.scale
        cap = self.processor.soft_cap
        if cap is not None:
            scores = (scores / cap).tanh() * cap
        return ids, scores.contiguous()
