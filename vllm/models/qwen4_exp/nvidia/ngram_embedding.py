# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared PLE table construction, hash and file staging, plus NVIDIA prefetch."""

import mmap
import os
import sys
import weakref
from collections.abc import Iterable, Sequence

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.config import get_current_vllm_config
from vllm.distributed import get_etp_group, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import is_fp8
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter, sp_shard
from vllm.triton_utils import triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from ..common.ngram_embedding import (
    Qwen4ExpPLEDeviceEmbedding,
    Qwen4ExpPLEEmbedding,
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
    Qwen4ExpPLENvFp4EmbeddingMethod,
    Qwen4ExpPLEPinnedHostEmbedding,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
    _lookup_nvfp4_ple_embedding_kernel,
)
from ..common.ops.ple import ple_ngram_ids

logger = init_logger(__name__)

__all__ = [
    "Qwen4ExpPLEDeviceEmbedding",
    "Qwen4ExpPLEEmbedding",
    "Qwen4ExpPLEEmbeddingMethod",
    "Qwen4ExpPLEFp8EmbeddingMethod",
    "Qwen4ExpPLENvFp4EmbeddingMethod",
    "Qwen4ExpPLEPinnedHostEmbedding",
    "Qwen4ExpPLEUnquantizedEmbeddingMethod",
    "Qwen4ExpNGramEmbedding",
    "Qwen4ExpNGramEmbeddingBase",
    "Qwen4ExpPLEFileGatherEmbedding",
    "stage_checkpoint_rows",
]


def _maps_entry(ptr: int) -> tuple[str, int]:
    """Return the path and file offset of ``ptr`` from ``/proc/self/maps``."""
    if sys.platform != "linux":
        raise NotImplementedError("PLE host_file_gather requires Linux /proc/self/maps")
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            low, high = (int(bound, 16) for bound in fields[0].split("-"))
            if low <= ptr < high:
                path = fields[5].rstrip("\n") if len(fields) > 5 else ""
                return path, ptr - low + int(fields[2], 16)
    return "", 0


def _close_shard_files(fds: dict[str, int]) -> None:
    for fd in fds.values():
        os.close(fd)


class Qwen4ExpPLEFileGatherEmbedding(Qwen4ExpPLEEmbedding):
    """PLE rows read on the host from the checkpoint shard files.

    Supports both single-parameter tables (BF16/FP8) and the NVFP4
    two-parameter layout (weight uint8 + weight_scale float8). NVFP4 rows
    are gathered packed and decoded on the GPU with the same Triton kernel
    the resident path uses, so numerics match exactly.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        params_dtype: torch.dtype,
        padding_size: int,
        prefix: str,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        num_ngram_heads: int = 1,
        max_total_tokens: int = 0,
        data_parallel_rank: int = 0,
        reduce_results: bool = False,
    ) -> None:
        super().__init__(
            num_embeddings,
            embedding_dim,
            params_dtype=params_dtype,
            padding_size=padding_size,
            prefix=prefix,
            embedding_method=embedding_method,
            data_parallel_rank=data_parallel_rank,
        )
        self.reduce_results = reduce_results
        self._dummy = get_current_vllm_config().load_config.load_format == "dummy"
        shape = (max_total_tokens, num_ngram_heads, embedding_dim)
        device = self.weight.device
        self._nvfp4 = isinstance(self.embedding_method, Qwen4ExpPLENvFp4EmbeddingMethod)
        self._param_names: tuple[str, ...]
        if self._nvfp4:
            self._decode_dtype = self.params_dtype
            self._param_names = ("weight", "weight_scale")
            self._param_shapes = {
                "weight": (
                    max_total_tokens,
                    num_ngram_heads,
                    embedding_dim // 2,
                ),
                "weight_scale": (
                    max_total_tokens,
                    num_ngram_heads,
                    embedding_dim // 16,
                ),
            }
            self._param_dtypes = {
                "weight": torch.uint8,
                "weight_scale": torch.float8_e4m3fn,
            }
        else:
            self._decode_dtype = self.weight.dtype
            self._param_names = ("weight",)
            self._param_shapes = {
                "weight": (max_total_tokens, num_ngram_heads, embedding_dim),
            }
            self._param_dtypes = {"weight": self.weight.dtype}
        self._staging = torch.zeros(shape, dtype=self._decode_dtype, device=device)
        self._row_ids: torch.Tensor | None = None
        pin_memory = device.type != "cpu"
        self._host_ids = torch.empty(
            shape[:2], dtype=torch.int64, device="cpu", pin_memory=pin_memory
        )
        # Step N+1 writes these rows only after its stream sync, so after
        # step N's H2D copy. One host buffer per parameter, shaped to the
        # parameter's real row width.
        self._host_rows = {
            name: torch.empty(
                self._param_shapes[name],
                dtype=self._param_dtypes[name],
                device="cpu",
                pin_memory=pin_memory,
            )
            for name in self._param_names
        }
        self._shards: dict[int, dict[str, torch.Tensor]] | None = {}
        self._shard_size = 0
        self._bound = False
        self._fds: dict[str, int] = {}
        weakref.finalize(self, _close_shard_files, self._fds)
        self._fds_t: dict[str, torch.Tensor] = {}
        self._bases: dict[str, torch.Tensor] = {}

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Allocate no rows; they stay in the checkpoint files."""
        return torch.empty(0, embedding_dim, dtype=dtype)

    def lookup_device(self) -> torch.device:
        """The rows are read from the staging buffer, not from the table."""
        return self._staging.device

    def accept_checkpoint_shard(
        self,
        shard_index: int,
        loaded_weight: torch.Tensor,
        shard_size: int,
        param_name: str = "weight",
    ) -> None:
        """Keep a checkpoint shard as a zero-copy byte view of its storage."""
        if self._bound or self._shards is None:
            self._shards = None
            raise RuntimeError("PLE host file gather does not support weight reload")
        param = getattr(self, param_name)
        if loaded_weight.dtype != param.dtype:
            raise ValueError(
                f"PLE shard dtype {loaded_weight.dtype} must match the "
                f"parameter {param_name} dtype {param.dtype}; host file "
                f"gather serves rows as stored"
            )
        if self._shards and shard_size != self._shard_size:
            raise ValueError("Inconsistent PLE embedding shard sizes")
        entry = self._shards.setdefault(shard_index, {})
        if param_name in entry:
            raise ValueError(f"Duplicate PLE embedding shard {shard_index}")
        entry[param_name] = loaded_weight.view(torch.uint8)
        self._shard_size = shard_size

    def bind_file_shards(self) -> None:
        """Record each shard's file/offset and release the loader views."""
        if self._shards is None:
            raise RuntimeError("PLE host file gather does not support weight reload")
        if not self._dummy and not self._bound:
            for index, shard in self._shards.items():
                for pname in self._param_names:
                    if pname not in shard:
                        raise ValueError(f"PLE embedding shard {index} missing {pname}")
            for pname in self._param_names:
                rows = sum(shard[pname].shape[0] for shard in self._shards.values())
                if rows != self.org_vocab_size:
                    raise ValueError(
                        f"PLE shards cover {rows} of {self.org_vocab_size} "
                        f"rows for {pname}"
                    )
            # Bind may run inside a default-device context during loading.
            # Descriptors and offsets are always indexed on the host.
            self._fds_t = {
                p: torch.empty(len(self._shards), dtype=torch.long, device="cpu")
                for p in self._param_names
            }
            self._bases = {p: torch.empty_like(t) for p, t in self._fds_t.items()}
            for index, shard in self._shards.items():
                for pname in self._param_names:
                    path, offset = _maps_entry(shard[pname].data_ptr())
                    if not path or not os.path.isfile(path):
                        raise ValueError(
                            f"PLE embedding shard {index} {pname} is not a "
                            f"file-backed view ({path or 'anonymous'})"
                        )
                    if path not in self._fds:
                        self._fds[path] = os.open(path, os.O_RDONLY)
                    self._fds_t[pname][index] = self._fds[path]
                    self._bases[pname][index] = offset
        self._shards = {}
        self._bound = True

    def _gather_rows(self, num_tokens: int, pname: str) -> None:
        """Read one parameter's rows for ``_host_ids[:num_tokens]``."""
        ids = self._host_ids[:num_tokens].flatten()
        # Slice the token dimension before flattening all heads into rows.
        out = self._host_rows[pname][:num_tokens].flatten(0, 1).view(torch.uint8)
        if not self._fds:
            out.zero_()
            return
        if sys.platform != "linux":
            raise NotImplementedError("PLE host_file_gather requires Linux preadv")
        unique_ids, inverse = ids.unique(return_inverse=True)
        if unique_ids.numel() and not (
            0 <= unique_ids[0] <= unique_ids[-1] < self.org_vocab_size
        ):
            raise IndexError(f"PLE id out of range for {self.org_vocab_size} rows")
        shard = unique_ids // self._shard_size
        local = unique_ids - shard * self._shard_size
        page = mmap.PAGESIZE
        row_bytes = out.shape[1]
        start = self._bases[pname][shard] + local * row_bytes
        first, last = start // page, (start + row_bytes - 1) // page
        run = torch.ones_like(first, dtype=torch.bool)
        run[1:] = (first[1:] > last[:-1] + 1) | (shard[1:] != shard[:-1])
        fds, lows = (self._fds_t[pname][shard[run]].tolist(), first[run].tolist())
        # Queue every page read before the serial reads.
        for fd, lo, hi in zip(fds, lows, last[run.roll(-1)].tolist()):
            os.posix_fadvise(
                fd, lo * page, (hi - lo + 1) * page, os.POSIX_FADV_WILLNEED
            )
        # Read unique rows into a pageable scratch buffer (a few KiB per
        # step: the gather working set is ~17 rows with no cross-step
        # reuse), then expand into the pinned window. Scratch and window
        # never alias, so index_select is legal; the GPU-side copy happens
        # from the pinned staging buffer only.
        scratch = torch.empty(
            (unique_ids.numel(), row_bytes), dtype=torch.uint8, device="cpu"
        )
        scratch_rows = scratch.numpy()
        for row, fd, offset in zip(
            scratch_rows, self._fds_t[pname][shard].tolist(), start.tolist()
        ):
            if os.preadv(fd, [row], offset) != row_bytes:
                raise ValueError(
                    f"PLE shard file "
                    f"{os.readlink(f'/proc/self/fd/{fd}')} is truncated "
                    f"at offset {offset}"
                )
        torch.index_select(scratch, 0, inverse, out=out)

    def stage_rows(self, num_tokens: int) -> None:
        """Read the rows for ``_host_ids[:num_tokens]`` and stage them."""
        if self._shards is None or not self._bound:
            raise RuntimeError("PLE host file gather is unbound or was reloaded")
        ids = self._host_ids[:num_tokens].flatten()
        if self._nvfp4:
            # Host gathers packed bytes + scales; the GPU decodes. The
            # gathered rows are already in ``ids`` order, so the kernel's
            # row id is the gather index (0..numel), NOT the global ngram
            # id -- the gathered buffers only hold ``numel`` rows, and the
            # ids themselves live on the CPU.
            self._gather_rows(num_tokens, "weight")
            self._gather_rows(num_tokens, "weight_scale")
            packed = self._host_rows["weight"][:num_tokens].to(
                device=self._staging.device, non_blocking=True
            )
            scales = self._host_rows["weight_scale"][:num_tokens].to(
                device=self._staging.device, non_blocking=True
            )
            numel = ids.numel()
            decoded = torch.empty(
                (numel, self.embedding_dim),
                dtype=self.params_dtype,
                device=self._staging.device,
            )
            if numel:
                if self._row_ids is None or self._row_ids.numel() < numel:
                    self._row_ids = torch.arange(
                        numel,
                        device=self._staging.device,
                        dtype=torch.int64,
                    )
                row_ids = self._row_ids[:numel]
                _lookup_nvfp4_ple_embedding_kernel[(numel,)](
                    packed.flatten(0, 1),
                    scales.flatten(0, 1).view(torch.uint8),
                    self.weight_scale_2,
                    row_ids,
                    decoded,
                    self.embedding_dim,
                    0,
                    numel,
                    BLOCK_D=triton.next_power_of_2(self.embedding_dim),
                )
            heads = self._host_ids.shape[1]
            self._staging[:num_tokens] = decoded.reshape(
                num_tokens, heads, self.embedding_dim
            )
        else:
            self._gather_rows(num_tokens, "weight")
            self._staging[:num_tokens].copy_(
                self._host_rows["weight"][:num_tokens], non_blocking=True
            )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the rows staged for this step."""
        return self._staging[: hidden_states.shape[0]].flatten(-2)

    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        """Rows are staged in ``prepare_inputs``, so prefetch is a no-op."""
        return None

    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        """Rows are staged on-device in ``prepare_inputs``/``stage_rows``;
        forward reads the staging buffer directly."""
        return self._staging[:total_tokens].flatten(-2)


class Qwen4ExpNGramEmbeddingBase(nn.Module):
    """PLE layout, hash and checkpoint loader shared by AMD and NVIDIA."""

    _async_prefetch = False
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PLE_LAYER_PRIME = 10007

    @classmethod
    def _splitmix64(cls, value: int) -> int:
        """Mix an integer into a deterministic unsigned 64-bit value."""
        value = (value + cls._SPLITMIX_GAMMA) & cls._MASK64
        value = ((value ^ (value >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        value = ((value ^ (value >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (value ^ (value >> 31)) & cls._MASK64

    @staticmethod
    def _is_prime_64(value: int) -> bool:
        """Return whether a 64-bit integer is prime."""
        if value < 2:
            return False
        for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if value % prime == 0:
                return value == prime
        exponent = value - 1
        shifts = 0
        while exponent % 2 == 0:
            exponent //= 2
            shifts += 1
        for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
            if base % value == 0:
                continue
            witness = pow(base, exponent, value)
            if witness in (1, value - 1):
                continue
            for _ in range(shifts - 1):
                witness = pow(witness, 2, value)
                if witness == value - 1:
                    break
            else:
                return False
        return True

    @classmethod
    def _nth_prime_after(cls, start: int, count: int) -> int:
        """Return the ``count``-th prime strictly greater than ``start``."""
        prime = int(start)
        for _ in range(count):
            candidate = prime + 1
            if candidate <= 2:
                prime = 2
                continue
            if candidate % 2 == 0:
                candidate += 1
            while not cls._is_prime_64(candidate):
                candidate += 2
            prime = candidate
        return prime

    @classmethod
    def _make_layer_multipliers(
        cls,
        *,
        ngram_size: int,
        unigram_vocab_size: int,
        seed: int,
        ple_dense_layer_id: int,
    ) -> list[int]:
        """Build deterministic hash multipliers for one PLE layer."""
        max_multiplier = ((1 << 63) - 1) // unigram_vocab_size
        half_bound = max(1, max_multiplier // 2)
        base_seed = seed + cls._PLE_LAYER_PRIME * ple_dense_layer_id
        multipliers = []
        for index in range(ngram_size):
            value = base_seed + cls._SPLITMIX_GAMMA * (index + 1)
            multipliers.append(2 * (cls._splitmix64(value) % half_bound) + 1)
        return multipliers

    @classmethod
    def _make_vocab_layout(
        cls,
        *,
        ngram_vocab_size_base: int,
        ngram_heads: int,
        ple_dense_layer_id: int,
    ) -> tuple[list[int], list[int], int]:
        """Build per-head vocabulary sizes, offsets, and total row count."""
        sizes: list[int] = []
        offsets: list[int] = []
        offset = 0
        for local_head in range(ngram_heads):
            global_head = ple_dense_layer_id * ngram_heads + local_head
            size = cls._nth_prime_after(ngram_vocab_size_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(offset)
            offset += size
        return sizes, offsets, offset

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_dense_layer_id: int,
        max_total_tokens: int,
        *,
        data_parallel_rank: int,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
        use_sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.use_sequence_parallel = use_sequence_parallel
        self.embedding_dim = embedding_dim
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if embedding_dim % self.ngram_heads:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{embedding_dim} % {self.ngram_heads} != 0"
            )
        self.head_dim = embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.unigram_vocab_size = int(config.vocab_size)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 512))
        if self.split_ngram_parts <= 0:
            raise ValueError("split_ngram_parts must be positive")

        multipliers = self._make_layer_multipliers(
            ngram_size=self.ngram_size,
            unigram_vocab_size=self.unigram_vocab_size,
            seed=int(getattr(config, "seed", 1234)),
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "layer_multipliers",
            torch.tensor(multipliers, dtype=torch.long),
            persistent=True,
        )

        sizes, offsets, total_vocab_size = self._make_vocab_layout(
            ngram_vocab_size_base=int(config.ngram_vocab_size_base),
            ngram_heads=self.ngram_heads,
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(offsets, dtype=torch.long),
            persistent=True,
        )
        divisor = int(config.make_ngram_vocab_size_divisible_by)
        padded_vocab_size = ((total_vocab_size + divisor - 1) // divisor) * divisor
        embedding_prefix = f"{prefix}.ngram_embedding"
        embedding_quant_method = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
            quant_config,
            embedding_prefix,
            getattr(config, "ple_embedding_dtype", None),
        )
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        engram_config = get_current_vllm_config().engram_config
        embedding_cls = (
            Qwen4ExpPLEFileGatherEmbedding
            if engram_config is not None and engram_config.host_file_gather
            else Qwen4ExpPLEPinnedHostEmbedding
            if engram_config is not None and engram_config.cpu_offload
            else Qwen4ExpPLEDeviceEmbedding
        )
        # Each file-gather rank already has full rows. Only shard the tokens.
        self.use_reduce_scatter = (
            self.use_sequence_parallel
            and embedding_cls is not Qwen4ExpPLEFileGatherEmbedding
            and get_etp_group().world_size == get_tp_group().world_size
        )
        self.ngram_embedding = embedding_cls(
            padded_vocab_size,
            self.head_dim,
            params_dtype=params_dtype,
            padding_size=divisor,
            prefix=embedding_prefix,
            embedding_method=embedding_quant_method,
            num_ngram_heads=self.ngram_heads,
            max_total_tokens=max_total_tokens,
            data_parallel_rank=data_parallel_rank,
            reduce_results=not self.use_reduce_scatter,
        )
        if self._async_prefetch and self.ngram_embedding.supports_prefetch:
            # The side-stream lookup outlives eager-break args, whose
            # graph-pool storage later segments may reuse.
            self._prefetch_ids = torch.empty(
                max_total_tokens, self.ngram_heads, dtype=torch.long
            )
        weight = self.ngram_embedding.weight
        logger.info(
            "Initialized PLE embedding %s: quantization_method=%s, "
            "weight_dtype=%s, weight_device=%s, pinned=%s",
            embedding_prefix,
            type(embedding_quant_method).__name__,
            weight.dtype,
            weight.device,
            weight.is_pinned(),
        )

    @staticmethod
    def _shift_precompute(
        tokens: torch.Tensor, eos_token_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens.dim() != 2:
            raise ValueError("tokens must be a 2D tensor")
        batch_size, seq_len = tokens.shape
        positions = torch.arange(seq_len, device=tokens.device, dtype=torch.int64)
        eos_positions = torch.where(tokens == eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat(
            [
                eos_positions.new_full((batch_size, 1), -1),
                previous_eos_inclusive[:, :-1],
            ],
            dim=1,
        )
        return positions, positions.unsqueeze(0) - previous_eos - 1

    @staticmethod
    def _shift_apply(
        tokens: torch.Tensor,
        positions: torch.Tensor,
        position_in_segment: torch.Tensor,
        shift: int,
        eos_token_id: int,
    ) -> torch.Tensor:
        if shift == 0:
            return tokens
        source = positions - shift
        gather_indices = source.clamp_min(0).unsqueeze(0).expand(tokens.shape[0], -1)
        shifted = tokens.gather(1, gather_indices)
        valid = (source.unsqueeze(0) >= 0) & (position_in_segment >= shift)
        return torch.where(valid, shifted, tokens.new_full((), eos_token_id))

    def compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute n-gram embedding indices for the current request layout."""
        input_ids = input_ids.reshape(-1)
        num_reqs = query_start_loc.numel() - 1
        num_tokens = input_ids.shape[0]

        if input_ids.is_cuda:
            return ple_ngram_ids(
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                layer_multipliers=self.layer_multipliers,
                ngram_heads_vocab_sizes=self.ngram_heads_vocab_sizes,
                ngram_heads_offsets=self.ngram_heads_offsets,
                eos_token_id=self.eos_token_id,
                heads_per_ngram=self.heads_per_ngram,
                output=output,
            )
        input_ids = input_ids.long()
        query_start_loc = query_start_loc.long()
        positions = torch.arange(num_tokens, device=input_ids.device, dtype=torch.int64)
        packed = torch.full(
            (num_reqs, num_tokens),
            self.eos_token_id,
            device=input_ids.device,
            dtype=torch.int64,
        )
        request_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        request_indices.clamp_(max=num_reqs - 1)
        columns = (positions - query_start_loc[request_indices]).clamp(
            0, packed.shape[1] - 1
        )
        packed[request_indices, columns] = input_ids
        ngram_context = ngram_context[:num_reqs].to(
            device=input_ids.device, dtype=torch.long
        )

        context = torch.cat([ngram_context, packed], dim=-1)
        positions_2d, position_in_segment = self._shift_precompute(
            context, self.eos_token_id
        )
        shifted = [context]
        for shift in range(1, self.ngram_size):
            shifted.append(
                self._shift_apply(
                    context,
                    positions_2d,
                    position_in_segment,
                    shift,
                    self.eos_token_id,
                )
            )
        adjusted_columns = columns + self.ngram_size - 1
        id_blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for index in range(1, ngram):
                mixed = torch.bitwise_xor(
                    mixed, shifted[index] * self.layer_multipliers[index]
                )
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            ids = torch.remainder(mixed.unsqueeze(-1), sizes) + offsets
            id_blocks.append(ids[request_indices, adjusted_columns])
        return torch.cat(id_blocks, dim=-1)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load hash buffers and checkpoint-split embedding rows."""
        persistent_buffers = {
            "layer_multipliers": self.layer_multipliers,
            "ngram_heads_offsets": self.ngram_heads_offsets,
            "ngram_heads_vocab_sizes": self.ngram_heads_vocab_sizes,
        }
        loaded: set[str] = set()
        regular_weights: list[tuple[str, torch.Tensor]] = []
        shard_prefix = "ngram_embedding.shard_"
        embedding = self.ngram_embedding
        method = getattr(embedding, "embedding_method", None)
        nvfp4_method = (
            method if isinstance(method, Qwen4ExpPLENvFp4EmbeddingMethod) else None
        )
        # NVFP4 tables split their block scales into shards like the rows.
        shard_parameters = ("weight", "weight_scale") if nvfp4_method else ("weight",)
        shard_size = (
            embedding.org_vocab_size + self.split_ngram_parts - 1
        ) // self.split_ngram_parts

        for name, loaded_weight in weights:
            leaf_name = name.rsplit(".", 1)[-1]
            if leaf_name.startswith("hashstats_") or leaf_name == "token_lookup":
                continue
            if name in persistent_buffers:
                buffer = persistent_buffers[name]
                if buffer.shape != loaded_weight.shape:
                    raise ValueError(
                        f"Shape mismatch for {name}: expected "
                        f"{tuple(buffer.shape)}, got {tuple(loaded_weight.shape)}"
                    )
                buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
                loaded.add(name)
                continue
            if name.startswith(shard_prefix):
                shard_text, _, suffix = name[len(shard_prefix) :].partition(".")
                if not shard_text.isdigit() or suffix not in shard_parameters:
                    regular_weights.append((name, loaded_weight))
                    continue
                shard_index = int(shard_text)
                if shard_index >= self.split_ngram_parts:
                    raise ValueError(
                        f"PLE embedding shard index {shard_index} exceeds "
                        f"split_ngram_parts={self.split_ngram_parts}"
                    )
                checkpoint_start = shard_index * shard_size
                expected_rows = max(
                    0,
                    min(shard_size, embedding.org_vocab_size - checkpoint_start),
                )
                parameter = getattr(embedding, suffix)
                expected_shape = (expected_rows, parameter.shape[1])
                if tuple(loaded_weight.shape) != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for PLE embedding shard {shard_index} "
                        f"{suffix}: expected {expected_shape}, got "
                        f"{tuple(loaded_weight.shape)}"
                    )
                # A cast would silently reinterpret packed E2M1 bytes.
                if nvfp4_method is not None and loaded_weight.dtype != parameter.dtype:
                    raise ValueError(
                        f"NVFP4 PLE shard {shard_index} {suffix} requires "
                        f"{parameter.dtype}, got {loaded_weight.dtype}"
                    )
                if isinstance(embedding, Qwen4ExpPLEFileGatherEmbedding):
                    embedding.accept_checkpoint_shard(
                        shard_index,
                        loaded_weight,
                        shard_size,
                        param_name=suffix,
                    )
                    loaded.add(f"ngram_embedding.{suffix}")
                    continue
                parameter.weight_loader(
                    parameter,
                    loaded_weight,
                    checkpoint_start=checkpoint_start,
                )
                loaded.add(f"ngram_embedding.{suffix}")
                continue
            if nvfp4_method is not None and name in (
                "ngram_embedding.weight",
                "ngram_embedding.weight_scale",
            ):
                raise ValueError(
                    f"NVFP4 PLE tables must be stored as {shard_prefix}<i>.weight "
                    f"and {shard_prefix}<i>.weight_scale shards, got unsharded {name}"
                )
            # Quark exports may store BF16/FP8 tables as a single tensor.
            if name == "ngram_embedding.weight" and isinstance(
                embedding, Qwen4ExpPLEFileGatherEmbedding
            ):
                shape = (embedding.org_vocab_size, embedding.embedding_dim)
                if tuple(loaded_weight.shape) != shape:
                    raise ValueError(
                        "Shape mismatch for the unsharded PLE embedding: expected "
                        f"{shape}, got {tuple(loaded_weight.shape)}"
                    )
                embedding.accept_checkpoint_shard(0, loaded_weight, shape[0])
                loaded.add(name)
                continue
            regular_weights.append((name, loaded_weight))

        if regular_weights:
            loaded.update(AutoWeightsLoader(self).load_weights(regular_weights))
        return loaded


class Qwen4ExpNGramEmbedding(Qwen4ExpNGramEmbeddingBase):
    _async_prefetch = True

    def _sp_shard_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Shard embedding token rows, optionally reducing vocabulary contributions."""
        # Each embedding element has one vocabulary owner, including FP8 bytes.
        output_dtype = embeddings.dtype
        if is_fp8(embeddings):
            embeddings = embeddings.view(torch.int8)
        if self.use_reduce_scatter:
            embeddings = sp_reduce_scatter(embeddings)
        else:
            embeddings = sp_shard(embeddings)
        return embeddings.view(output_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        """Return full embeddings or a token shard after combining vocabulary owners."""
        embedding = self.ngram_embedding
        if embedding.supports_prefetch or isinstance(
            embedding, Qwen4ExpPLEFileGatherEmbedding
        ):
            # Prefetch contains full tokens even when hidden states are sharded.
            embeddings = embedding.finalize_prefetch(total_tokens=input_ids.shape[0])
        else:
            ngram_ids = self.compute_ngram_ids(
                input_ids, query_start_loc, ngram_context
            )
            embeddings = embedding(ngram_ids).flatten(-2)
        if not self.use_sequence_parallel:
            return embeddings
        return self._sp_shard_embeddings(embeddings)

    def start_prefetch(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> None:
        """Start the pinned lookup while the preceding decoder layer runs."""
        embedding = self.ngram_embedding
        if not embedding.supports_prefetch:
            return
        ngram_ids = self.compute_ngram_ids(
            input_ids,
            query_start_loc,
            ngram_context,
            output=self._prefetch_ids[: input_ids.numel()],
        )
        embedding.start_prefetch(ngram_ids)


def stage_checkpoint_rows(
    modules: Sequence[Qwen4ExpNGramEmbeddingBase],
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
) -> None:
    """Stage host-file-gather PLE rows for one step behind a single stream sync."""
    num_tokens = input_ids.shape[0]
    for module in modules:
        ids = module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
        module.ngram_embedding._host_ids[:num_tokens].copy_(ids, non_blocking=True)
    if input_ids.device.type != "cpu":
        with gpu_sync_allowed():
            torch.accelerator.current_stream().synchronize()
    for module in modules:
        module.ngram_embedding.stage_rows(num_tokens)
