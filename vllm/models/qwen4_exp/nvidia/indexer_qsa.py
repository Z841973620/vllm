# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility import for the QSA indexer module's former name."""

from .qsa_indexer import QSAIndexer, _supports_fused_pre_indexer, apply_qsa_rope

__all__ = ["QSAIndexer", "apply_qsa_rope", "_supports_fused_pre_indexer"]
