"""Shale coding harness (Milestone 1): OpenAI-compatible client, symbol-aware context
packer, fuzzy SEARCH/REPLACE patcher, and parallel git-worktree verifier."""

from .client import ShaleClient
from .context_packer import Symbol, pack_context, index_file_symbols, search_repo
from .patcher import PatchBlock, PatchResult, parse_patch_blocks, apply_patch_blocks, strip_think_prefix
from .verifier import CandidateResult, compress_error_output, verify_candidates_parallel

__all__ = [
    "ShaleClient",
    "Symbol",
    "pack_context",
    "index_file_symbols",
    "search_repo",
    "PatchBlock",
    "PatchResult",
    "parse_patch_blocks",
    "apply_patch_blocks",
    "strip_think_prefix",
    "CandidateResult",
    "compress_error_output",
    "verify_candidates_parallel",
]
