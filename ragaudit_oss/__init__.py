"""RAGAudit OSS Core v1.0.0 (MIT) — Zero-dependency offline CI RAG quality & poisoning auditor."""

from __future__ import annotations

from .core import (
    SANDBOX_PRESETS,
    AuditFinding,
    ChunkHygieneStats,
    RAGAuditConfig,
    RAGAuditReport,
    RetrievalMetrics,
    audit_chunk_hygiene,
    audit_citations_and_numbers,
    audit_rag_run,
    compute_retrieval_metrics,
    estimate_tokens,
    format_pr_markdown,
    grade_from_score,
    scan_chunk_poisoning,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "SANDBOX_PRESETS",
    "RAGAuditConfig",
    "RetrievalMetrics",
    "ChunkHygieneStats",
    "AuditFinding",
    "RAGAuditReport",
    "estimate_tokens",
    "compute_retrieval_metrics",
    "audit_chunk_hygiene",
    "audit_citations_and_numbers",
    "scan_chunk_poisoning",
    "audit_rag_run",
    "grade_from_score",
    "format_pr_markdown",
]
