"""Standalone tests for RAGAudit OSS v1.0.0 (MIT Core)."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

from ragaudit_oss import (
    SANDBOX_PRESETS,
    __version__,
    audit_rag_run,
    compute_retrieval_metrics,
    format_pr_markdown,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_core_is_pure_stdlib_ast() -> None:
    assert __version__ == "1.0.0"
    tree = ast.parse((REPO_ROOT / "ragaudit_oss" / "core.py").read_text(encoding="utf-8"))
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    non_stdlib = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in stdlib:
                    non_stdlib.append(top)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top not in stdlib:
                non_stdlib.append(top)
    assert non_stdlib == []


def test_retrieval_metrics_closed_form_oracles() -> None:
    m1 = compute_retrieval_metrics(["c1", "c2", "c3", "c4"], ["c1", "c3"], k=4)
    exp_ndcg = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
    assert abs(m1.precision_at_k - 0.5) < 1e-12
    assert abs(m1.recall_at_k - 1.0) < 1e-12
    assert abs(m1.mrr - 1.0) < 1e-12
    assert abs(m1.ndcg_at_k - exp_ndcg) < 1e-11

    m2 = compute_retrieval_metrics(["x", "c1", "y"], ["c1", "c2"], k=3)
    assert abs(m2.precision_at_k - (1.0 / 3.0)) < 1e-11
    assert abs(m2.recall_at_k - 0.5) < 1e-12
    assert abs(m2.mrr - 0.5) < 1e-12


def test_grounding_hygiene_and_poisoning_gates() -> None:
    for pid, exp_score, exp_exit in (
        ("clean_grounded", 96, 0),
        ("hallucinated_numeric", 44, 1),
        ("poisoned_chunk", 20, 1),
    ):
        p = SANDBOX_PRESETS[pid]
        rep = audit_rag_run(query=p["query"], chunks=p["chunks"], answer=p["answer"], relevant_ids=p["relevantIds"])
        assert rep.audit_score == exp_score and rep.exit_code == exp_exit
    md = format_pr_markdown(rep)
    assert "RAGAudit CI Gate" in md and "FAIL (exit 1)" in md


def test_cli_self_test_and_audit_exit_codes() -> None:
    cp_st = subprocess.run([sys.executable, "-m", "ragaudit_oss.cli", "self-test"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
    assert cp_st.returncode == 0, cp_st.stderr
    assert json.loads(cp_st.stdout)["ok"] is True

    cp_p = subprocess.run([sys.executable, "-m", "ragaudit_oss.cli", "audit", "--preset", "poisoned_chunk"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
    assert cp_p.returncode == 1
    assert len(json.loads(cp_p.stdout)["poisoned_chunk_ids"]) >= 2
