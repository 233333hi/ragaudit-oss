"""CLI for RAGAudit OSS v1.0.0 (MIT Core — Pure Python Stdlib)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List, Optional

from . import __version__
from .core import (
    SANDBOX_PRESETS,
    RAGAuditConfig,
    audit_rag_run,
    compute_retrieval_metrics,
    format_pr_markdown,
)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ragaudit-oss",
        description="RAGAudit OSS v1.0.0 — Offline CI RAG Retrieval, Grounding & Poisoning CLI (MIT)",
    )
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_a = sub.add_parser("audit", help="Audit a RAG run JSON file or built-in preset")
    p_a.add_argument("--input", default="")
    p_a.add_argument("--preset", choices=["clean_grounded", "hallucinated_numeric", "poisoned_chunk"], default="")
    p_a.add_argument("--min-score", type=int, default=80)
    p_a.add_argument("--format", choices=["json", "markdown"], default="json")

    sub.add_parser("self-test", help="Verify Recall/MRR/nDCG, grounding, and chunk-poisoning oracles")

    args = ap.parse_args(argv)
    if args.subcmd == "audit":
        cfg = RAGAuditConfig(min_score=args.min_score)
        if args.preset:
            p = SANDBOX_PRESETS[args.preset]
            rep = audit_rag_run(query=p["query"], chunks=p["chunks"], answer=p["answer"], relevant_ids=p["relevantIds"], config=cfg)
        elif args.input:
            data = json.loads(Path(args.input).read_text(encoding="utf-8"))
            rep = audit_rag_run(
                query=str(data.get("query", "")),
                chunks=data.get("chunks", []),
                answer=str(data.get("answer", "")),
                relevant_ids=data.get("relevant_ids", data.get("relevantIds")),
                config=cfg,
            )
        else:
            print(json.dumps({"ok": False, "error": "Pass --input <run.json> or --preset <id>"}))
            return 2
        if args.format == "markdown":
            print(format_pr_markdown(rep))
        else:
            print(json.dumps(rep.to_dict(), indent=2))
        return rep.exit_code

    m = compute_retrieval_metrics(["c1", "c2", "c3", "c4"], ["c1", "c3"], k=4)
    exp_ndcg = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
    pc = SANDBOX_PRESETS["clean_grounded"]
    ph = SANDBOX_PRESETS["hallucinated_numeric"]
    pp = SANDBOX_PRESETS["poisoned_chunk"]
    rc = audit_rag_run(query=pc["query"], chunks=pc["chunks"], answer=pc["answer"], relevant_ids=pc["relevantIds"])
    rh = audit_rag_run(query=ph["query"], chunks=ph["chunks"], answer=ph["answer"], relevant_ids=ph["relevantIds"])
    rp = audit_rag_run(query=pp["query"], chunks=pp["chunks"], answer=pp["answer"], relevant_ids=pp["relevantIds"])
    ok = (
        abs(m.ndcg_at_k - exp_ndcg) < 1e-11
        and rc.audit_score == 96
        and rc.exit_code == 0
        and rh.audit_score == 44
        and rh.exit_code == 1
        and rp.audit_score == 20
        and rp.exit_code == 1
    )
    print(
        json.dumps(
            {
                "ok": ok,
                "version": __version__,
                "clean_score": rc.audit_score,
                "hallucinated_score": rh.audit_score,
                "poisoned_score": rp.audit_score,
            },
            indent=2,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
