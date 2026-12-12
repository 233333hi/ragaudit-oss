# RAGAudit OSS v1.0.0: Offline CI RAG Retrieval, Grounding & Poisoning CLI

![RAGAudit Banner](docs/assets/ragaudit-github-og-1280x640.png)

**Catch Recall@K drops, near-duplicate chunk bloat, ungrounded numeric claims, dangling citations, and indirect context poisoning in CI — zero LLM API calls and zero external runtime packages.**

RAG pipelines regress silently when chunk sizes shift, duplicate docs crowd out top-K hits, generated answers invent SLA numbers or cite missing `[chunk_id]` tags, or untrusted retrieved text carries hidden prompt-injection directives. RAGAudit OSS audits retrieval, chunk hygiene, grounding, and context safety in pure Python stdlib and exits `1` on CI regressions.

- **Try Live in Browser (Zero Install):** [RAGAudit Live Sandbox](https://caliperdev.site/playgrounds/ragaudit_live_sandbox.html)
- **AI Developer Tools Portal:** [CaliperDev DevTools (`caliperdev.site/devtools.html`)](https://caliperdev.site/devtools.html)
- **Pro Edition Checkout (itch.io):** [https://lllooo165.itch.io/ragaudit-pro](https://lllooo165.itch.io/ragaudit-pro)

## Core Capabilities (Pure Python Stdlib, 0 External Deps)

1. **Exact Retrieval Metrics (`25 pts`)**: Closed-form `Precision@K`, `Recall@K`, `MRR`, and `nDCG@K` in `[0.0, 1.0]`.
2. **Chunk Hygiene & Duplicate-Bloat Auditor (`20 pts`)**: Flags Jaccard near-duplicate chunk pairs (`>= 0.80`), oversized or tiny chunks, and duplicate token waste percentage.
3. **Citation & Numeric Grounding Gate (`30 pts`)**: Catches dangling `[chunk_id]` tags and unsupported numbers/percentages in generated answers (`HIGH`, `exit 1`).
4. **Indirect Prompt-Injection Scanner (`25 pts`)**: Detects instruction-override, secret-exfiltration, delimiter-hijack, and covert tool/shell directives inside retrieved chunks (`HIGH`, `exit 1`).

## 30-Second Quickstart

```bash
pip install -e .

# 1. Verify all retrieval, grounding & poisoning oracles (< 100 ms)
python -m ragaudit_oss.cli self-test

# 2. Audit a RAG run JSON file in CI (exit 1 on HIGH findings or score < 80)
python -m ragaudit_oss.cli audit --input rag_run.json --min-score 80 --format markdown

# 3. Run built-in failing scenario presets
python -m ragaudit_oss.cli audit --preset hallucinated_numeric
python -m ragaudit_oss.cli audit --preset poisoned_chunk
```

## MIT Core vs RAGAudit Pro v1.0.0

![RAGAudit Pro Feature Card](docs/assets/ragaudit-feature-1200x675.png)

| Capability | RAGAudit OSS v1.0.0 (MIT, Free) | RAGAudit Pro v1.0.0 (`$29` Indie / `$79` Team / `$199` Org) |
|---|:---:|:---:|
| Exact Recall@K, Precision@K, MRR & nDCG@K + Duplicate-Bloat Auditor | Included | Included |
| Dangling-Citation, Ungrounded-Number & Context-Poisoning CI Gate (`exit 1`) | Included | Included |
| Printable Light/Dark HTML RAG Audit Scorecard (`--html-out`, 0 CDNs) | No | **Included (`ragaudit.report`)** |
| Direct `--json-out` / `--markdown-out` CI Artifact Writers & `benchmark` CLI | No | **Included** |
| Offline `RAGA` Ed25519 Commercial License (`1 / 5 / Unlimited` seats, 14-day refund) | MIT | **Included** |

- **Direct Checkout (itch.io, $29 Indie / $79 Team / $199 Org):** [https://lllooo165.itch.io/ragaudit-pro](https://lllooo165.itch.io/ragaudit-pro)
- **AI DevTools Hub:** [https://caliperdev.site/devtools.html](https://caliperdev.site/devtools.html)

## License

MIT License (see [LICENSE](LICENSE)).
