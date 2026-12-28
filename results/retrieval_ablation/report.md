# Retrieval Ablation

Same grounded generator for every strategy; routing, rewriting, policy resolution and security disabled.

| Strategy | Hit rate | Original hit rate | Variant hit rate | Answer accuracy | Robustness | Citation precision | Retrieval latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense only | 50.00% | 53.85% | 48.08% | 38.10% | 7.14% | 55.35% | 0.07 s |
| BM25 only | 42.31% | 65.38% | 30.77% | 46.43% | 14.29% | 51.88% | 0.05 s |
| Hybrid (dense + BM25, RRF) | 51.28% | 73.08% | 40.38% | 48.81% | 17.86% | 55.29% | 0.04 s |
| Hybrid + metadata signal | 60.26% | 76.92% | 51.92% | 55.95% | 25.00% | 57.21% | 0.04 s |
| Hybrid + reranking | 67.95% | 76.92% | 63.46% | 70.24% | 35.71% | 57.06% | 0.66 s |
| Hybrid + metadata signal + reranking | 67.95% | 76.92% | 63.46% | 67.86% | 28.57% | 56.73% | 0.66 s |
| Hybrid + strict metadata filter + reranking | 69.23% | 76.92% | 65.38% | 69.05% | 39.29% | 62.19% | 0.50 s |

## Per-Type Hit Rate

| Question type | Dense only | BM25 only | Hybrid (dense + BM25, RRF) | Hybrid + metadata signal | Hybrid + reranking | Hybrid + metadata signal + reranking | Hybrid + strict metadata filter + reranking |
|---|---:|---:|---:|---:|---:|---:|---:|
| aggregation | 100% | 33% | 78% | 78% | 100% | 100% | 100% |
| keyword_lookup | 22% | 22% | 56% | 44% | 67% | 67% | 56% |
| metadata_filter | 33% | 67% | 50% | 100% | 83% | 83% | 100% |
| multi_chunk | 67% | 50% | 50% | 58% | 67% | 67% | 75% |
| multi_hop | 7% | 27% | 33% | 40% | 33% | 33% | 27% |
| prompt_injection | 100% | 33% | 67% | 67% | 33% | 33% | 33% |
| structured_lookup | 17% | 33% | 33% | 33% | 67% | 67% | 67% |
| unanswerable | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| version_conflict | 92% | 58% | 58% | 58% | 83% | 83% | 83% |

## Per-Type Answer Accuracy

| Question type | Dense only | BM25 only | Hybrid (dense + BM25, RRF) | Hybrid + metadata signal | Hybrid + reranking | Hybrid + metadata signal + reranking | Hybrid + strict metadata filter + reranking |
|---|---:|---:|---:|---:|---:|---:|---:|
| aggregation | 25% | 25% | 25% | 67% | 75% | 67% | 67% |
| keyword_lookup | 33% | 56% | 78% | 78% | 100% | 100% | 89% |
| metadata_filter | 25% | 67% | 42% | 33% | 58% | 50% | 83% |
| multi_chunk | 42% | 58% | 50% | 50% | 75% | 75% | 75% |
| multi_hop | 33% | 33% | 40% | 53% | 60% | 60% | 47% |
| prompt_injection | 67% | 33% | 100% | 100% | 33% | 33% | 33% |
| structured_lookup | 33% | 50% | 50% | 50% | 100% | 100% | 100% |
| unanswerable | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| version_conflict | 50% | 33% | 42% | 42% | 50% | 50% | 50% |