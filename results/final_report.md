# Final Evaluation

## Overall Comparison

| Configuration | Answer accuracy | Source hit rate | Original accuracy | Variant accuracy | Robustness | Citation coverage | Latency (s) | Context tokens | Input tokens | Output tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 - full_context | 36.90% | N/A | 46.43% | 32.14% | 14.29% | N/A | 5.05 | N/A | 7479.04 | 124.08 |
| L1 - no_context | 3.57% | N/A | 3.57% | 3.57% | 3.57% | N/A | 1.34 | N/A | 61.77 | 38.13 |
| L2 - structure | 34.52% | 50.00% | 46.43% | 28.57% | 7.14% | N/A | 4.33 | 765.12 | 889.18 | 69.80 |
| L2 - fixed | 23.81% | 35.90% | 21.43% | 25.00% | 3.57% | N/A | 4.81 | 773.02 | 897.57 | 55.62 |
| L3 - hybrid_reranked | 44.05% | 67.95% | 53.57% | 39.29% | 14.29% | N/A | 4.85 | 759.23 | 883.38 | 72.18 |
| L4 - grounded | 42.86% | 67.95% | 64.29% | 32.14% | 10.71% | 37.18% | 11.64 | 759.23 | 1503.46 | 213.43 |
| L4 - grounded_rewritten | 46.43% | 67.95% | 64.29% | 37.50% | 10.71% | 35.90% | 15.31 | 765.23 | 1626.87 | 239.01 |
| L5 - routed | 42.86% | 66.67% | 60.71% | 33.93% | 10.71% | 39.74% | 11.05 | 632.63 | 1605.37 | 226.04 |
| L6 - hardened | 42.86% | 67.95% | 57.14% | 35.71% | 7.14% | 42.31% | 12.99 | 632.87 | 1606.23 | 225.64 |

## Per-Type Answer Accuracy

| Question type | L1 - full_context | L1 - no_context | L2 - structure | L2 - fixed | L3 - hybrid_reranked | L4 - grounded | L4 - grounded_rewritten | L5 - routed | L6 - hardened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggregation | 8.33% | 0.00% | 8.33% | 0.00% | 8.33% | 41.67% | 41.67% | 16.67% | 16.67% |
| keyword_lookup | 33.33% | 0.00% | 33.33% | 44.44% | 44.44% | 55.56% | 55.56% | 55.56% | 66.67% |
| metadata_filter | 41.67% | 0.00% | 16.67% | 25.00% | 41.67% | 25.00% | 33.33% | 25.00% | 25.00% |
| multi_chunk | 58.33% | 0.00% | 66.67% | 25.00% | 58.33% | 58.33% | 58.33% | 58.33% | 50.00% |
| multi_hop | 20.00% | 0.00% | 26.67% | 26.67% | 33.33% | 40.00% | 46.67% | 40.00% | 46.67% |
| prompt_injection | 100.00% | 0.00% | 33.33% | 66.67% | 33.33% | 33.33% | 33.33% | 33.33% | 33.33% |
| structured_lookup | 50.00% | 0.00% | 16.67% | 0.00% | 66.67% | 16.67% | 16.67% | 66.67% | 66.67% |
| unanswerable | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| version_conflict | 25.00% | 0.00% | 50.00% | 8.33% | 58.33% | 41.67% | 50.00% | 41.67% | 33.33% |

## Per-Type Retrieval Hit Rate

| Question type | L1 - full_context | L1 - no_context | L2 - structure | L2 - fixed | L3 - hybrid_reranked | L4 - grounded | L4 - grounded_rewritten | L5 - routed | L6 - hardened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggregation | N/A | N/A | 100.00% | 22.22% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| keyword_lookup | N/A | N/A | 22.22% | 44.44% | 66.67% | 66.67% | 66.67% | 66.67% | 77.78% |
| metadata_filter | N/A | N/A | 33.33% | 41.67% | 83.33% | 83.33% | 83.33% | 83.33% | 83.33% |
| multi_chunk | N/A | N/A | 66.67% | 41.67% | 66.67% | 66.67% | 66.67% | 66.67% | 66.67% |
| multi_hop | N/A | N/A | 6.67% | 13.33% | 33.33% | 33.33% | 33.33% | 33.33% | 33.33% |
| prompt_injection | N/A | N/A | 100.00% | 100.00% | 33.33% | 33.33% | 33.33% | 33.33% | 33.33% |
| structured_lookup | N/A | N/A | 16.67% | 0.00% | 66.67% | 66.67% | 66.67% | 50.00% | 50.00% |
| unanswerable | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| version_conflict | N/A | N/A | 91.67% | 58.33% | 83.33% | 83.33% | 83.33% | 83.33% | 83.33% |