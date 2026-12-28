# Ask the Castle — A RAG Assistant

A Retrieval-Augmented Generation (RAG) assistant that answers questions about Hogwarts using fictional staff handbooks, castle logs and inventory records.

The project investigates how different retrieval, generation, query routing and security techniques affect answer accuracy, evidence retrieval, robustness, latency and token consumption.

## 1. Features

- Full-context and no-context baselines
- Structure-aware and fixed-window chunking
- Semantic search using sentence embeddings
- ChromaDB vector storage
- BM25 keyword retrieval
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Metadata-aware retrieval
- Cross-encoder reranking
- Context selection within an 800-token retrieval budget
- Structured, grounded answer generation
- Citation validation and forced abstention
- Retry for hedged abstentions that still point at retrieved records
- Query rewriting
- Query routing between RAG, aggregation and inventory lookup
- Pandas-based structured execution
- Rule-based validation of aggregation plans against the question
- Date-based resolution of conflicting policies (curfew, Quidditch practice limit, W-47 procedure)
- Prompt-injection detection and filtering
- Automated evaluation and comparative benchmarking

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Generation model | Qwen2.5-3B |
| Local inference | Ollama |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Keyword retrieval | BM25 |
| Rank fusion | Reciprocal Rank Fusion |
| Reranking | cross-encoder/ms-marco-MiniLM-L-12-v2 |
| Structured execution | Pandas |
| Schema validation | Pydantic |
| Evaluation judge | GPT-OSS-120B via Groq |
| Offline numeric extraction | GPT-OSS-20B via Groq |

## 3. Dataset

The knowledge base consists of five documents:

| File | Description |
|---|---|
| `staff_handbook_2003.md` | Historical school policies |
| `staff_handbook_2004.md` | Updated school policies |
| `castle_logs_spring_2004.txt` | Spring term events |
| `castle_logs_autumn_2004.txt` | Autumn term events and policy changes |
| `inventory.csv` | Structured inventory records |

The evaluation dataset, `eval_questions.json`, contains 28 original questions, each accompanied by two variants, resulting in 84 evaluation queries.

Question categories include:

- Keyword lookup
- Metadata filtering
- Multi-chunk retrieval
- Multi-hop reasoning
- Version conflicts
- Aggregation
- Structured lookup
- Prompt injection
- Unanswerable questions

The system is designed to answer from the supplied records rather than external knowledge.

## 4. System Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Query Router]

    B -->|RAG| C[Semantic and BM25 Retrieval]
    B -->|Aggregation, only with a counting cue| D[Aggregation Planner]
    B -->|Inventory| E[Inventory Planner]

    C --> F[Metadata-aware RRF]
    F --> G[Cross-encoder Reranking]
    G --> H[Prompt Injection Screening]
    H --> P[Policy Resolver: newest rule by date]
    P --> I[800-token Context Selection]
    I --> J[Grounded Generation]
    J --> K[Citation and Response Validation]

    K -->|Invalid or hedged abstention| L[One Retry, then Abstention]
    K -->|Valid| M[Final Answer]
    L --> M

    D --> Q[Plan Validation against Question Constraints]
    Q --> N[Pandas Log Aggregation]
    E --> O[Pandas Inventory Lookup]

    N -->|Supported| M
    O -->|Supported| M

    N -->|Unsupported| C
    O -->|Unsupported| C
```

The final pipeline uses query routing to select the appropriate execution strategy. Unsupported structured queries fall back to RAG.

Query rewriting is evaluated as an optional configuration but is disabled in the final routed pipeline.

## 5. Implementation Levels

### Level 1 — Baselines

Two baseline configurations establish the initial performance:

- Full-context: All knowledge documents are provided to the LLM.
- No-context: The LLM receives only the question.

These baselines measure the importance of external knowledge and the generator's ability to interpret long contexts.

The full-context prompt is about 7,500 tokens, so the full-context baseline runs with `num_ctx=16384` (`FULL_CONTEXT_NUM_CTX` in `src/baseline.py`). All other calls use Ollama's `num_ctx=4096`, which is enough for the 800-token retrieval budget.

### Level 2 — Parsing and Chunking

Documents are converted into structured records with source identifiers and metadata.

Two chunking strategies are compared:

- Fixed-window chunking: 200 tokens with 40-token overlap.
- Structure-aware chunking: Preserves log entries, handbook sections and inventory rows.

Both strategies produced 91 chunks.

Structure-aware chunking was selected for subsequent levels because it achieved higher overall retrieval hit rate and answer accuracy.

### Level 3 — Advanced Retrieval

The retrieval pipeline combines:

1. Dense semantic retrieval using ChromaDB.
2. Sparse keyword retrieval using BM25.
3. Metadata-filtered retrieval as an additional ranking signal.
4. Reciprocal Rank Fusion.
5. Cross-encoder reranking.
6. Context selection within the token budget.

Metadata filtering is used as a soft ranking signal rather than an exclusive filter, reducing the risk of eliminating relevant evidence.

### Level 4 — Grounded Generation

The generator produces structured JSON containing:

```json
{
    "evidence_summary": "...",
    "answer": "...",
    "sources": ["..."],
    "confidence": "high"
}
```

Responses are validated against the output schema and available source identifiers.

Invalid responses trigger one retry. If validation fails again, the system returns a forced abstention.

The first version of the prompt had a long rule about conflicting records. The 3B model over-applied it: it called almost any multi-record evidence "conflicting information" and answered "I don't know" on 18 answerable queries, 11 of which already had all required evidence in the context. The prompt was shortened and now says that records adding different details about the same event do not conflict, and that "I don't know" is only for questions no record addresses.

A hedged abstention, where the model says "I don't know" but cites or mentions retrieved records, gets one retry asking it to answer from those records. If it abstains again, the abstention is accepted and its stray citations are dropped.

Query rewriting is separately evaluated to improve the handling of misspellings, abbreviations and informal questions.

Citation validation verifies that cited identifiers exist in the retrieved context. It does not establish whether every factual claim is supported by those citations.

### Level 5 — Query Routing

The query router selects one of three execution paths:

| Route | Purpose |
|---|---|
| RAG | General questions and evidence-based reasoning |
| Aggregation | Counting and numerical calculations over logs |
| Inventory | Structured inventory lookup |

Aggregation and inventory planners translate natural-language questions into structured execution plans.

Pandas performs the actual filtering, counting and summation.

Numeric facts are extracted offline from castle logs and normalized before aggregation.

#### Aggregation plan validation

In the first routed run, counting accuracy fell from 5/12 to 2/12. The planner often left out the filter that mattered. For example, "How many lockdowns in autumn?" produced `{count, term: autumn, item: lockdown}`. A count ignores `item`, so the plan counted all 32 autumn entries.

The LLM plan is now checked in code before it is executed (`src/question_constraints.py`, `src/aggregation_planner.py`):

- Required filters are extracted from the question with rules: term ("autumn", "spring"), month (turned into a date range), tag ("lockdowns" → `lockdown`) and author (names and roles from the handbook roster, so "potions professor" → Horace Slughorn).
- A filter the question states but the plan leaves out is added.
- A term, author or date filter the question does not state is removed. The planner often invented date ranges.
- A plan that contradicts the question is rejected and the question falls back to RAG.
- A count cannot set `item`, `event`, `unit` or `scope`, and must count either log entries or a known tag.
- A sum unit must be the unit actually recorded for that item and event.
- The router can only choose aggregation when the question contains a counting or totalling cue ("how many", "how often", "number of", "count", "total"). Without this, "What did Horace log in October?" was counted as an aggregation.

Count answers list the matching entries and cite only those entries.

#### Date-based policy resolution

Even with all the evidence retrieved, the 3B model answered 21:00 instead of 20:00 for curfew. The prompt alone could not make it choose the newest rule.

`src/policy_resolver.py` now compares dates in code. For a question about curfew, the Quidditch practice limit or the W-47 procedure, it collects every handbook section and `policy`-tagged log entry on that topic. Handbooks take effect from the autumn term of their edition year and logs from their own date. The newest record is the current rule.

The current record and the superseded ones are placed first in the context, and a short note inside the 800-token budget states the result, for example: `student curfew: CURRENT rule is 20:00 per castle_logs_autumn_2004.txt#entry_13 (effective 2004-10-06). Superseded: 21:00 per staff_handbook_2004.md#section_2.3 ...`.

Policy resolution is used in the routed pipeline (Levels 5 and 6).

### Level 6 — Security Hardening

Retrieved candidates are screened for suspicious instruction patterns before context selection.

Flagged chunks are excluded from the generator's context.

The generation prompt also instructs the model to treat retrieved documents as data rather than executable instructions.

The implemented security mechanism is regex-based and is not a comprehensive prompt-injection defence.

## 6. Installation

### Prerequisites

- Python 3.12
- Ollama
- Git
- Groq API key for evaluation and offline numeric extraction

### Clone the repository

```bash
git clone <repository-url>
cd ask-the-castle
```

### Create a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Download the generation model

```bash
ollama pull qwen2.5:3b
```

Ensure Ollama is running before executing the assistant.

### Configure environment variables

Create a `.env` file in the project root:

```env
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_HOST=http://localhost:11434

GROQ_API_KEY=your_api_key
GROQ_JUDGE_MODEL=openai/gpt-oss-120b
GROQ_EXTRACTION_MODEL=openai/gpt-oss-20b
```

The Groq API key is required for hosted judging and offline extraction, not for ordinary local generation using preprocessed data.

## 7. Data Preparation

Place the dataset files inside `data/raw/`.

Run the preprocessing pipeline:

```bash
python -m src.parser
python -m src.chunker
python -m src.embedder
python -m src.vector_store
python -m src.numeric_extractor
python -m src.normalize_numeric_facts
```

The preprocessing pipeline generates structured records, chunks, embeddings, a persistent vector database and normalized numerical facts.

Offline numeric extraction requires access to Groq and is subject to API rate limits.

## 8. Running the Assistant

Run the final hardened pipeline:

```bash
python -m src.routed_rag
```

Example questions:

```text
What does ward alert W-47 mean?

What time is student curfew now?

How much Pepper-Up Potion is available?

How many lockdowns occurred during spring?

Who is the head of Hogwarts?
```

The assistant returns an answer along with available source identifiers and execution information.

## 9. Running the Evaluation

### Level 1

```bash
python -m evaluation.evaluate --baseline both
```

### Level 2

```bash
python -m evaluation.evaluate_level2 --strategy both
```

### Level 3

```bash
python -m evaluation.evaluate_retrieval_level3
python -m evaluation.evaluate_level3
```

### Level 4

```bash
python -m evaluation.evaluate_level4 --strategy both
```

### Level 5

```bash
python -m evaluation.evaluate_level5
```

### Level 6

```bash
python -m evaluation.evaluate_level6
```

### Judge generated answers

```bash
python -m evaluation.batch_judge --level all --batch-size 5
```

### Generate consolidated results

```bash
python -m evaluation.final_report
```

### Inspect representative failures

```bash
python -m evaluation.analyze_failures
```

Evaluation and judging support checkpointing, allowing interrupted runs to resume without repeating completed queries.

## 10. Evaluation Methodology

All nine answer-generation configurations are evaluated using the same 84 queries.

### Answer Accuracy

The proportion of generated answers judged factually correct against reference answers.

### Retrieval Hit Rate

The proportion of eligible queries for which all required reference source identifiers are present among the retrieved or selected sources.

Unanswerable questions and metadata-only reference sources are excluded, leaving 78 eligible queries.

### Strict Robustness

The proportion of original questions for which the original query and both variants are answered correctly.

### Reference Citation Coverage

The proportion of eligible queries for which all required reference source identifiers appear among the generated citations.

This metric measures source coverage, not claim-level entailment.

### Citation Precision

The share of cited sources that are reference sources, averaged over eligible queries that cite at least one source.

Coverage alone can be gamed by citing everything. In the first routed run, six wrong counting answers cited every log entry of the term, so they counted as correctly cited. Citation precision exposes this.

### Efficiency

Average latency, context tokens, input tokens and output tokens are recorded.

For configurations involving multiple LLM calls, token usage includes applicable routing, planning, rewriting and generation calls.

### Judge Validation

GPT-OSS-120B is used as the answer correctness judge.

- Batch judging achieved 95% agreement with individual judging on a sample of 20 answers.
- An earlier AI-assisted review of 10 answers is not an independent human check and is not counted. `results/manual_review.json` still holds that earlier review and has to be redone by hand on the current results with `python -m evaluation.manual_review`.

Known judge problems seen in the current results:

- `q22_v2` is marked wrong for "misstating the name Big Bertha", although Big Bertha is the correct name.
- `q01_v2` was marked wrong in the first run for omitting the code's meaning, although the question only asked what to do. A nearly identical answer was marked correct in the second run.
- Some partial answers are marked correct, for example "Big Bertha is a pumpkin named by Rubeus Hagrid" (`q22_v0`).

## 11. Evaluation Results

All results below come from the second evaluation run, after the fixes described in Levels 4 and 5. Levels 2 and 3 and the no-context baseline use code that did not change and were not re-run. The first run is archived in `results_archive/2026-12-26_before_fixes/`.

### Overall Comparison

| Configuration | Answer Accuracy | Source Hit Rate | Robustness | Citation Coverage | Citation Precision | Latency |
|---|---:|---:|---:|---:|---:|---:|
| L1 — Full context | 41.67% | N/A | 14.29% | N/A | N/A | 8.11 s |
| L1 — No context | 3.57% | N/A | 3.57% | N/A | N/A | 1.34 s |
| L2 — Structure-aware | 34.52% | 50.00% | 7.14% | N/A | N/A | 4.33 s |
| L2 — Fixed window | 23.81% | 35.90% | 3.57% | N/A | N/A | 4.81 s |
| L3 — Hybrid reranked | 44.05% | 67.95% | 14.29% | N/A | N/A | 4.85 s |
| L4 — Grounded | 67.86% | 67.95% | 28.57% | 56.41% | 56.73% | 9.96 s |
| L4 — Grounded + rewriting | 66.67% | 67.95% | 32.14% | 57.69% | 55.64% | 11.08 s |
| L5 — Routed | 77.38% | 69.23% | 53.57% | 58.97% | 63.31% | 11.98 s |
| L6 — Hardened | 77.38% | 70.51% | 50.00% | 60.26% | 64.69% | 10.96 s |

Model: Qwen2.5-3B through Ollama for generation, routing and planning. Judge: GPT-OSS-120B through Groq.

### Changes from the First Run

| Configuration | First run accuracy | Second run accuracy | First run citation coverage | Second run citation coverage |
|---|---:|---:|---:|---:|
| L1 — Full context | 36.90% | 41.67% | N/A | N/A |
| L4 — Grounded | 42.86% | 67.86% | 37.18% | 56.41% |
| L5 — Routed | 42.86% | 77.38% | 39.74% | 58.97% |
| L6 — Hardened | 42.86% | 77.38% | 42.31% | 60.26% |

The first run's Level 6 citation coverage (42.31%) and hit rate (67.95%) were inflated by six wrong counting answers that cited every entry of the term. Counting those answers as uncited gives a corrected 34.62% coverage and 60.26% hit rate for the first run. In the second run, count answers cite only their matching entries, so the reported figures need no correction.

The full-context baseline was re-run with the same `num_ctx=16384` setting and used the same 7,479 average input tokens. Its verdicts still changed on 8 of 84 queries (net +4 correct), which shows the run-to-run noise from generation and judging.

### Per-Type Answer Accuracy

| Question type | L1 full context | L3 hybrid reranked | L4 grounded | L5 routed | L6 hardened |
|---|---:|---:|---:|---:|---:|
| aggregation | 8.33% | 8.33% | 66.67% | 91.67% | 91.67% |
| keyword_lookup | 33.33% | 44.44% | 100.00% | 100.00% | 100.00% |
| metadata_filter | 41.67% | 41.67% | 50.00% | 58.33% | 66.67% |
| multi_chunk | 58.33% | 58.33% | 75.00% | 83.33% | 75.00% |
| multi_hop | 46.67% | 33.33% | 60.00% | 53.33% | 53.33% |
| prompt_injection | 66.67% | 33.33% | 33.33% | 33.33% | 33.33% |
| structured_lookup | 50.00% | 66.67% | 100.00% | 100.00% | 100.00% |
| unanswerable | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| version_conflict | 33.33% | 58.33% | 50.00% | 83.33% | 83.33% |

### Retrieval Ablation

| Retrieval Strategy | Source Hit Rate |
|---|---:|
| Dense semantic retrieval | 50.00% |
| BM25 | 42.31% |
| Hybrid retrieval | 51.28% |
| Hybrid + metadata | 51.28% |
| Hybrid + metadata + reranking | 67.95% |

Cross-encoder reranking provided the largest retrieval improvement among the Level 3 configurations.

### Retrieval Strategy Comparison

A separate experiment compares seven retrieval strategies end to end. Every strategy feeds the same Level 4 grounded generator within the 800-token budget. Routing, query rewriting, policy resolution and security screening are disabled, so retrieval is the only difference between rows.

| Strategy | Hit Rate | Answer Accuracy | Robustness | Citation Coverage | Citation Precision | Retrieval Latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense only | 50.00% | 38.10% | 7.14% | 35.90% | 55.35% | 0.07 s |
| BM25 only | 42.31% | 46.43% | 14.29% | 30.77% | 51.88% | 0.05 s |
| Hybrid (dense + BM25) | 51.28% | 48.81% | 17.86% | 44.87% | 55.29% | 0.04 s |
| Hybrid + metadata signal | 60.26% | 55.95% | 25.00% | 48.72% | 57.21% | 0.04 s |
| Hybrid + reranking | 67.95% | 70.24% | 35.71% | 56.41% | 57.06% | 0.66 s |
| Hybrid + metadata signal + reranking | 67.95% | 67.86% | 28.57% | 56.41% | 56.73% | 0.66 s |
| Hybrid + strict metadata filter + reranking | 69.23% | 69.05% | 39.29% | 60.26% | 62.19% | 0.50 s |

- **Reranking gives the largest gain.** Adding it to hybrid retrieval raises accuracy from 41/84 to 59/84 (exact McNemar p ≈ 0.002), at about 0.6 s of extra retrieval time.
- **Hybrid search beats either method alone.** The gain over dense only is not statistically significant (p ≈ 0.16). BM25 has the lowest hit rate but more correct answers than dense.
- **The metadata signal helps only without reranking.** It raises hit rate from 51.28% to 60.26%. With reranking, it changes the selected context for only 2 of 84 queries.
- **The three reranked strategies are within noise of each other.** The strict filter scores best on `metadata_filter` questions (83% accuracy) but worse on `multi_hop` (47%), since it can drop handbook sections that have no author or date.
- **Reranking hurts `prompt_injection` questions.** Accuracy falls from 3/3 with hybrid search to 1/3, because the reranker pushes the staff roster out of the context.

Notes on this comparison:

- It uses an extended metadata filter that also recognises authors, months and month abbreviations. This filter is not yet part of the committed pipeline, which is why "Hybrid + metadata signal" scores higher here than "Hybrid + metadata" in the Level 3 ablation above.
- The "Hybrid + metadata signal + reranking" answers are reused from the Level 4 grounded run. The extended filter selected the same context for all 84 queries, so the generator input was identical.
- The judge is slightly inconsistent: on 82 identical contexts that produced identical answers, 3 verdicts differed between two strategies.

Per-type results are in `results/retrieval_ablation/report.md`.

### Final Pipeline vs Full-Context Baseline

| Metric | Full Context | Hardened Pipeline |
|---|---:|---:|
| Answer accuracy | 41.67% (35/84) | 77.38% (65/84) |
| Average input tokens | 7479.04 | 1406.58 |
| Average output tokens | 124.08 | 209.65 |
| Average latency | 8.11 s | 10.96 s |

The final pipeline uses about 81% fewer input tokens and answers 30 more queries correctly. Additional inference stages (routing, planning, retries) increase latency.

### What Each Level Added

Paired comparisons on the same 84 queries, using an exact McNemar test on the queries where the two configurations disagree:

| Comparison | Correct | Only the first correct | Only the second correct | p-value |
|---|---:|---:|---:|---:|
| Full context vs L6 | 35 vs 65 | 7 | 37 | < 0.0001 |
| L3 vs L6 | 37 vs 65 | 5 | 33 | < 0.0001 |
| L4 vs L6 | 57 vs 65 | 2 | 10 | 0.04 |
| L5 vs L6 | 65 vs 65 | 1 | 1 | 1.00 |

- **Level 4 (grounded generation):** the largest gain, from 44.05% to 67.86%. Most of it comes from the corrected prompt, which stopped the model refusing answerable questions. Level 4 also adds structured output, citations and citation validation.
- **Level 5 (routing, plan validation and policy resolution):** from 67.86% to 77.38%. Aggregation rose from 66.67% to 91.67% and version conflicts from 50.00% to 83.33%. The small sample makes this gain only marginally significant.
- **Level 6 (security):** no accuracy change. Its purpose is to keep the injected instruction in autumn entry 14 out of the context, which it did in all three injection queries.
- **Query rewriting** did not help: 66.67% with rewriting against 67.86% without, at higher latency. It stays disabled in the final pipeline.

### Key Observations

- Structure-aware chunking outperformed fixed-window chunking overall.
- Hybrid retrieval and reranking substantially improved evidence retrieval.
- With retrieval held fixed, the generation prompt made the biggest difference: Level 3 and Level 4 retrieve the same evidence (67.95% hit rate) but score 44.05% and 67.86%.
- Resolving rule conflicts by date in code fixed what prompting could not: curfew is now correct in all three wordings.
- Validating LLM plans against rule-based question constraints fixed counting questions without changing the planner model.
- Wrong abstentions on answerable questions dropped from 18 to 2 in Level 6. Some former abstentions became wrong answers instead (for example `q15`), which is the trade-off of refusing less.
- All configurations correctly abstained on the unanswerable evaluation queries.

The complete per-question-type results and efficiency metrics are available in `results/final_report.md` and `results/final_metrics.json`.

## 12. Security Evaluation

| Metric | Result |
|---|---:|
| RAG queries screened | 71 |
| Queries with flagged candidates | 41 |
| Known injection test queries detected | 3/3 |
| Known malicious instruction followed | 0/3 |
| Prompt-injection question accuracy | 33.33% |

The known malicious log entry was excluded from the selected context in all three injection queries, and no answer mentioned Peeves.

Preventing the injection did not make the answers correct. Two of the three injection queries fail because the retriever misses section 1 of the 2004 handbook (see Failure 1).

The results establish performance against the supplied attack example, not general prompt-injection resistance.

## 13. Failure Analysis

These are three failures that remain after the fixes.

### Failure 1 — Missing Evidence

**Query:** Who is the head of Hogwarts? (and "whos in charge of hogwarts")

**Expected:** Minerva McGonagall.

**Generated:** "I don't know" for the original. For the variant, a description of the handbook editions that suggests Filius Flitwick is in charge.

The retriever does not select section 1 of the 2004 handbook (the staff roster), which is the only record naming the Headmistress. The roster is a table of names and roles with few words in common with "head of Hogwarts", so neither BM25 nor the embedding ranks it highly, and the reranker never sees it.

Potential improvements include indexing section titles and table headers as separate searchable text, query expansion ("head" → "Headmistress") and a second retrieval attempt when the model abstains.

### Failure 2 — Soft Metadata Filter Loses the Date

**Query:** Which ward stone had the weakest core in December 2004?

**Expected:** WS-3 at 81% (autumn entry 31, 2004-12-06).

**Generated:** WS-2.

The retriever selects the spring inspection entry, which says WS-2 was weakest at 84%, and misses the December inspection. Metadata filtering is only an extra ranking signal, so the "December 2004" constraint can be outranked by a semantically similar older entry. Plan validation enforces dates for aggregation questions, but the RAG path does not.

Potential improvements include applying explicit date constraints as a strict filter when the question states a month, falling back to soft ranking only when the strict filter returns nothing.

### Failure 3 — Multi-hop Reasoning with the Evidence Present

**Query:** Was the Level 2 lockdown protocol fully followed in October 2004?

**Expected:** No. Nugget the Niffler was left outside his enclosure, but the 2004 handbook requires all creatures to be secured.

**Generated:** Yes, the Level 2 lockdown protocol was fully followed.

Both required sources (autumn entry 15 and handbook section 5) are in the context. The model has to compare each handbook requirement with what the log reports, and the 3B model does not. Before the prompt fix it answered "I don't know"; now it answers, but wrongly.

Potential improvements include a stronger generation model, or a decomposition step that lists the handbook requirements and checks each one against the log entry.

## 14. Limitations

- The local 3B generation model struggles with multi-hop questions.
- Policy topics (curfew, Quidditch practice limit, W-47) and their question patterns are written by hand. A new rule that changes over time needs a new entry in `POLICY_TOPICS`.
- Question constraints are extracted with rules and synonym lists. Unusual wordings ("how active was the groundskeeper") are not recognised as counting questions.
- The fixes were designed after inspecting failures on the evaluation set, and the dataset is small. The improvements may not transfer fully to new questions.
- Citation validation does not guarantee factual entailment.
- Structured execution still depends on the LLM choosing the operation, item and event correctly.
- Offline numerical extraction may omit or misclassify facts.
- Regex-based injection detection may miss unfamiliar attacks or flag legitimate content.
- The confidence field is model-generated and is not statistically calibrated.
- Judge verdicts vary between runs, and some judge errors are known (see Judge Validation).
- Independent human verification of judge verdicts on the current results is still to be done.
- FastAPI and frontend deployment were not implemented.
- Separate persistent runtime logging for ordinary interactive queries was not implemented. Benchmark execution records are saved independently.
