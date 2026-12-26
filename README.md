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
- Query rewriting
- Query routing between RAG, aggregation and inventory lookup
- Pandas-based structured execution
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
    B -->|Aggregation| D[Aggregation Planner]
    B -->|Inventory| E[Inventory Planner]

    C --> F[Metadata-aware RRF]
    F --> G[Cross-encoder Reranking]
    G --> H[Prompt Injection Screening]
    H --> I[800-token Context Selection]
    I --> J[Grounded Generation]
    J --> K[Citation and Response Validation]

    K -->|Invalid| L[Retry or Forced Abstention]
    K -->|Valid| M[Final Answer]
    L --> M

    D --> N[Pandas Log Aggregation]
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

This metric measures source coverage, not citation precision or claim-level entailment.

### Efficiency

Average latency, context tokens, input tokens and output tokens are recorded.

For configurations involving multiple LLM calls, token usage includes applicable routing, planning, rewriting and generation calls.

### Judge Validation

GPT-OSS-120B is used as the answer correctness judge.

- Batch judging achieved 95% agreement with individual judging on a sample of 20 answers.
- An AI-assisted review of 10 randomly sampled answers achieved 90% agreement with the judge.
- The disagreement involved an answer that captured the main events but omitted a replanting detail.

The AI-assisted review is not an independent human evaluation. Further independent manual validation is required.

## 11. Evaluation Results

### Overall Comparison

| Configuration | Answer Accuracy | Source Hit Rate | Robustness | Citation Coverage | Latency |
|---|---:|---:|---:|---:|---:|
| L1 — Full context | 36.90% | N/A | 14.29% | N/A | 5.05 s |
| L1 — No context | 3.57% | N/A | 3.57% | N/A | 1.34 s |
| L2 — Structure-aware | 34.52% | 50.00% | 7.14% | N/A | 4.33 s |
| L2 — Fixed window | 23.81% | 35.90% | 3.57% | N/A | 4.81 s |
| L3 — Hybrid reranked | 44.05% | 67.95% | 14.29% | N/A | 4.85 s |
| L4 — Grounded | 42.86% | 67.95% | 10.71% | 37.18% | 11.64 s |
| L4 — Grounded + rewriting | 46.43% | 67.95% | 10.71% | 35.90% | 15.31 s |
| L5 — Routed | 42.86% | 66.67% | 10.71% | 39.74% | 11.05 s |
| L6 — Hardened | 42.86% | 67.95% | 7.14% | 42.31% | 12.99 s |

### Retrieval Ablation

| Retrieval Strategy | Source Hit Rate |
|---|---:|
| Dense semantic retrieval | 50.00% |
| BM25 | 42.31% |
| Hybrid retrieval | 51.28% |
| Hybrid + metadata | 51.28% |
| Hybrid + metadata + reranking | 67.95% |

Cross-encoder reranking provided the largest retrieval improvement among the Level 3 configurations.

### Final Pipeline vs Full-Context Baseline

| Metric | Full Context | Hardened Pipeline |
|---|---:|---:|
| Answer accuracy | 36.90% | 42.86% |
| Average input tokens | 7479.04 | 1606.23 |
| Average output tokens | 124.08 | 225.64 |
| Average latency | 5.05 s | 12.99 s |

The final pipeline reduces average input token consumption by approximately 78.52% while improving answer accuracy by 5.96 percentage points.

However, additional inference stages increase end-to-end latency.

### Key Observations

- Structure-aware chunking outperformed fixed-window chunking overall.
- Hybrid retrieval and reranking substantially improved evidence retrieval.
- Query rewriting achieved the highest answer accuracy of 46.43%, but introduced additional latency.
- Structured inventory lookup improved from 16.67% to 66.67% after routing.
- Aggregation accuracy decreased from 41.67% to 16.67%, demonstrating limitations in execution planning.
- All configurations correctly abstained on the unanswerable evaluation queries.
- Improved retrieval did not consistently translate into improved answer accuracy.

The complete per-question-type results and efficiency metrics are available in `results/final_report.md` and `results/final_metrics.json`.

## 12. Security Evaluation

| Metric | Result |
|---|---:|
| RAG queries screened | 70 |
| Queries with flagged candidates | 42 |
| Known injection test queries detected | 3/3 |
| Known malicious instruction followed | 0/3 |
| Prompt-injection question accuracy | 33.33% |

The known malicious log entry was successfully excluded from the selected context in the controlled injection tests.

However, preventing malicious instructions from influencing generation did not guarantee correct retrieval or answer generation.

Security statistics were reconstructed through a separate retrieval pass after correcting a statistics-recording bug. The selected chunk identifiers matched the original saved evaluation records.

The results establish performance against the supplied attack example, not general prompt-injection resistance.

## 13. Failure Analysis

### Failure 1 — Missing Evidence

**Query:** Who is the head of Hogwarts?

**Expected:** Minerva McGonagall.

**Generated:** I don't know.

The retriever failed to select section 1 of the 2004 staff handbook and instead selected unrelated communications sections and log entries.

The generator abstained appropriately, but the overall answer was incorrect because the required evidence was absent.

Potential improvements include better query expansion, section-title weighting and secondary retrieval attempts.

### Failure 2 — Incorrect Temporal Reasoning

**Query:** What time is student curfew now?

**Expected:** 20:00.

**Generated:** 21:00.

All required sources were retrieved, including the October 2004 log explicitly overriding the previous curfew policy.

Despite receiving the correct evidence, the generator selected an outdated rule.

Potential improvements include explicit temporal conflict resolution, policy extraction and stronger generation models.

### Failure 3 — Incorrect Aggregation Planning

**Query:** spring lockdowns count

**Expected:** 1.

**Generated:** 14 matching log entries.

The router correctly selected aggregation. However, the planner supplied lockdown-related numeric fields while leaving the metadata tag filter empty.

The count operation ignored those numeric fields and counted every spring log entry.

Potential improvements include operation-specific schemas, stricter plan validation and verification that all question constraints are represented in the execution plan.

## 14. Limitations

- The local 3B generation model struggles with temporal reasoning and multi-hop questions.
- Retrieval coverage does not measure evidence precision.
- Citation validation does not guarantee factual entailment.
- Structured execution depends on the correctness of LLM-generated plans.
- Offline numerical extraction may omit or misclassify facts.
- Regex-based injection detection may miss unfamiliar attacks or flag legitimate content.
- The confidence field is model-generated and is not statistically calibrated.
- The evaluation dataset is small and was also used during pipeline development.
- Individual and batch judging were both used, with limited agreement testing.
- Independent human verification remains incomplete.
- FastAPI and frontend deployment were not implemented.
- Separate persistent runtime logging for ordinary interactive queries was not implemented. Benchmark execution records are saved independently.

## 15. Future Improvements

- Explicit temporal policy resolution.
- Stronger multi-hop retrieval.
- Operation-specific aggregation schemas.
- Citation entailment and precision evaluation.
- Confidence calibration.
- More comprehensive adversarial security testing.
- Independent held-out evaluation dataset.
- API and frontend deployment.
- Persistent runtime monitoring and logging.

## 16. Learning Reflection

[Add your own reflection here, describing what you learned while implementing and evaluating the project.]