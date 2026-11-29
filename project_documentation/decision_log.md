# Decision Log

## D-001 --- Select Job Search Agent as the Primary Portfolio Project

**Date:** 2026-09-17\
**Status:** Accepted

### Context

The portfolio needs a production-like AI application that is manageable
to build and provides enough scope for LLM, RAG, agent, safety, API, and
regression testing.

Alternatives considered:

-   AI Job Search Agent
-   AI Palm Reading Application
-   AI Financial Analyzer

### Decision

Build the AI Job Search Agent as the product under test and a separate
AI validation framework to evaluate it. Keep the initial agent
relatively simple and do not require model training unless there is a
clear need later.

### Why

Palm Reading would shift the project toward computer vision and provide
less coverage for RAG, tool calling, and grounded factual evaluation.
Financial Analyzer would add substantial financial-domain, numerical,
and safety complexity.

The Job Search Agent provides broad AI validation scenarios without
making the product itself the main source of complexity.

## D-002 --- Candidate Profile and Matching Configuration

**Date:** 2026-09-18\
**Status:** Accepted

### Context

The agent needs candidate data and separate rules for evaluating job
fit.

### Decision

Keep them separate:

-   `candidate_profile.md` --- candidate experience, skills, target
    roles, and preferences.
-   `job_matching_config.yaml` --- matching rules, weights, and scoring
    configuration.

For the first version, the candidate profile is created manually with
GPT from the resume and reviewed by the user. Later, the agent will
generate it automatically from an uploaded resume.

### Why

This keeps the initial implementation focused on job matching and allows
resume extraction to be added and evaluated as a separate AI component
later.

## D-003 --- Local-First Architecture

**Date:** 2026-09-29\
**Status:** Accepted

### Context

The first version does not require production-scale infrastructure, and
keeping the stack local reduces setup cost and complexity.

### Decision

Build and run the initial system locally on Mac rather than AWS.
Backend, LLM, embeddings, vector search, and validation components
should run locally where possible. AWS deployment can be added later as
a separate production-like stage.

### Why

Local development keeps the initial implementation simpler and avoids
cloud costs while leaving AWS deployment as a later architecture step.

## D-004 --- Local Vector Search with FAISS

**Date:** 2026-09-29\
**Status:** Accepted

### Context

The initial RAG workload requires local vector similarity search but
does not yet need a full vector database.

### Decision

Use **FAISS** for the first version of vector similarity search. It is
free, open-source, lightweight, and suitable for local RAG. If needed
later, migrate to **PostgreSQL + pgvector** for a more production-like
architecture.

### Why

FAISS provides the similarity-search capability needed for the first
local implementation without adding database infrastructure.

## D-005 --- Embedding Model Benchmark

**Date:** 2026-09-30\
**Status:** Accepted

### Context

Embedding model selection affects retrieval quality and latency, so the
model should be selected based on measurements rather than subjective
preference.

### Decision

Benchmark three embedding models on the same retrieval dataset:

-   `sentence-transformers/all-MiniLM-L6-v2` --- lightweight baseline.
-   `BAAI/bge-small-en-v1.5` --- English retrieval-oriented model.
-   `intfloat/e5-small-v2` --- retrieval-oriented model using `query:`
    and `passage:` prefixes.

Compare them using **Recall@K, Precision@K, and latency** before
selecting the embedding model for RAG.

For local execution: - Run `all-MiniLM-L6-v2` through Ollama
(`all-minilm:l6-v2`). - Run `bge-small-en-v1.5` through the Ollama build
`qllama/bge-small-en-v1.5`. - Run `e5-small-v2` directly with
`sentence-transformers` if an equivalent Ollama build is not available.

Do not replace E5 with another model only to standardize the runtime.
Keep the benchmark focused on the selected models and use the most
direct available execution method for each.

### Why

Using the same dataset and metrics provides an evidence-based model
choice and creates a reproducible retrieval benchmark for future
regression testing. Runtime consistency is less important than comparing
the intended embedding models.

## D-006 — Select Embedding Model for V1

**Date:** 2026-10-05\
**Status:** Accepted\
**Supersedes:** D-005 and previous D-006 embedding model decisions

### Context

The project needs a practical local embedding model for the initial RAG implementation. Embedding model benchmarking is not a primary focus of the project; the main validation focus is RAG quality and retrieval behavior.

### Decision

Use `sentence-transformers/all-mpnet-base-v2` as the embedding model for V1.
The model will be used locally through LangChain's embedding integration. It does not require special query/document prefixes.
Embedding model benchmarking may be added later as a separate validation experiment if needed.

### Why

The model is suitable for English text retrieval, can run locally, and keeps the initial implementation simple while allowing the project to focus on RAG and AI validation rather than embedding model selection.


## D-007 — Separate Raw and Public Evaluation Datasets

**Date:** 2026-10-08  
**Status:** Accepted

### Context

The project needs original job API responses for local development and retrieval evaluation, while the public GitHub repository needs a reproducible evaluation dataset that does not publish full original job descriptions.

### Decision

Maintain two distinct datasets:

- **Raw dataset:** Preserve `raw_jobs.json` with original API response text, unchanged, for local development and retrieval evaluation. Exclude it from the public Git repository.
- **Public evaluation dataset:** Prepare a smaller, separately identified dataset suitable for publication on GitHub and for reproducible public CI checks, without full original job descriptions.

Keep evaluation results, dataset identifiers, and ground-truth annotations separate. Never silently substitute the public dataset for the raw dataset or present metrics from one as results for the other.

Before publishing the repository, verify that the raw dataset is excluded from Git and remove any previously committed copies from repository history.

### Why

This preserves original test evidence while enabling public reproducibility without exposing full third-party job descriptions. Explicit dataset provenance prevents misleading evaluation comparisons and CI results.

## D-008 — Initial Generative LLM for V1

**Date:** 2026-10-14  
**Status:** Accepted

### Context

The Job Search Agent needs a locally runnable generative LLM for grounded RAG answers, job-to-candidate comparisons, and explanations.

The initial goal is to complete the end-to-end pipeline, not to establish which model is best before an evaluation framework exists.

Development runs on an M4 Max Mac with 36 GB unified memory.

### Decision

Use **Qwen3 8B** through **Ollama** as the initial V1 generation model and baseline.

This is a pragmatic starting choice, **not** a benchmark-validated claim that Qwen3 outperforms Llama, DeepSeek, or other alternatives.

After the full pipeline and evaluation framework are operational, compare suitable generation models using the same inputs, retrieved context, prompts, and evaluation criteria.

Evaluate:
- Groundedness and unsupported candidate claims
- Instruction adherence and answer quality
- Latency and resource usage

Record the exact model tag/version, quantization, generation settings, and runtime configuration for reproducibility.

Plan a **standalone comparative LLM evaluation case study** within the AI Validation Framework after the end-to-end pipeline is ready.

The case study will:
- Use a dedicated benchmark dataset.
- Compare Qwen3 8B with selected alternatives, potentially Llama and DeepSeek.
- Evaluate groundedness, hallucination rates, instruction adherence, and structured-output validity.
- Measure latency and resource consumption.
- Include repeated runs, statistical analysis, and error analysis.
- Publish methodology, results, and conclusions in a separate portfolio report.

Keep benchmark results separate from routine regression testing. Do not replace the V1 baseline without an explicit follow-up decision.

### Why

Qwen3 8B offers a practical balance of local resource requirements and expected instruction-following and text-analysis capabilities. Ollama simplifies local integration.

Deferring comparative benchmarking avoids delaying implementation while preserving a clear path to evidence-based model selection.

The standalone case study will also demonstrate systematic LLM evaluation, statistical analysis, and model comparison as part of the AI/ML Validation Portfolio.

## D-009 — Initial LLM-as-a-Judge Model for V1

**Date:** 2026-10-22  
**Status:** Accepted

### Context

The AI Validation Framework requires an LLM-as-a-Judge to evaluate generated RAG answers, particularly their faithfulness and groundedness in retrieved context.

The V1 generation model is Qwen3 8B running locally through Ollama.

Using a separate judge model would introduce additional infrastructure and model management before the initial evaluation pipeline is complete.

However, using the same model for generation and evaluation introduces self-evaluation bias. The judge may share systematic errors with the generator and fail to detect unsupported or incorrect claims.

### Decision

Use **Qwen3 8B through Ollama** as the initial LLM-as-a-Judge for V1.

The same model will serve two separate roles:
- **Generator:** Produces RAG answers using retrieved context.
- **Judge:** Evaluates generated answers against the provided context using explicit evaluation criteria.

Initially, focus on:
- Faithfulness to retrieved context.
- Groundedness and unsupported claims.
- Hallucination detection.

Treat LLM-as-a-Judge scores as **evaluation estimates, not ground truth**.

For reproducibility:
- Record the judge model version, quantization, generation settings, and evaluation prompts.
- Keep judge configuration consistent across regression runs.
- Separate generator and judge configurations, even when they use the same underlying model.
- Use deterministic checks and human-reviewed reference examples where appropriate.

After the initial evaluation framework is operational, conduct a separate **Judge Model Validation** experiment.

Compare Qwen3 8B with at least one independent judge model using the same evaluation dataset and scoring rubrics.

Evaluate:
- Agreement with human-reviewed labels.
- Agreement between judge models.
- False positives and false negatives in hallucination detection.
- Score consistency across repeated runs.
- Evaluation latency and resource requirements.

Document the results and limitations before considering a different judge model for routine regression testing.

### Why

Using Qwen3 8B for both generation and evaluation keeps the initial implementation local, simple, and inexpensive.

Although self-evaluation introduces potential bias, it provides a practical starting point for building and testing the LLM evaluation infrastructure.

Explicitly documenting these limitations prevents judge scores from being interpreted as independently validated measurements.

Future judge-model validation will provide evidence about evaluator reliability and demonstrate an additional AI Validation Framework capability without delaying the V1 implementation.


## D-010 — Freeze V1 Scope and Defer Production Infrastructure

**Date:** 2026-10-26  
**Status:** Accepted

### Context

The primary goal of the project is to demonstrate AI/ML validation capabilities rather than build a fully productionized Job Search Agent.

Adding a live Jobs API, AWS deployment, staging infrastructure, and production deployment would significantly increase implementation scope without materially improving the core AI validation portfolio.

At the same time, the project should retain enough conventional backend and data-layer functionality to demonstrate API testing, SQL validation, and CI integration.

### Decision

Freeze the V1 scope.

The following components are included in V1:

- Classic RAG pipeline using the existing job corpus.
- AI Validation Framework.
- Retrieval evaluation.
- Candidate-job matching and matching evaluation.
- LLM and RAG evaluation.
- Groundedness, faithfulness, and hallucination testing.
- Negative and abstention test cases.
- Safety and adversarial testing.
- Minimal FastAPI backend.
- SQLite database for evaluation results and related test data.
- API/backend testing with `pytest`.
- SQL validation and result analysis.
- GitHub Actions CI for automated fast validation checks.

The following components are deferred to future work:

- Live Jobs API integration.
- Continuous ingestion of production job postings.
- AWS deployment.
- Staging environment.
- Production deployment.
- Production-scale database infrastructure.

### Why

This keeps the application under test intentionally manageable while preserving the project's main purpose: demonstrating production-like AI validation practices.

A minimal FastAPI and SQLite layer provides sufficient coverage for backend, API, SQL, and CI testing without turning infrastructure development into the main project.

Live job search and cloud deployment can be added later if the project is extended into a fully operational Job Search Agent.


## D-011 — Optimize Judge Context Before Modifying RAG Generation

**Date:** 2026-10-30  
**Status:** Accepted

### Context

LangSmith tracing revealed that RAGAS Faithfulness evaluations can reach the configured judge output token limit (`max_tokens=4096`), resulting in `IncompleteOutputException`.

The evaluation pipeline currently passes full job descriptions as `retrieved_contexts`, potentially increasing token consumption and evaluation complexity.

### Decision

Optimize the context provided to the LLM-as-a-Judge before modifying the RAG generator.

- Replace full job descriptions with shorter relevant retrieved chunks.
- Keep the generator configuration and generated responses unchanged during the initial comparison.
- Evaluate the same test cases before and after context reduction.
- Measure judge input/output tokens, latency, failure rate, and evaluation scores.
- Verify that reduced contexts retain sufficient evidence to evaluate generated claims.

### Rationale

Separating judge context optimization from generator changes allows us to isolate the effect of context size on evaluation reliability.

This approach helps determine whether token consumption and evaluation failures can be reduced without compromising Faithfulness assessment quality.

### Next Steps

1. Establish baseline results using the current full-description contexts.
2. Implement reduced-context evaluation.
3. Compare token usage, latency, failure rates, and evaluation scores.
4. Determine whether context optimization improves judge reliability.
5. Consider generator context optimization as a separate experiment.

### Status

Decision accepted. Context optimization experiment not yet completed.

## D-012 — Separate Negative Query Evaluation from Main Retrieval Metrics

**Date:** 2026-11-19  
**Status:** Accepted

### Context

The deterministic retrieval evaluation currently combines positive, typo, and negative queries.

Negative queries have no expected relevant jobs (`relevant_job_ids=[]`), while the retriever is designed to return top-K results. As a result, standard retrieval metrics such as Precision@K, Recall@K, and F1@K do not provide a directly comparable quality signal for negative cases.

Including negative queries in the main retrieval evaluation also distorts aggregate metrics and makes comparison with RAGAS Context Precision/Recall harder to interpret.

### Decision

Separate negative queries from the main retrieval evaluation.

- Exclude negative queries from the primary deterministic retrieval metrics.
- Exclude negative queries from the main comparison of deterministic retrieval metrics, non-LLM RAGAS metrics, and LLM-based RAGAS metrics.
- Keep positive and typo queries as the primary retrieval evaluation set.
- Create a separate negative-query experiment to evaluate deterministic and RAGAS behavior specifically for queries where no relevant job is expected.
- Use the negative-query experiment to investigate the expected behavior of RAGAS Context Precision/Recall, including LLM-based evaluation.

### Rationale

Negative queries represent a different evaluation condition from standard retrieval queries: the expected relevant set is empty, while the current retriever still returns top-K results.

Separating this condition prevents negative cases from confounding the primary retrieval-quality comparison while preserving them as an explicit validation target.

The separate experiment also allows investigation of how LLM-based RAGAS metrics behave when no golden relevant jobs exist and helps establish the expected interpretation of those scores.

### Next Steps

1. Recalculate deterministic retrieval metrics using only positive and typo queries.
2. Use this subset for the main E3 comparison across the three evaluation approaches.
3. Define a separate negative-query evaluation.
4. Compare deterministic, non-LLM RAGAS, and LLM-based RAGAS behavior on negative queries.
5. Document the expected interpretation and limitations of each metric for negative cases.

## D-013 — Keep Job Description Compacting as a Separate V1 Preprocessing Step

**Date:** 2026-11-20  
**Status:** Accepted

### Context

Evaluation of the current job dataset showed that raw job descriptions may contain information that is irrelevant to query matching and adds noise to the retrieval context.

Manually rewriting the job descriptions into compact, retrieval-focused descriptions would not scale to the full dataset. An LLM can perform this transformation consistently across the corpus while preserving the information relevant for retrieval.

### Decision

Implement job-description compacting as a **separate V1 preprocessing step**, not as part of the current evaluation `conftest` pipeline.

- Generate `processed_jobs` from `raw_jobs` using the same **Qwen3 8B** LLM.
- Preserve the original `job_id` and required job metadata.
- Generate a compact `retrieval_description` of approximately 500–1000 characters.
- Use the compact descriptions as the future retrieval context.
- Run this preprocessing once for the current `raw_jobs` dataset and use the resulting artifact for retrieval experiments.
- Keep the current retrieval evaluation dataset and `relevant_job_ids` unchanged.
- Do not regenerate compact descriptions during every test session.
- Consider integrating this preprocessing into the production search pipeline once the dynamic job-search/API layer is implemented.

### Rationale

Separating preprocessing from the current evaluation pipeline keeps retrieval experiments reproducible and allows changes in embeddings, chunking, and retrieval configuration to be evaluated independently.

In the future production-like search pipeline, job descriptions will naturally change between search sessions. The compacting step can then become part of the search workflow:

`API search → raw jobs → LLM compacting → FAISS → retrieval`

This dynamic behavior can be evaluated separately as a preprocessing stability/quality experiment.

### Next Steps

1. Implement the V1 LLM preprocessing script.
2. Generate `processed_jobs` from the current `raw_jobs` dataset.
3. Build the retrieval index from `retrieval_description`.
4. Use the resulting fixed artifact for retrieval experiments.
5. Later integrate compacting into the dynamic search pipeline and evaluate its stability separately.

**Status:** Decision accepted. V1 preprocessing is planned as a separate artifact and is not yet integrated into the evaluation `conftest`.

## D-014 — Select Final Retrieval Configuration for E3

**Date:** 2026-11-24  
**Status:** Accepted

### Context

E3 evaluated retrieval quality after revising the relevance labels in Dataset V2. 
The evaluation compared embedding models and semantic retrieval with and without 
keyword-aware hybrid reranking.

### Decision

Use **BGE embeddings with keyword-aware hybrid reranking** as the final retrieval 
configuration for the remaining E3 evaluation and subsequent RAG evaluation 
experiments.

The final retrieval pipeline is:

1. BGE semantic embeddings
2. FAISS semantic retrieval
3. Expanded candidate pool
4. Keyword-aware reranking
5. Final top-K unique jobs

RoBERTa and MPNet remain as comparison results but will not be used for upcoming 
evaluation experiments.

### Evidence

BGE + hybrid reranking achieved the strongest overall retrieval results:

| Metric | BGE | BGE + Hybrid | Change |
|---|---:|---:|---:|
| P@1 | 0.511 | **1.000** | +0.489 |
| P@5 | 0.578 | **0.844** | +0.267 |
| P@10 | 0.551 | **0.673** | +0.122 |
| R@1 | 0.042 | **0.119** | +0.077 |
| R@5 | 0.267 | **0.441** | +0.175 |
| R@10 | 0.477 | **0.610** | +0.133 |

Hybrid reranking improved all six retrieval metrics compared with BGE semantic-only 
retrieval.

### Why

BGE provided the strongest overall embedding performance, while keyword-aware 
reranking substantially improved retrieval for queries containing specific 
technical requirements.

The combination provides a stronger retrieval configuration than either semantic 
retrieval or the alternative embedding models tested.

### Next Steps

- Evaluate Context Precision and Context Recall using the final BGE + hybrid configuration.
- Compare context-level metrics with the original retrieval baseline and deterministic retrieval metrics.
- Use the final configuration for subsequent generation and RAG evaluation.