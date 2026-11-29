"""Evaluate RAG quality using RAGAS metrics."""

import pytest
import time

from itertools import chain

from langsmith import trace

from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall
from ragas.metrics.collections import ContextPrecision, ContextRecall

from config import paths
from evaluations import helper
from src.jobs import loader
from src.rag import retriever


retrieval_cases = helper.load_yaml(paths.RETRIEVAL_EVAL_V1)["queries"]
retrieval_negative_cases = helper.load_yaml(paths.RETRIEVAL_NEGATIVE_EVAL)["queries"]
retrieval_typo_cases = helper.load_yaml(paths.RETRIEVAL_TYPO_EVAL_V1)["queries"]

failed_cases = ["q002", "q017", "q008", "q014", "typo001", "typo002", "typo013"]

eval_cases = [
    case
    for case in chain(
        retrieval_cases,
        retrieval_typo_cases,
    )
    if case["query_id"] in failed_cases
] * 1

all_cases = list(
    chain(
        retrieval_cases,
        retrieval_typo_cases,
    )
)

retrieval_metrics_llm = [ContextPrecision, ContextRecall]

# LLM evaluation is parameterized across 75 evaluation cases × 2 metrics
# (ContextPrecision, ContextRecall), resulting in 150 evaluations.
# A full run takes approximately 4 hours locally.
# To run a single dataset/slice independently, comment out other
# parametrized datasets in eval_cases.
@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("k", [1, 5, 10])
@pytest.mark.parametrize("case", all_cases)
@pytest.mark.parametrize("metric", retrieval_metrics_llm)
async def test_ragas_retrieval_metric_llm(job_index, case, metric, k):
    """Evaluate RAG retrieval quality using RAGAS LLM-as-a-Judge metrics.

    Args:
        job_index: FAISS vector store used to retrieve relevant job results.
        case: Retrieval evaluation case containing the query and reference.
        metric: RAGAS LLM-based retrieval metric to evaluate.

    Steps:
        1. Create the selected RAGAS metric with the configured LLM judge.
        2. Retrieve relevant job results for the evaluation query.
        3. Convert retrieved results into full job records using their job IDs.
        4. Extract full job descriptions from the retrieved jobs as retrieved contexts.
        5. Calculate the selected RAGAS retrieval metric using the query, reference,
            and retrieved contexts.
    """
    keywords = case.get("keywords", [])

    start_time = time.perf_counter()
    
    # results = retriever.retrieve_relevant_jobs_hybrid(
    #     job_index,
    #     case["query"],
    #     k,
    #     keywords,
    # )

    results = retriever.retrieve_relevant_jobs(
        job_index,
        case["query"],
        k,
    )

    latency = time.perf_counter() - start_time

    retrieved_job_ids = list(dict.fromkeys(
        result.metadata["job_id"]
        for result in results
    ))
    
    retrieved_jobs = loader.get_jobs_from_chunks(results)

    retrieved_contexts = [
        job["retrieval_description"]
        for job in retrieved_jobs
    ]

    metric_name = (
        type(metric).__name__
        if not isinstance(metric, type)
        else metric.__name__
    )
    
    try:
        # Group all LLM calls for one evaluation under a parent trace.
        with trace(
            name=f"{metric_name} Evaluation",
            run_type="chain",
            metadata={
                "query_id": case["query_id"],
                "k": k,
            },
        ) as parent_run:

            # Store the trace ID to link CSV results with LangSmith.
            trace_id = str(parent_run.id)

            # Calculate metric score using the configured LLM judge.
            retrieval_metric_llm = await helper.calculate_retrieval_metric_llm(
                metric=metric,
                query=case["query"],
                retrieved_contexts=retrieved_contexts,
                reference=case["reference"],
                llm_config_path=paths.LLM_CONFIG,
            )

        score = retrieval_metric_llm.value

    except Exception as e:
        # Record evaluation failures without losing the test case results.
        print(f"Evaluation error: {e}")

    finally:
        # Record execution time and persist results for subsequent analysis.      
        helper.save_retrieval_result(
            {
                "query_id": case["query_id"],
                "query": case["query"],
                "k": k,
                metric_name: score,
                "retrieved_job_ids": retrieved_job_ids,
                "relevant_job_ids": case["relevant_job_ids"],
                "latency_s": round(latency, 3),
                "trace_id": trace_id
            }
        )
    
    # Console output.
    print(f"Query: {case['query_id']} | K: {k} | {case['query']}")
    print(f"Metric retrieval/llm: {metric_name}: {score}\n")