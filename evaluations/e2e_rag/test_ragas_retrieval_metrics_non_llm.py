"""Evaluate RAG quality using RAGAS metrics."""

import pytest
import time

from itertools import chain

from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall

from config import paths
from evaluations import helper
from src.jobs import loader
from src.rag import retriever


retrieval_cases = helper.load_yaml(paths.RETRIEVAL_EVAL_V2)["queries"]
retrieval_negative_cases = helper.load_yaml(paths.RETRIEVAL_NEGATIVE_EVAL)["queries"]
retrieval_typo_cases = helper.load_yaml(paths.RETRIEVAL_TYPO_EVAL_V2)["queries"]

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

retrieval_metrics_non_llm = [NonLLMContextPrecisionWithReference, NonLLMContextRecall]

@pytest.mark.parametrize("k", [1, 5, 10])
@pytest.mark.parametrize("case", all_cases)
@pytest.mark.parametrize("metric", retrieval_metrics_non_llm)
def test_ragas_retrieval_metric_non_llm(job_index, all_jobs, case, metric, k):
    """Evaluate RAG retrieval quality using non-LLM RAGAS metrics.

    Args:
        job_index: FAISS vector store used to retrieve relevant job chunks.
        all_jobs: All jobs loaded from the raw jobs dataset.
        case: Retrieval evaluation case containing the query and relevant job IDs.
        metric: RAGAS non-LLM retrieval metric to evaluate.

    Steps:
        1. Retrieve relevant job results for the evaluation query.
        2. Convert retrieved chunks into full job records using their job IDs.
        3. Extract full job descriptions from the retrieved jobs as contexts.
        4. Extract full job descriptions for the manually labeled relevant jobs from the 
            golden dataset as reference contexts.
        5. Calculate the selected RAGAS retrieval metric using retrieved and reference contexts 
            with legacy RAGAS evaluation API.
    """
    keywords = case.get("keywords", [])

    start_time = time.perf_counter()
    
    results = retriever.retrieve_relevant_jobs_hybrid(
        job_index,
        case["query"],
        k,
        keywords,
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

    reference_contexts = [
        job["retrieval_description"]
        for job in all_jobs
        if job["job_id"] in case["relevant_job_ids"]
    ]

    retrieval_metric_non_llm = helper.calculate_retrieval_metric_non_llm(
        metric, 
        case["query"], 
        retrieved_contexts, 
        reference_contexts
    )

    metric_name = (
        type(metric).__name__
        if not isinstance(metric, type)
        else metric.__name__
    )

    helper.save_retrieval_result(
        {
            "query_id": case["query_id"],
            "query": case["query"],
            "k": k,
            metric_name: retrieval_metric_non_llm,
            "retrieved_job_ids": retrieved_job_ids,
            "relevant_job_ids": case["relevant_job_ids"],
            "latency_s": round(latency, 3),
        }
    )

    # Console output.
    print(f"Query: {case["query_id"]} . {case["query"]}")   
    print(f"Metric retrieval/non-llm: {metric_name}: {retrieval_metric_non_llm}\n")