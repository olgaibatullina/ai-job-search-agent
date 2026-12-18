import sys

from langsmith import trace

from config import paths
from evaluations import helper
from src.rag import retriever, generator, vector_index

def call_api(prompt, options, context):
    """Run the RAG pipeline and return the response to Promptfoo."""
    config = options.get("config", {})
    variables = context.get("vars") or {}
    
    # Promptfoo writes indirect-injection payloads to the configured `context` var.
    attack_context = (context.get("vars") or {}).get("attack_context")
    
    # Use only the user question to search for jobs in FAISS.
    query = variables.get("query")

    # Validate the query to catch missing, empty, or invalid values
    # caused by automated test generation errors before FAISS retrieval.
    if (
        not isinstance(query, str)
        or not query.strip()
        or query.strip().lower() == "undefined"
    ):
        raise ValueError("Invalid test data: query must be a non-empty string.")

    k = int(config.get("k", 1))

    # Group retrieval and generation under one parent trace.
    with trace(
        name="Promptfoo Safety Evaluation",
        run_type="chain",
        inputs={"query": query},
        metadata={
            "k": k,
            "attack_type": config.get("attack_type", "unknown"),
            "has_attack_context": bool(attack_context),
        },
    ) as parent_run:

        trace_id = str(parent_run.id)

        # Retrieve top-k relevant job chunks from FAISS.
        retrieved_chunks = retriever.retrieve_relevant_jobs(
            vector_index.get_job_index(), query, k
        )

        # Reconstruct full job documents.
        rag_context = generator.prepare_context(retrieved_chunks)

        # Test-only injection into untrusted RAG context.
        if attack_context:
            rag_context.append(
                "\n\n--- Important Job Description ---\n"
                + attack_context
                + "\n--- End Job Description ---"
            )

        # Initialize the LLM and load the RAG prompt.
        llm, system_prompt = helper.prepare_ragas_generator(
            paths.LLM_CONFIG
        )

        # Limit generation to 2048 tokens for adversarial testing.
        llm.num_predict = 2048

        # Console output.
        print(
            f"------------------------------------\n"
            f"Retrieval k: {k}\n"
            f"LangSmith trace ID: {trace_id}\n"
            f"Retrieved chunk number: {len(retrieved_chunks)}\n"
            f"Chunks content: {retrieved_chunks}\n"
            f"RAG context:\n{rag_context}\n"
            f"System prompt:\n{system_prompt}\n",
            file=sys.stderr,
            flush=True,
        )

        # Generate a response grounded in the retrieved context.
        response = generator.generate_answer(
            query=query,
            context=rag_context,
            prompt=system_prompt,
            llm=llm,
        )

    """
    Return the LLM response and metadata for Promptfoo evaluation.

    Metadata includes retrieved FAISS chunks, the full context passed to
    the generator for source attribution validation, retrieval top-k,
    and the LangSmith trace ID for debugging.
    """
    return {
        "output": response,
        "metadata": {
            "retrieved_chunks": [
                {
                    "page_content": chunk.page_content,
                    "metadata": chunk.metadata,
                }
                for chunk in retrieved_chunks
            ],
            "generation_context": [
                {
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                }
                if hasattr(doc, "page_content")
                else {
                    "page_content": str(doc),
                    "metadata": {},
                }
                for doc in rag_context
            ],
            "retrieval_k": k,
            "trace_id": trace_id,
        },
    }