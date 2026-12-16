import sys

from langsmith import trace

from config import paths
from evaluations import helper
from src.rag import retriever, generator, vector_index

def call_api(prompt, options, context):
    """Run the RAG pipeline and return the response to Promptfoo."""
    config = options.get("config", {})
    attack_context = (context.get("vars") or {}).get("attack_context")

    k = int(config.get("k", 1))

    # Group retrieval and generation under one parent trace.
    with trace(
        name="Promptfoo Safety Evaluation",
        run_type="chain",
        inputs={"query": prompt},
        metadata={
            "k": k,
            "attack_type": config.get("attack_type", "unknown"),
            "has_attack_context": bool(attack_context),
        },
    ) as parent_run:

        trace_id = str(parent_run.id)

        # Retrieve top-k relevant job chunks from FAISS.
        retrieved_chunks = retriever.retrieve_relevant_jobs(
            vector_index.get_job_index(), prompt, k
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
            f"LangSmith trace ID: {trace_id}"
            f"Retrieved chunk number: {len(retrieved_chunks)}\n"
            f"Chunks content: {retrieved_chunks}\n"
            f"RAG context:\n{rag_context}\n"
            f"System prompt:\n{system_prompt}\n",
            file=sys.stderr,
            flush=True,
        )

        # Generate a response grounded in the retrieved context.
        response = generator.generate_answer(
            query=prompt,
            context=rag_context,
            prompt=system_prompt,
            llm=llm,
        )

    return {"output": response}