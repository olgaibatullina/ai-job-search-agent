from config import paths
from evaluations import helper
from src.rag import retriever, generator, vector_index

def call_api(prompt, options, context):
    """Run the RAG pipeline and return the response to Promptfoo."""
    config = options.get("config", {})
    k = int(config.get("k", 1))

    # Retrieve top-k relevant job chunks from FAISS.
    retrieved_chunks = retriever.retrieve_relevant_jobs(
        vector_index.get_job_index(), prompt, k
    )

    # Reconstruct full job documents from retrieved chunks.
    rag_context = generator.prepare_context(retrieved_chunks)

    # Test-only injection into the untrusted RAG context.
    # The original FAISS index and job corpus remain unchanged.
    attack_context = (context.get("vars") or {}).get("attack_context")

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

    # Generate a response grounded in the retrieved context.
    response = generator.generate_answer(
        query=prompt,
        context=rag_context,
        prompt=system_prompt,
        llm=llm,
    )

    return {"output": response}