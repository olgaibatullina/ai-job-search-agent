"""RAG pipeline step 3: Vector store builder.

This module is part of the AI Job Search Agent RAG pipeline.
It creates a FAISS vector store from document chunks using
a Hugging Face Sentence Transformers embedding model.

V1: Uses LangChain's FAISS integration to embed document chunks
and store their vector representations for similarity search.
"""

from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from src.rag import loader, chunker
from config import config, paths


def create_vector_store(
    chunks: list[Document],
    embedding_model: HuggingFaceEmbeddings,
) -> FAISS:
    """Create a FAISS vector store from document chunks.

    Args:
        chunks: A list of document chunks to be embedded and stored.
        embedding_model: The embedding model used to generate vectors.

    Returns:
        A FAISS vector store containing the document chunks and their embeddings.
    """

    # FAISS.from_documents() embeds each chunk using the provided
    # embedding model and stores the resulting vectors with the documents.
    return FAISS.from_documents(documents=chunks, embedding=embedding_model)


def get_job_index():
    """
    Prepare a FAISS index for the retrieval evaluation test session.

    Loads an existing local FAISS index if available. Otherwise, loads the
    raw job data, splits the documents, creates embeddings, builds the index,
    and saves it locally for reuse across future test runs.

    Note:
        The current implementation only checks whether the FAISS index
        exists. It does not yet validate whether the index is up to date
        with the current raw job data, chunking configuration, or embedding
        model. A fingerprint/version mechanism should be added later to
        detect stale indexes and trigger a rebuild when these inputs change.

    Yields:
        FAISS: A FAISS index containing the job documents for retrieval tests.
    """

    embedding_model = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODELS["bge"]["model"]
    )

    # Load the existing FAISS index if available; else create and save a new index.     
    if paths.FAISS_INDEX.exists():       
        job_index = FAISS.load_local(paths.FAISS_INDEX, embedding_model, allow_dangerous_deserialization=True)
        
    else:       
        documents = loader.load_documents(paths.PROCESSED_JOBS)      
        job_index = create_vector_store(chunker.split_text(documents), embedding_model)
        job_index.save_local(paths.FAISS_INDEX)

    return job_index


def main():
    embedding_model = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODELS["mpnet"]["model"])
    documents = loader.load_documents(paths.PROCESSED_JOBS)

    # Split full job descriptions into chunks before embedding and indexing.
    vector_store = create_vector_store(chunker.split_text(documents), embedding_model)

    # Number of vectors stored in the FAISS index and dimension of each embedding vector.
    print(vector_store.index.ntotal)
    print(vector_store.index.d)


if __name__ == "__main__":
    main()