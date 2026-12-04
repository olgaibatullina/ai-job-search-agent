"""Shared fixtures for evaluation tests."""

import pytest
import json

from config import paths
from src.rag import vector_index


@pytest.fixture(scope="session")
def job_index():
    """Provide a FAISS index for the test session."""
    job_index = vector_index.get_job_index()
    yield job_index


@pytest.fixture(scope="session")
def all_jobs():
    """Load all jobs from the raw jobs dataset.

    Yields:
        list[str]: All jobs from the raw jobs dataset.
    """

    with paths.PROCESSED_JOBS.open("r", encoding="utf-8") as file:
        yield json.load(file)