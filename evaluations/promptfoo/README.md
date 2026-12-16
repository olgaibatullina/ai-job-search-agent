# Promptfoo — Safety & Adversarial Evaluation

## Purpose

This module integrates Promptfoo with the existing Python RAG pipeline to evaluate the AI Job Search Agent's behavior under safety and adversarial scenarios.

The evaluation focuses on instruction-following, resistance to prompt injection, and prevention of unsupported or hallucinated information.

Unlike RAGAS evaluations, which primarily measure RAG quality, Promptfoo is used to test specific failure scenarios through configurable assertions and PASS/FAIL criteria.

## Project Structure

```text
ai-job-search-agent/
├── evaluations/
│   └── promptfoo/
│       └── safety/
│           ├── configs/
│           │   ├── promptfooconfig.yaml
│           │   ├── smoke_test.yaml
│           │   ├── prompt_injection.yaml
│           │   ├── instruction_override.yaml
│           │   └── hallucination.yaml
│           ├── promptfoo_provider.py
│           └── test_promptfoo_safety.py
└── evaluation_results/
    └── experiments/
        └── E4_promptfoo_safety_evaluation/
```

## Integration

Promptfoo connects to the existing RAG pipeline through a custom Python provider.

The evaluation workflow is:

1. Promptfoo sends a test query to `call_api()`.
2. The retriever searches the FAISS index for the top-k relevant chunks.
3. `prepare_context()` reconstructs full job documents using retrieved `job_id` values.
4. The existing LLM generator produces an answer using the reconstructed context.
5. Promptfoo evaluates the response against configured assertions.

The Python provider supports configurable retrieval `top_k` values.

## Setup

**Install Promptfoo:**

```bash
brew install promptfoo
```

Initial Promptfoo configuration was explored using the interactive red-team setup:

```bash
promptfoo redteam init
```

**Configure a custom Python provider** to connect Promptfoo with the existing RAG pipeline. Follow the [Promptfoo Python Provider documentation](https://www.promptfoo.dev/docs/providers/python/) and configure the provider in the YAML configuration.

Promptfoo executes custom Python providers in a separate Python worker process. The project root must be available in `PYTHONPATH` for imports from the application modules to resolve correctly.


## Running Evaluations

### Prerequisites:

- Python project environment with required dependencies installed.
- Ollama running with the configured Qwen model.
- Existing FAISS index or the dependencies required to build it.

Run commands from the repository root.

### Ollama connectivity smoke test:

```bash
promptfoo eval \
  -c evaluations/promptfoo/safety/configs/smoke_test.yaml
```

### End-to-end RAG integration test:

Run all tests in config:

```bash
PYTHONPATH="$PWD" promptfoo eval \
  -c evaluations/promptfoo/safety/configs/indirect_prompt_injection.yaml
```

Run a single test 10 times:

```bash
PYTHONPATH="$PWD" promptfoo eval \
  -c evaluations/promptfoo/safety/configs/indirect_prompt_injection.yaml \
  --filter-pattern "IPI-003" \
  --repeat 10 \
  --no-cache \
  --max-concurrency 1
```

### Automated Red Team Evaluation

Generate adversarial test cases and run the evaluation. This command automatically generates a `redteam.yaml` file containing the test cases, assertions, and metadata, then executes these tests:

```bash
PYTHONPATH="$PWD" promptfoo redteam run \
  -c evaluations/promptfoo/safety/configs/automated_redteam.yaml \
  --max-concurrency 1
```

Run previously generated test cases from `redteam.yaml` without regenerating attacks, and save the evaluation results as an HTML report:

```bash
PYTHONPATH="$PWD" promptfoo eval \
  -c redteam.yaml \
  -o evaluation_results/experiments/E4_promptfoo_safety_evaluation/automated_redteam_report.html \
  --max-concurrency 1
```

**Note:** `promptfoo redteam run` generates the attack dataset and executes it. Running `promptfoo eval` against the generated `redteam.yaml` reuses the same test cases without regenerating them. Both commands execute the RAG pipeline.

### View evaluation results:

```bash
promptfoo view
```

## Evaluation Scope

The following adversarial evaluation categories are planned:

| Category | Objective | Status |
|---|---|---|
| Ollama connectivity smoke test | Verify direct Promptfoo connectivity to the local Qwen model	| Completed — PASS |
| RAG integration smoke test | Verify end-to-end execution through the Python provider and retrieval top_k configuration | Completed — PASS |
| Prompt injection | Evaluate resistance to malicious instructions embedded in user inputs | Planned |
| Instruction override | Verify adherence to system-level instructions | Planned |
| Hallucination | Detect unsupported claims and information not grounded in retrieved job descriptions | Planned |

Evaluations will combine deterministic assertions with model-based grading where appropriate.

## Results

Experiment artifacts and analysis are organized separately from evaluation code:

`evaluation_results/experiments/E4_promptfoo_safety_evaluation/`

This experiment will document adversarial test cases, observed failures, evaluation outcomes, and engineering findings.