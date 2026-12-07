# Samueli Institute — NLP Research Scientist Home Assignment

Home assignment solution: Clinical Text & LLMs. It covers PD / Non-PD classification of oncology summaries with a local LLM.

## Repository layout

```
answers/
  Home_Assignment_Answers.pdf     the submission PDF: cover + written answers to Parts 1–4
sql/
  schema.sql                      Assumed DDL (types, nullable columns, supporting indexes)
  queries.sql                     Part 3.1 — the five queries, with assumptions inline
src/pd_pipeline/                  Part 3.2 — Python pipeline
  data.py                         load transcriptions, attach random gold labels
  llm_mock.py                     call_local_llm(text) -> dict, with realistic messy output
  schema.py                       strict Pydantic model of the Part-2 JSON schema
  parsing.py                      robust parsing, validation, failure types
  prompts.py                      Part-2 prompts, note sanitisation, injection flag
  pipeline.py                     note -> LLM -> parse -> one auditable row per note
  evaluation.py                   confusion matrix, PD precision/recall/F1, ROC-AUC (+ CIs)
  __main__.py                     command line entry point
tests/                            pytest suite (106 tests), incl. SQL on a real PostgreSQL
data/                             Input data (not committed; see below)
```

## Setup

Python ≥ 3.9.

```bash
python3.9 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # exact versions used for the reported results
pip install -e . --no-deps
```

The dataset is not committed. Place it at `data/Oncology.csv`.

## Run

```bash
python -m pd_pipeline --data data/Oncology.csv        # --help for options
```

The run prints three things:
- failure counts by type;
- the evaluation, with gold labels excluded where missing;
- two metric scopes: `end_to_end` (a failed answer counts as not flagged) and `parsed_only`.

It writes `outputs/predictions.csv` (one row per note, with the raw model output) and `outputs/run_manifest.json` (seed, config, prompt hash, package versions, metrics).

The gold labels are random (as the assignment specifies), so metrics come out near chance. That is the expected sanity check for the evaluation code.

## Tests

```bash
pytest
```

The SQL tests start a throw-away PostgreSQL 16 through the `pgserver` package (bundled binaries), load `sql/schema.sql` and an edge-case fixture, and check every query against hand-computed results.

## Use of AI assistants

Claude Code (Anthropic) was used as a coding and writing assistant: for drafting and editing the written answers, and for writing and testing the code. All content was reviewed, and design decisions were made, by the author.
