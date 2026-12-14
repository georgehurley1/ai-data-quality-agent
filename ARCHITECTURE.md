# Plan: AI Data Quality Agent: proof-of-concept architecture

## Current state
- `ai-data-quality-agent/` is empty: no code, no git repo, so we start from scratch (Python 3.11+).
- Dependencies: `anthropic` (the official SDK) and `pandas` for profiling. Add `pytest` for development only.

## Package layout (`src/dq_agent/`)
- `ingest.py`: `load_csv(path) -> pd.DataFrame`. Handles encoding and delimiter sniffing, with size and row limits.
- `profiling/`: plain functions with no LLM involved, e.g. `column_stats`, `null_report`, `type_inference`, `outliers`, `duplicates`, `pattern_check`. They return typed dataclasses (`ColumnProfile`, `DatasetProfile`).
- `tools/registry.py`: a `Tool` record holding name, description, JSON schema (`strict: true`) and handler, so a new tool takes one registration call.
- `tools/handlers.py`: thin adapters that expose the profiling functions to Claude (e.g. `get_column_profile`, `sample_rows`, `value_counts`, `check_regex`, `compare_columns`). Each returns compact JSON, never the raw dataset.
- `agent/loop.py`: a manual Messages API tool loop. It runs tool calls, returns every result in one user message, sets an iteration cap, and stops on `end_turn` or `refusal`.
- `agent/prompts.py`: the system prompt plus the final-output instruction.
- `rules/models.py`: a `ValidationRule` dataclass (id, column, rule type, params, rationale, evidence, severity, status of proposed, approved or rejected).
- `rules/review.py`: a CLI step for human approval (approve, reject or edit each rule). Approved rules are saved to `rules.json`.
- `rules/engine.py`: runs the approved rules deterministically against a CSV, which closes the loop.
- `cli.py`: built on `argparse`, with commands `profile <csv>`, `investigate <csv>`, `review` and `validate <csv>`.
- `config.py`: model id, effort, limits. Credentials come from `ant auth login` or `ANTHROPIC_API_KEY`.

## Data flow
1. The CSV goes into `ingest` (DataFrame), then deterministic `profiling` produces a `DatasetProfile` summary.
2. Claude receives the summary plus the tool definitions, never the full data.
3. Claude calls tools to dig into suspicious columns, and the handlers query the DataFrame locally.
4. Claude ends with proposed rules as structured JSON, which is checked against the `ValidationRule` schema.
5. A human reviews them and approved rules go to `rules.json`. The `validate` command applies them to new CSVs.

## Claude API choices
- Model `claude-opus-5-5`, adaptive thinking, with `effort` set explicitly (start at `medium`) and streaming via `get_final_message()`.
- `tool_choice: auto` (forced tool choice returns a 400 on this model). Final rules are requested through structured output (`output_config.format`).
- Server-side refusal `fallbacks: "default"` is on, and the loop checks `stop_reason` before running any tool.
- Why a self-hosted manual loop: the tools need the local DataFrame and you want a human approval gate. Managed Agents is the hosted alternative if we want it later.

## Implementation stages
1. Scaffold `pyproject.toml`, the package, ingest and profiling, with unit tests on small fixture CSVs.
2. Add the `profile` CLI and a messy sample dataset (nulls, mixed types, bad emails, outliers, duplicates).
3. Build the tool registry and handlers, testable offline by calling the handlers directly.
4. Build the agent loop and prompts, with a mocked client in tests and one real smoke run.
5. Add the rule models, structured final output and the review CLI.
6. Add the rule engine and the `validate` command; a README with architecture notes and a demo transcript.

## Extension points (later)
- New tools via the registry, other file formats via `ingest`, and a Streamlit UI on top of the same modules.
- Export rules to Great Expectations or Pandera, and add evals on seeded-defect datasets.
