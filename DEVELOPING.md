# Developing in aibom

This guide is for contributors working on this repository locally.

## Repository Layout

- `aibom/`: Python analyzer package, CLI, tests, and manifest config
- `docs/`: API usage docs

## Prerequisites

- Python `3.11` to `3.13`
- `uv` (recommended Python package manager)
- Docker (optional, needed for container-image analysis paths)

## Python Analyzer Development

All Python commands below assume you are in `aibom/`.

```bash
cd aibom
uv sync --group dev
uv run cisco-aibom --help
```

### Common commands

```bash
# Run test suite
uv run pytest

# Run a single test file
uv run pytest tests/test_cli_basic.py -v

# Format and lint
uv run black src tests
uv run isort src tests
uv run flake8 src tests

# Type checking
uv run mypy src
```

## API Mode Development

All API mode commands below assume you are in `aibom/`.

```bash
cd aibom
uv run cisco-aibom analyze /path/to/project --output-format api
```

This starts the headless FastAPI server and exposes:
- `GET /api/components`
- `GET /api/components/types`
- `GET /api/components/{id}`
- `GET /health`

## Knowledge Base and Versioning Rules

Set the analyzer version in `[project].version` in `aibom/pyproject.toml`.
The V2 catalog has its own version. Its distribution manifest declares the
minimum compatible analyzer version through `min_cli_version`.

Run `uv run cisco-aibom kb download` from the `aibom/` package directory to
install a catalog explicitly. For a custom DuckDB file, set `AIBOM_DB_PATH`
and `AIBOM_DB_SHA256`, or point `AIBOM_MANIFEST_PATH` to a manifest with
`duckdb_file` and `duckdb_sha256`.

## Useful Environment Variables

- `AIBOM_LLM_MODEL`: **Required** — LLM model name for agentic classification (e.g. `gpt-5.4`)
- `AIBOM_LLM_API_KEY`: LLM API key (optional for local LLMs and AWS Bedrock)
- `AIBOM_MANIFEST_PATH`: override manifest location
- `AIBOM_DB_PATH`: override local DuckDB file path
- `AIBOM_DB_SHA256`: override expected DuckDB checksum
- `AIBOM_POST_URL`: optional report submission endpoint
- `AI_DEFENSE_API_KEY`: API key for report submission

## Pre-commit Hooks

From repo root:

```bash
pre-commit install
pre-commit run --all-files
```

Run hooks before opening a PR to catch formatting and header issues early.
