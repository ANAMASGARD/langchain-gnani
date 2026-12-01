# Working on langchain-gnani

- Keep the typed Python package in `src/langchain_gnani/` and preserve its `py.typed` marker.
- Use Python 3.15 and run `uv sync --locked` to reproduce the development environment.
- Use `uv add` for runtime dependencies and `uv add --dev` for development tools. Commit `pyproject.toml` and `uv.lock` together when changing dependencies.
- Run `uv run ruff check .` and `uv run mypy src` before committing. Run `uv run pytest` once the project has tests.
- Use `git commit -s` to sign off commits.
