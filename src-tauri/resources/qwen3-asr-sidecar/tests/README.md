# Sidecar tests

Fast unit tests for `server.py` that mock out `torch` and `qwen_asr` so they
run in <1 s on any machine.

## Run

```bash
cd Handy/src-tauri/resources/qwen3-asr-sidecar
python -m venv .venv-test
source .venv-test/bin/activate
pip install -r tests/requirements-test.txt
pytest tests
```

Or via `uv`:

```bash
uv venv .venv-test
uv pip install -r tests/requirements-test.txt
uv run --python .venv-test/bin/python -m pytest tests
```

> The production install (`uv sync` against `pyproject.toml`) pulls in
> `torch`, `transformers`, and `qwen-asr` — those are not needed here because
> `conftest.py` patches them out via `fake_asr`.
