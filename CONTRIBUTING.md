# Contributing to nano-lm

Thanks for your interest in improving nano-lm. Contributions to the model, runtime, data pipeline, evaluation, notebooks, and documentation are welcome.

## Before you start

- For a larger change, open an issue or discussion first so the scope and approach can be agreed on.
- Keep changes focused and explain the problem they solve.
- Check the existing docs and code conventions before adding a new abstraction or dependency.

## Development setup

The project supports Python 3.10 and later. The CI workflow runs on Python 3.11.

```bash
git clone https://github.com/khaleddeissa/nano-lm.git
cd nano-lm
pip install -e ".[dev]"
```

## Tests and checks

Run the test suite before opening a pull request:

```bash
pytest -q
```

For a quick configuration check, you can also run:

```bash
python -m scripts.count_params
```

Add or update tests when changing behavior. Keep tests deterministic and runnable on CPU where practical. Changes to training, inference, tokenization, tools, or evaluation should include a short description of how they were checked.

## Code and documentation

- Follow the surrounding Python style, use type hints for public APIs, and keep dependencies minimal.
- Keep user-facing behavior and error messages clear; update relevant docs when behavior changes.
- For notebook changes, preserve the executable cells and keep saved outputs concise. Prefer a short start/middle/end log excerpt and useful final metrics over full training logs or progress-bar output.
- Do not commit datasets, checkpoints, generated logs, credentials, or tokens. Keep secrets in environment variables or the relevant notebook platform's secret store.
- If a change affects measured results, include the evaluation setup and any important scoring limitations.

## Pull requests

Include the following in your pull request description:

- What changed and why.
- Tests or other checks you ran, and their results.
- Any relevant output, screenshots, or result files for notebook or documentation changes.

Keep the PR focused and avoid unrelated formatting changes. Make sure no private data, credentials, or large generated artifacts are included.

## License

By contributing, you agree that your contributions are distributed under the license in the repository's [LICENSE](LICENSE) file.
