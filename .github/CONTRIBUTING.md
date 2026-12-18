# Contributing

Issues and pull requests are welcome. Please open pull requests against `main`. The full check suite runs in Docker with `tests/run_suite.sh`, and CI runs the same checks on every pull request.

The lint and test tool configs live in `.config/`. Pylint (for production code), pytest and coverage settings are in `pyproject.toml`, and the tests' pylint settings are in `tests/config/pylintrc`. Every tool is run with an explicit config path, in `tests/run_suite.sh` and the `package.json` scripts.

Report security problems privately, as [.github/SECURITY.md](/.github/SECURITY.md) describes, not in a public issue.

## Licence

HolyWhisper is licensed under AGPL-3.0-only, and there's no contributor licence agreement. By contributing you agree your contribution is licensed under AGPL-3.0-only.
