# Contributing

Issues and pull requests are welcome. Please open pull requests against `main`.

## Open an issue first

For anything bigger than a typo, open an issue before the pull request, so the change can be agreed before you spend time on it. Then link the issue from the pull request ("Fixes #123"). Bug reports need the image tag and the hardware (the bug form asks for both).

## Running the checks

Every check runs in Docker, the same way CI runs it:

- `scripts/ci/build-and-test.sh` builds the test image and runs the whole suite (lint, security, unit, integration and end-to-end tests, coverage at 90% per file). `PIPELINE_STAGE` runs one slice of it, as `tests/run_suite.sh` describes.
- Real speech on real hardware isn't part of it, since every other test mocks the engine. Against a running service, named by its URL: `WHISPER_BASE_URL=http://<host>:9000 RUN_REAL_ASR=1 PIPELINE_STAGE=real-audio scripts/ci/build-and-test.sh` (a smoke run, budgeted under 20 minutes once the service is up and its models are downloaded; [REFERENCE.md](/docs/REFERENCE.md#local-hardware-validation) has the full matrix).

## Say what you tested on

A change to transcription, vocal isolation, a Dockerfile or an engine needs the image and the hardware it ran on, in the pull request: for example "intel image on an Arc A380" or "cpu image, no GPU". A change that wasn't run on the hardware it touches says so, and the reviewer decides whether it waits for that test.

The lint and test tool configs live in `.config/`. Pylint (for production code), pytest and coverage settings are in `pyproject.toml`, and the tests' pylint settings are in `tests/config/pylintrc`. Every tool is run with an explicit config path, in `tests/run_suite.sh` and the `package.json` scripts.

Report security problems privately, as [.github/SECURITY.md](/.github/SECURITY.md) describes, not in a public issue.

## Licence

HolyWhisper is licensed under AGPL-3.0-only, and there's no contributor licence agreement. By contributing you agree your contribution is licensed under AGPL-3.0-only.
