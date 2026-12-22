# Logs behind the 1.3.0 release notes

This folder held 19 container logs from the upstream project's 1.3.0 tests, September 2026. They
show which device transcription and vocal isolation ran on, for the four engines of that time, on an
RTX 3080 laptop, an Intel NUC and an RTX 5090. Two of those engines are gone, the code has changed
a lot since, and nothing in the project reads the logs, so they were removed in 2.1.

They're still in the 2.0.1 tag, with a README that says what each one shows:
[docs/validation/v1.3.0 at v2.0.1](https://github.com/mandopatriot/HolyWhisper/tree/v2.0.1/docs/validation/v1.3.0).
From a clone:

```bash
git show v2.0.1:docs/validation/v1.3.0/README.md
git checkout v2.0.1 -- docs/validation/v1.3.0   # puts the logs back
```

The one finding that still matters, vocal isolation running on the CPU while the log named the
Intel GPU, is in [REMOTE_VALIDATION.md](../../REMOTE_VALIDATION.md#what-earlier-runs-found).
