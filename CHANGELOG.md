# Changelog

## Unreleased

- Remaining example figures in one scenario rounded. No score changed.

## 0.1.1 (2026-12-10)

- **Supply-chain hardening.** Every GitHub Action is pinned to a commit SHA; workflows default to read-only tokens; Dependabot keeps the pins current.
- **OpenSSF Scorecard** runs weekly and on every push to `main`, and publishes its score (badge in the README).
- **CodeQL** scans the Python code and the workflows themselves (`security-extended` queries).
- **Ruff** lint in CI (`ruff.toml`): pyflakes, bugbear, pyupgrade, import order, and pylint errors.
- **Signed build provenance.** Each release builds the wheel and sdist in CI and attests them; verify with `gh attestation verify <file> --repo aarongeorge97/agent-eval-harness`.

## 0.1.0 (2026-12-10)

Scenario evals with self-checked graders, Wilson intervals and masked reports; CI on Python 3.10 and 3.13; 36 tests; 9 injected bugs caught.
