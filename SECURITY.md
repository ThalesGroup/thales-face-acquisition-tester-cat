<!--
SPDX-FileCopyrightText: 2026 THALES

SPDX-License-Identifier: MIT
-->

# Security

Every pull request, push to `main` and weekly schedule runs
[oss-analyzer](https://github.com/ThalesGroup/oss-analyzer) through
[`.github/workflows/security.yml`](.github/workflows/security.yml): SBOM,
dependency vulnerabilities, SAST, secrets, IaC, licenses and SPDX headers,
under one policy and one verdict. The report is available as the
`security-report` workflow artifact and summarized in a comment on the pull
request.

## Exclusions for understood risks

This repository is a **research face-recognition pipeline** (the simplified
pipeline behind the papers this work cites in
[README.md](README.md)): inference only, run on the researcher's own
environment, and **not meant to be deployed in production**. Two usages this
implies are flagged by the Semgrep scan yet are *part of how the research is
properly run*, not defects:

- `script_generator.py` **shells out by design**: it generates the script
  calls the research needs (conda activation, the pipeline launches) and
  runs them itself through `subprocess` with `shell=True`. The arguments are
  built by this same script, not taken from untrusted input, and the
  "injection" it performs is the intended functionality — launching the
  pipeline.
- `utils/pipeline.py` calls `torch.load()` on the research **model weights**,
  which ship as pickle (`.pt`) archives — the standard way PyTorch checkpoints
  are distributed for research code. The weights are trusted local files,
  curated in this repository; they are not data read from untrusted sources.

Because these findings are understood risks rather than bugs, they are
excluded from the security scan instead of being rewritten. Each exclusion
is as narrow as the setting allows, documented and reviewed here:

| Tool | Rule (identifier) | Location | Excluded by |
|---|---|---|---|
| semgrep | `python-subprocess-shell-true` (oss-analyzer in-house rule, reported as `security-reports..osa.semgrep.python-subprocess-shell-true`) | `script_generator.py:136` | [`sast.disabled_rules`](security/policy-global.yml) in `security/policy-global.yml` — it duplicates the registry packs' subprocess findings on the same line |
| semgrep | `python.lang.security.audit.dangerous-subprocess-use-tainted-env-args…` | `script_generator.py:136` | [`.semgrepignore`](.semgrepignore) — `script_generator.py` is skipped by the Semgrep scan |
| semgrep | `python.lang.security.audit.subprocess-shell-true…` | `script_generator.py:136` | [`.semgrepignore`](.semgrepignore) as above |
| semgrep | `trailofbits.python.pickles-in-pytorch…` | `utils/pipeline.py:62`, `:75`, `:86` | inline `# nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch` on each `torch.load()` call — skips the rule only for these three calls, the rest of the file stays scanned |

### Why each exclusion lives where it lives

- **`security/policy-global.yml`** (`sast.disabled_rules`) can only drop
  oss-analyzer's own in-house rules, hence the single
  `python-subprocess-shell-true` entry (the registry-pack duplicates of the
  same line are filtered by `.semgrepignore` below).
- **`.semgrepignore`** ignores the whole `script_generator.py` file for the
  Semgrep scan: the file's only purpose is executing the generated calls, and
  gitignored paths and inline annotations keep applying just as before, so
  nothing else in the scan changes.
- **Inline `# nosemgrep` annotations** in `utils/pipeline.py` skip the pickle
  rule line by line: registry-pack rules cannot be dropped per-rule in
  oss-analyzer's settings (only whole packs, which would discard hundreds of
  useful rules), and the rest of `pipeline.py` must stay scanned.

Everything outside these exclusions is scanned and gated exactly as the
workflow did before, including any *new* finding on these files (rule
changed, new call added…). To actually block a pull request, make the
`security` job a required status check.

## Reporting a security issue

See [our source paper](https://arxiv.org/abs/2508.00620) for the threat
model of this research; for issues with this repository, contact the
maintainers listed in [NOTICE.md](NOTICE.md).
