# Third-party software

The core repository is derived from Microsoft `reliableAI` and retains its
Apache-2.0 license.

The optional Table 2 rerun adapters install the following official
implementations at pinned commits:

| Method | Repository | Commit |
|---|---|---|
| ICD | https://github.com/IntelLabs/causality-lab | `36625da6eeef059e36dab2b4467235a036136b76` |
| M3HC | https://github.com/mensxmachina/M3HC | `a82919329608d1d6482f476873ec559b4839665e` |
| GPS | https://github.com/tomc-ghub/gps_uai2022 | `aaf650be0abf7b4eb48d7b344bbcd5a962f2fc00` |

The source trees are not vendored in this repository. Run
`scripts/official_baselines/setup_official_table2_baselines.ps1` to clone the
exact commits. Each project remains governed by its own license.
