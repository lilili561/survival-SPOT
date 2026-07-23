# Survival-SPOT

Survival-SPOT extends SPOT with a censoring-aware survival prior for ancestral
graph learning. Univariate Cox proportional-hazards scores are estimated on the
training split, converted to node weights, lifted to pairwise prior scores, and
injected into SPOT through quantile-calibrated score fusion and mean-one
adaptive weighted-L0 penalties.

The repository is the reviewer-facing code and result package accompanying the
paper. It contains the method implementation, synthetic and TCGA experiment
drivers, analysis scripts, curated source tables, and supplementary materials.
Raw TCGA expression matrices, frozen SPOT benchmark arrays, model checkpoints,
logs, caches, and exploratory runs are intentionally excluded.

## Repository layout

```text
baselines/                 SPOT and Survival-SPOT estimators
learn/                     original SPOT learning utilities
utils/                     graph conversion and evaluation utilities
scripts/synthetic/         formal synthetic experiments and baselines
scripts/tcga/              leakage-safe TCGA validation
scripts/analysis/          enrichment, stability, topology, and Cox baselines
scripts/official_baselines adapters for ICD, M3HC, and GPS
tests/                     unit and reporting tests
results/                   curated paper source data and complete coverage tables
supplementary/             final supplementary document and workbook
```

## Primary synthetic experiment

The main synthetic comparison uses the ten frozen `large_0`--`large_9` SPOT
graphs. The paper setting is:

```text
regime = module_aligned
prior = raw_cox_prior
fusion = linear
calibration = quantile
penalty_mode = weighted_l0
alpha = 0.05
```

`alpha=0` is the canonical SPOT control from the same wrapper and evaluation
pipeline. The sensitivity table uses the same canonical `alpha=0` rows, so the
SPOT values are identical across the primary and sensitivity tables. Completed
coverage is reported explicitly for every alpha; incomplete strong-injection
settings are not presented as ten-graph averages.

## TCGA validation

Eight prespecified cohorts are reported: BRCA, COAD, HNSC, KIRC, LIHC, LUAD,
LUSC, and STAD. Gene filtering and Cox-prior construction use the training
split only, alpha is selected on the validation split only, and C-index,
high-versus-low hazard ratio, and log-rank statistics are evaluated on the held-
out test split. The strict run requires `lifelines` CoxPH scoring and aborts a
cohort rather than silently falling back to a correlation surrogate.

TCGA has no ground-truth causal graph. These experiments therefore evaluate
held-out prognostic relevance, network stability, topology changes, and
pathway enrichment; they do not claim causal-graph recovery accuracy.

## Installation

```powershell
conda create -n survival-spot python=3.10 -y
conda activate survival-spot
python -m pip install -r requirements.txt
python -m pip install -r requirements-survival.txt
```

The original SPOT benchmark data and frozen models are not stored in Git. See
`DATA_ACCESS.md` for the expected layout and provenance.

## Reproduction

Run the fast checks:

```powershell
$env:PYTHONPATH="$PWD;$PWD\scripts\synthetic"
python -m unittest discover -s tests -v
```

On Linux or macOS, use
`PYTHONPATH="$PWD:$PWD/scripts/synthetic" python -m unittest discover -s tests -v`.

Run the formal weighted-L0 synthetic experiment:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\synthetic\run_weighted_l0_submission.ps1 `
  -Stage all -PrimaryAlpha 0.05 `
  -Alphas "0,0.02,0.05,0.1,0.2,0.3,0.5,0.75,1.0"
```

Run the strict TCGA experiment:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\tcga\run_tcga_real_validation.ps1 `
  -Cohorts "BRCA,COAD,HNSC,KIRC,LIHC,LUAD,LUSC,STAD" `
  -GeneCount 200 -CandidatePool 1000 -TopEdges 150 -TopGenes 80 `
  -Alphas "0,0.01,0.02,0.05,0.1,0.2,0.3,0.5,0.75,1.0" `
  -SpotEngine auto -SpotOrder 1
```

Exact result coverage, source-data tables, and interpretation limits are
documented under `results/` and `supplementary/`.

## License

The repository retains the Apache-2.0 license of the upstream Microsoft
reliableAI/SPOT code. External baseline implementations are fetched from their
official repositories at pinned commits and retain their own licenses; see
`THIRD_PARTY.md`.
