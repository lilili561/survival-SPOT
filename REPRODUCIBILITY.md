# Reproducibility and reporting policy

## Confirmatory synthetic setting

The main comparison is fixed at `weighted_l0`, `alpha=0.05`,
`module_aligned`, and `raw_cox_prior`. The baseline is the `alpha=0` output from
the same wrapper and evaluator. Random and inverse priors are the prespecified
negative controls.

All graph-level rows used for the paper tables are included under
`results/synthetic/curated/`. Every summary reports `N`. Strong-injection
settings with missing graph runs remain in the sensitivity source data with
their observed coverage and are not labeled as complete ten-graph results.

## TCGA split discipline

- Training split: candidate-gene filtering, univariate Cox scores, survival
  prior, and risk-score coefficients.
- Validation split: alpha selection.
- Test split: C-index, hazard ratio, and log-rank statistics.

The strict run sets `require_lifelines_cox=true`. A cohort is failed if CoxPH
prior construction or risk scoring falls back to the legacy survival-
correlation surrogate.

## Failure reporting

Raw console logs, tracebacks, temporary worker files, and failed exploratory
runs are excluded from the public package. Their scientific information is
retained as aggregate coverage: completed graphs, expected graphs, and failed
dataset counts. This keeps the repository auditable without exposing machine-
specific paths or irrelevant debugging output.

## Statistical interpretation

Synthetic paired tests are graph-level analyses across the ten frozen graphs.
TCGA comparisons are cohort-level and exploratory because only eight cohorts
are available. Pathway enrichment is reported with multiple-testing-adjusted
values and is interpreted as biological relevance support, not proof of a
specific causal mechanism.
