# Data access and expected layout

Raw patient-level TCGA data and the approximately 2 GB frozen SPOT benchmark
arrays are not included in this GitHub repository.

## Frozen SPOT benchmark

Obtain the SPOT benchmark data and frozen model files from the upstream
Microsoft `reliableAI` SPOT release used by the paper. Place them as:

```text
frozen_spot_baseline/
  data/test/large_0/
  ...
  data/test/large_9/
  model/
```

Each graph directory must contain at least `X.npy` and `cpag.pkl`. The
paper-facing result package includes checksums and aggregate baseline tables,
not the large binary arrays.

## TCGA data

The strict real-data run used UCSC Xena/GDC STAR-FPKM expression and overall-
survival tables for BRCA, COAD, HNSC, KIRC, LIHC, LUAD, LUSC, and STAD. Arrange
the downloaded files as:

```text
TCGA data/
  BRCA/TCGA-BRCA.star_fpkm.tsv
  BRCA/TCGA-BRCA.survival.tsv
  ...
  STAD/TCGA-STAD.star_fpkm.tsv
  STAD/TCGA-STAD.survival.tsv
```

The repository does not redistribute these source files. Cohort sample counts,
event counts, split sizes, and the Cox implementation status used in the paper
are provided in `results/tcga/tables/R1_cohort_information.csv`.

## Gene-set resources

The enrichment analysis uses the archived GMT files under
`results/tcga/gene_resources/`:

- MSigDB Hallmark 2020
- KEGG 2021 Human
- GO Biological Process 2023
- GO Molecular Function 2023
- GO Cellular Component 2023

The download manifest records the original Enrichr endpoints. The HGNC
Ensembl-to-symbol mapping included in the repository is the exact mapping used
for the reported analysis.
