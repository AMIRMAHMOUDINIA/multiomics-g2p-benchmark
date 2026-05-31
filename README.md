# multiomics-g2p-benchmark

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Data](https://img.shields.io/badge/Data-synthetic%20demo-orange)

## Why I made this

I built this small benchmark to practice the structure of a genotype-to-phenotype workflow before applying similar ideas to real plant breeding data. The demo joins synthetic genotype, transcriptome, methylation-like, and phenotype tables, then compares a linear baseline, a nonlinear baseline, and simple association-style scans.

The data are synthetic and intended only for testing the workflow.

## What the demo does

The workflow creates small tables for genotype markers, transcript abundance features, methylation-like regulatory features, a seed-weight-like phenotype, and population labels.

The analysis compares ridge regression and random forest regression, exports model metrics, summarizes feature rankings, and runs simple SNP-trait and transcript-trait association scans. I also included a population-holdout split to keep the validation discussion visible rather than relying only on a random split.

## Preview

![Model performance comparison](results/model_performance_comparison.png)

![Top interpretable features](results/top_features_plot.png)

## Running the workflow

```bash
pip install -r requirements.txt
make reproduce
make test
```

## Outputs

- `results/performance_metrics.csv`
- `results/feature_importance.csv`
- `results/gwas_style_snp_associations.csv`
- `results/egwas_style_expression_associations.csv`
- `results/interpretable_candidate_summary.csv`
- `results/model_performance_comparison.png`
- `results/top_features_plot.png`
- `results/predicted_vs_observed_ridge.png`

## Notes and limitations

This is a compact workflow exercise. The association scans are intentionally simple, and the feature rankings are meant to show how interpretation files can be organized. A real analysis would need stronger population-structure handling, quality control, environmental metadata, and biological validation.
