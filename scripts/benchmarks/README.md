# Bundled Benchmark Dataset Provenance & Generators

All curated CSV datasets shipped inside `saes.data` (loaded programmatically via `saes.datasets`) are **pre-generated and packaged directly in the `saes` distribution**, so users and CI pipelines never need external datasets or third-party ML libraries to run `saes` or `examples/`.

This directory archives the deterministic **data-generation provenance scripts** used to create the synthetic-free real empirical benchmarks, kept separate from `examples/` so that `examples/` contains exclusively pure `saes` usage workflows.

## Dataset Provenance Summary

| Bundled Dataset (`src/saes/data/`) | Rows | Provenance / Reproducibility Details |
| :--- | :---: | :--- |
| `metaheuristics_benchmark.csv` | 14,700 | Empirical jMetal multi-objective swarm/evolutionary study (`AutoMOPSOD`, `AutoMOPSORE`, `AutoMOPSOW`, `AutoMOPSOZ`, `NSGAII`, `OMOPSO`, `SMPSO` × 12 DTLZ/ZDT instances × 7 quality indicators × 25 runs). |
| `zcat_moo_benchmark.csv` | 12,000 | Empirical jMetal ZCAT multi-objective study preserved from `saes` git history (`4f8d805dde01fb0b2a624caf8f2335e872fd94bc:notebooks/ZCAT_study/ZCATSummary.csv`): 5 MOEAs (`MOEAD`, `MOEADDE`, `NSGAII`, `NSGAIIDE`, `SMPSO`) × 20 instances (`ZCAT1`–`ZCAT20`) × 4 indicators (`EP`, `HV`, `IGD+`, `NHV`) × 30 runs. |
| `ml_multidataset_cv.csv` | 8,100 | Generated via `generate_ml_benchmark.py`: 6 real `scikit-learn` classifiers (`ExtraTrees`, `HistGradientBoosting`, `KNN`, `LogisticRegression`, `RandomForest`, `SVC_RBF`) wrapped in leakage-free `ColumnTransformer` + `Pipeline` across 15 real classification datasets (4 `sklearn.datasets` built-ins: `Iris`, `Wine`, `BreastCancer`, `Digits` + 11 OpenML UCI/NASA PROMISE datasets by fixed `data_id`: `37`, `40`, `41`, `54`, `59`, `11`, `1464`, `1462`, `1494`, `31`, `1067`) using paired 3×10-fold stratified CV (`RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)`, $\rho = 1/9$) on `accuracy`, `f1_macro`, and `log_loss`. Generated with `scikit-learn==1.9.1`, `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1`. |
| `continuous_blackbox_benchmark.csv` | 5,400 | Generated via `generate_continuous_benchmark.py` (pure NumPy + SciPy, offline): 6 derivative-free stochastic optimizers (`DE`, `DualAnnealing`, `ES_10_20`, `NelderMeadRestarts`, `PSO`, `PowellRestarts`) under an identical budget of `2,000` evaluations across 15 shifted 10D functions (shift seed `20250101`, run seeds `100000 + 1000*fn + 100*alg + run`) × 30 independent runs on `best_fitness` and `runtime_ms`. |
| `moo_pareto_indicators.csv` | 960 | Curated 4-MOEA (`MOEA/D`, `NSGA-II`, `SMPSO`, `SPEA2`) × 4 ZDT/DTLZ instances × 5 Pareto indicators (`EPS`, `HV`, `IGD`, `IGD+`, `Spacing`) × 12 runs. |
| `ml_classification_cv.csv` | 480 | Lightweight 4-classifier (`KNN`, `MLP`, `RandomForest`, `SVM`) × 3 Iris variants × 2 metrics (`accuracy`, `loss`) × 20 CV folds quickstart fixture. |
| `continuous_optimization_fitness.csv`, `continuous_optimization_scores.csv`, `continuous_optimization_low_scale.csv` | 120 / 90 / 90 | Compact 3-optimizer (`DE`, `GA`, `PSO`) single-objective quickstart and unit-test fixtures across different metric scales and directions. |

## Regenerating Benchmarks (Optional)

Both scripts carry **PEP 723 inline dependency metadata** (`# /// script`), so [`uv`](https://docs.astral.sh/uv/) can execute them in a temporary isolated environment without adding `scikit-learn` to `saes`:

```bash
# Offline pure NumPy/SciPy continuous black-box benchmark (~35s)
uv run scripts/benchmarks/generate_continuous_benchmark.py

# Isolated scikit-learn + OpenML multi-dataset ML CV benchmark (~6 min, requires internet for OpenML)
uv run scripts/benchmarks/generate_ml_benchmark.py
```
