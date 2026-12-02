# SAES Reproducible Examples & Case Studies

This directory provides deterministic, headless-ready (`MPLBACKEND=Agg`) scripts and an exhaustive 9-section Jupyter walkthrough reproducing the statistical, multi-objective Pareto/EAF, multi-format reporting, and FAIR packaging workflows of `saes` using the bundled datasets (`saes.datasets`) — requiring **no external libraries beyond `saes[viz]`**.

## Quick Verification (One Command)

```bash
chmod +x examples/smoke_test.sh
./examples/smoke_test.sh
```

## Included Artifacts

| File | Domain & Capabilities Demonstrated |
| :--- | :--- |
| `case_study_metaheuristics.py` | **Multi-objective metaheuristics** (`metaheuristics_benchmark.csv` 14,700 rows + `zcat_moo_benchmark.csv` 12,000 rows, `paired=False`): Friedman + Nemenyi CD, Aligned-Ranks, Quade, RM-ANOVA with Greenhouse–Geisser $\varepsilon$, Bayesian Plackett–Luce & Signed-Rank ROPE, effect-size forest, Dolan–Moré profiles, Pareto EAF/KS-EAF plugin, LaTeX tables, vector SVG plots, and FAIR reproducibility pack. |
| `case_study_continuous.py` | **Continuous single-objective black-box optimization** (`continuous_blackbox_benchmark.csv` 5,400 rows, 6 optimizers × 15 shifted 10D functions, `paired=False`): Shapiro/Lilliefors/Anderson/Levene diagnostics, Welch ANOVA + Games–Howell, Kruskal + Dunn/Conover–Iman, Brunner–Munzel, exact Shaffer & Bergmann–Hommel matrix corrections, Bayesian Sign vs Signed-Rank, and quality-vs-runtime Dolan–Moré profiles. |
| `case_study_ml.py` | **Multi-dataset ML cross-validation** (`ml_multidataset_cv.csv` 8,100 rows, 6 real classifiers × 15 real UCI/OpenML/NASA datasets × 30 paired 3×10-fold CV splits, `paired=True`): blocked multi-dataset Friedman/Aligned-Ranks/Quade + Bayesian Plackett–Luce, Nadeau–Bengio Bayesian Correlated $t$-test ($\rho = 1/9$), power & MDES sensitivity audit, Schuirmann TOST equivalence (both equivalent and non-equivalent pairs), Dunnett post-hoc, LaTeX table, and vector SVGs. |
| `saes_walkthrough.ipynb` | **Exhaustive 9-section interactive Jupyter showcase** exercising all bundled datasets, `inspect_csv`/`repair_csv`, assumption checks, all 4 blocked omnibus tests, all 5 post-hoc procedures + Shaffer/Bergmann–Hommel, exact effect-size CIs & forest, all Bayesian models, power/MDES/TOST, Dolan–Moré profiles, all 3 table types & 6 export formats, static & interactive plotters, FAIR packs, registries, and `saes.plugins.pareto`. |
| `smoke_test.sh` | Automated headless verification script running all three domain case studies plus all code cells of `saes_walkthrough.ipynb` and asserting all 19 generated tables, vector plots, notebooks, and SHA-256 manifests. |

> **Dataset Provenance:** The deterministic data-generation scripts used to build the bundled empirical benchmarks are archived separately under [`scripts/benchmarks/`](../scripts/benchmarks/README.md) with PEP 723 inline metadata (not required to run `saes` or any file in `examples/`).
