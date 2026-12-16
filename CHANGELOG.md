# Changelog

All notable changes to the SAES core repository are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [Released]

## [2.6.3] — 2026-12-16 (@rorro6787)

### Changed

- Updated umbrella repository references in `description.md` (Zenodo release description) and `docs/rest-api.md` from `saes-bundle` to `saes-studio`.

## [2.6.2] — 2026-12-15 (@rorro6787)

### Added

- Added jMetal-style dimensional reference front matching (`<instance>.<m>D`, `<instance>_<m>D`, `<instance>-<m>D`, case-insensitive) in `saes.plugins.pareto` (`load_directory`, `load_zip`, `FrontCollection.get_reference()`, and `FrontCollection.filter()`) so files like `DTLZ1.3D.csv` automatically match 3-objective `DTLZ1` without polluting `FrontCollection.instances` with unrelated files from shared `referenceFronts/` directories.
- Added `normalize: bool = True` parameter to `compute_indicators_dataset()`, `FrontCollection.to_indicators_dataset()`, `compute_coverage_and_representatives()`, and the `/to-dataset` and `/coverage` REST endpoints so users can compute either reference-normalized indicators (default, matching jMetal) or raw unnormalized indicators.

### Changed

- Updated default indicator normalization (`normalize=True`) in `saes.plugins.pareto.indicators` and `saes.plugins.pareto.dominance` to normalize approximation fronts using the reference front's ideal/nadir bounds (matching jMetal) instead of pooling all approximation fronts, making each algorithm's indicator values invariant to unrelated outlier algorithms.

## [2.6.1] — 2026-12-11 (@rorro6787)

### Added

- Added optional `rho` (Nadeau & Bengio 2003 correlation correction factor) to `saes.tost()`, `saes.statistics.tost()`, `tost_equivalence_test()`, `TOSTResult`, and the `/tost` REST endpoints for correlated paired cross-validation equivalence testing.
- Added `epsilon` (default `1e-8`) and `reference_optima` parameters to `saes.compute_performance_profiles()` / `saes.profiles()` (and `epsilon` / `max_tau` fields on `PerformanceProfilesResult`) for consistent error-based Dolan–Moré performance ratios.
- Documented bundled benchmark dataset provenance in `README.md`.

### Fixed

- Fixed a discontinuity in Dolan–Moré performance profile ratios (`saes.stats.profiles.compute_performance_profiles`) where instances with `min_val <= 0` received an arbitrary `+1.0` shift while instances with tiny positive minima (`1e-10`) did not; ratios now use a consistent positive floor `epsilon` (and optional known `reference_optima`) without an artificial `+1` jump at zero.
- Fixed hypervolume and IGD+ scale inconsistency in `saes.plugins.pareto.dominance.compute_coverage_and_representatives`, which now normalizes objective values to `[0, 1]^m` with reference point `1.1` identically to `FrontCollection.to_indicators_dataset()`.
- Corrected the `BayesianCorrelatedTTest` and `explorer` documentation of the Nadeau & Bengio correlation parameter `rho`: with posterior variance `(1/n + rho/(1 - rho)) * s^2`, `rho = n_test / (n_train + n_test) = 1/k` (e.g., `1/10` for 10-fold CV, yielding `rho/(1 - rho) = 1/9`).
- Clarified `BayesianPlackettLuceTest` docstring to note that worth parameters are posterior means estimated via Dirichlet-weighted Bayesian bootstrap.

## [2.6.0] — 2026-12-09 (@rorro6787)

### Added

- Added Apache Parquet dataset input support (`saes.io.ParquetReader`, `AnalysisPipeline.load_parquet()`, and automatic CSV/Parquet format detection in `AnalysisPipeline.load()` and `saes.load()` via `.parquet`/`.pq` extension and `b"PAR1"` magic header for `BytesIO` buffers and REST uploads), backed by an optional `parquet` extra (`pyarrow>=15.0.0`, also included in `all` and `dev`).
- Extended `saes.server.storage.DatasetWorkspace` and `/api/v1/datasets` REST endpoints (`upload`, `list`, `get`, `update`, `validate`, `analyze`, `delete`) to store and serve `.parquet`/`.pq` benchmark datasets natively alongside `.csv`.

## [2.5.2] — 2026-12-08 (@rorro6787)

### Fixed

- Applied `bold_mode="all"` tick font weight (`tickfont.weight`) to interactive 2D and 3D Plotly Pareto plots and tick visibility/bolding to static 3D Matplotlib exports in `saes.plugins.pareto.plots`.

## [2.5.1] — 2026-12-05 (@rorro6787)

### Fixed

- Switched `saes.server.cache._file_fingerprint` from `st_mtime_ns` to a BLAKE2b content digest (`(resolved_path, size_bytes, blake2b)`) so same-length file edits within a single Linux/Docker kernel `mtime` tick always invalidate cached entries reliably.

## [2.5.0] — 2026-12-05 (@rorro6787)

### Added

- Added thread-safe, multi-user-safe server-side bounded LRU caching (`saes.server.cache.ServerResultCache`) for parsed datasets and computed REST endpoint results (`/validate`, `/analyze`, `/ranking`, `/tables`, `/explore`, `/profiles`, `/power`, `/posthoc`, `/tost`, `/bayesian/correlated-ttest`, `/effect-sizes`, `/reproducibility`), keyed by `(resolved_path, st_mtime_ns, st_size)` + canonicalized parameters with automatic invalidation on dataset upload, update, and deletion (configurable via `SAES_SERVER_CACHE_ENABLED`, `SAES_SERVER_CACHE_MAX_ENTRIES`, `SAES_SERVER_DATASET_CACHE_MAX_ENTRIES`).

## [2.4.2] — 2026-12-05 (@rorro6787)

### Added

- Added `description.md` at the repository root as the canonical base description consumed by automated Zenodo release publishing.

## [2.4.1] — 2026-12-04 (@rorro6787)

### Changed

- Enabled read-only built-in benchmark datasets (`expose_builtins=True`) by default across all deployment modes (local dev, Tauri Desktop, Docker Compose, and multi-user web), while still allowing `SAES_EXPOSE_BUILTINS=false` override.

## [2.4.0] — 2026-12-04 (@rorro6787)

### Added

- Added unified workspace storage (`saes.server.storage.DatasetWorkspace`), environment-driven server config (`saes.server.config`), and opt-in anonymous multi-user session isolation (`saes.server.sessions`: HMAC-SHA256 signed UUIDv4 `HttpOnly; SameSite=Lax` cookie, shared read-only built-in benchmarks, configurable upload size limit `SAES_MAX_UPLOAD_MB`, per-session dataset quota `SAES_MAX_DATASETS_PER_SESSION`, background TTL session cleanup `SAES_SESSION_TTL_HOURS`, and optional per-IP rate limiting `SAES_RATE_LIMIT_RPM`) while keeping single-user local/Desktop/Docker defaults unchanged.
- Added `Dockerfile` and `.dockerignore` for reproducible containerized builds of `saes`.
- Added unit tests in `tests/unit/test_multiuser_sessions.py` covering session isolation, HMAC tamper rejection, read-only built-ins, anti path-traversal, size/count quotas, TTL cleanup, and IP rate limiting.

### Changed

- Hardened dataset and Pareto routes universally against path traversal (`is_relative_to` + strict filename checks), bounded streaming upload reads, sanitized `Content-Disposition` headers, and switched dataset GET responses to `Cache-Control: private, no-store`.

## [2.3.0] — 2026-12-03 (@rorro6787)

### Added

- Packaged 2 curated, real multi-objective Pareto front collections inside `saes.plugins.pareto.data` — `zdt_biobjective_fronts.csv` (2D `ZDT1`/`ZDT3`, 3 canonical MOEAs × 15 runs + exact 200-point analytical reference fronts) and `dtlz_triobjective_fronts.csv` (3D `DTLZ2`/`DTLZ7`, 3 canonical MOEAs × 12 runs + exact analytical 3D reference fronts) — generated via the deterministic offline provenance script `scripts/benchmarks/generate_pareto_benchmarks.py`.
- Exposed bundled Pareto collection discovery and loading APIs in `saes.plugins.pareto` (`list_bundled_collections`, `describe_bundled_collections`, `bundled_collection_path`, `load_bundled_collection`, `load_zdt_fronts`, `load_dtlz_fronts`) and typed FastAPI endpoints `GET /api/v1/plugins/pareto/bundled` and `POST /api/v1/plugins/pareto/collections/bundled`.

### Changed

- Updated `CITATION.cff` to point to the permanent Zenodo Concept DOI (`10.5281/zenodo.15683419`) so automated releases never retain a stale version-specific DOI.
- Updated MkDocs documentation (`docs/user-guide/pareto-plugin.md`, `docs/extensibility.md`, `docs/api-reference.md`, `docs/getting-started/quickstart.md`) to document the bundled 2D ZDT and 3D DTLZ Pareto front collections and REST endpoints.

## [2.2.0] — 2026-12-02 (@rorro6787)

### Added

- Packaged 9 curated benchmark datasets directly inside `saes.data` — including 3 large multi-domain benchmarks (`zcat_moo_benchmark.csv` [12,000 rows, 5 MOEAs × 20 ZCAT problems], `ml_multidataset_cv.csv` [8,100 rows, 6 real `scikit-learn` classifiers × 15 real UCI/OpenML/NASA datasets × 30 paired 3×10-fold CV splits], and `continuous_blackbox_benchmark.csv` [5,400 rows, 6 derivative-free optimizers × 15 shifted 10D functions]) alongside `metaheuristics_benchmark.csv` (14,700 rows), `moo_pareto_indicators.csv` (960 rows), `ml_classification_cv.csv` (480 rows), `continuous_optimization_fitness.csv`, `continuous_optimization_scores.csv`, and `continuous_optimization_low_scale.csv` — while keeping `/datasets/` gitignored for runtime user storage; exposed programmatically through `saes.datasets` (`list_datasets`, `describe_datasets`, `load_dataset`, `dataset_path`, `load_metaheuristics`, `load_zcat_benchmark`, `load_ml_multidataset`, `load_continuous_blackbox`, `load_moo_indicators`, `load_ml_benchmark`, `load_continuous_optimization`, `load_optimization_scores`, `load_optimization_low_scale`) and `GET /api/v1/datasets/bundled`.
- Added programmatic CSV inspection and repair APIs (`saes.inspect_csv`, `saes.repair_csv`, `CSVRowIssue`, `CSVInspectionResult`, `CSVRepairResult`) backed by `DatasetValidator` rules, exposed via `POST /api/v1/datasets/inspect` and `POST /api/v1/datasets/repair`.
- Added deterministic, headless-ready (`MPLBACKEND=Agg`) multi-domain reproducibility artifacts under `examples/` (`case_study_metaheuristics.py`, `case_study_continuous.py`, `case_study_ml.py`, an exhaustive 9-section `saes_walkthrough.ipynb`, `smoke_test.sh`, and `README.md`) plus PEP 723 dataset provenance scripts under `scripts/benchmarks/`, verified by automated integration tests.

### Changed

- Updated `README.md`, Quickstart, Tutorials, User Guides, and API Reference to load bundled datasets via `saes.datasets` so all code snippets execute out of the box after `pip install saes`.
- Removed stale MCP server references from `docs/rest-api.md`.
- Completed `CITATION.cff` with version, release date, author affiliations, and PyPI artifact URL, wired `scripts/release_stamp.js` to bump `CITATION.cff` automatically on release, and updated PyPI development status classifier in `pyproject.toml` to `5 - Production/Stable`.
- Added Zenodo Version DOI (`10.5281/zenodo.24781015`), Concept DOI (`10.5281/zenodo.15683419`), and author ORCIDs to `CITATION.cff` (synced to `2.2.0`), added the Zenodo DOI badge to `README.md`, and updated the BibTeX citation block in `docs/index.md`.

### Fixed

- Clamped asymmetric error-bar deltas (`max(0.0, ...)`) in `PlackettLucePlotGenerator` (`plot` and `plot_interactive`) so strongly concentrated discrete posterior rank distributions (where the 95% quantile credible interval collapses while the mean expected rank differs slightly) never raise a negative-`xerr` `ValueError` in Matplotlib.
- Split GitHub Pages publishing in `.github/workflows/release.yml` into separate `build-docs` and `deploy-docs` jobs to eliminate the same-job artifact indexing race condition (`Found 0 artifact(s)` in `actions/deploy-pages@v4`), and staged `CITATION.cff` during automated release commits.

## [2.1.1] — 2026-11-27 (@rorro6787)

### Security

- Upgraded locked dependencies in `uv.lock` to remediate Dependabot advisories across `pillow` (`12.3.0` → `13.0.0`), `pymdown-extensions` (`10.21.2` → `12.3` / `13.0`), `mkdocs-material` (`9.7.6` → `9.8.2`), and `certifi` (`2026.7.22` → `2026.11.20`), along with `mkdocstrings` (`1.0.4` → `1.0.8`) and `mkdocstrings-python` (`2.0.3` → `2.0.11`) for `pymdown-extensions` 13 compatibility.
- Tightened minimum version constraints in `pyproject.toml` for `pydantic` (`>=2.4.0`), `python-multipart` (`>=0.0.31`), `mkdocs-material` (`>=9.7.7`), `mkdocstrings[python]` (`>=1.0.8`), and `pytest` (`>=9.0.3`) to exclude known vulnerable or incompatible releases.

## [2.1.0] — 2026-11-27 (@rorro6787)

### Added

- PEP-standard Python plugin discovery and domain extension architecture (`saes.plugins`, exported as `saes.PluginManifest`, `saes.SAESPlugin`, `saes.PluginRegistry`, and `saes.plugins`): automatically discovers built-in and external packages via `importlib.metadata.entry_points` across four groups (`saes.tests`, `saes.renderers`, `saes.plotters`, `saes.plugins`) with graceful fault isolation.
- Built-in reference domain plugin **`saes.plugins.pareto`** (`ParetoPlugin`, registered via `[project.entry-points."saes.plugins"]`):
  - Multi-objective Pareto front domain models (`ParetoFront`, `FrontCollection`), vectorized non-dominated filtering, set coverage matrix $C(A, B)$, and representative run selection (best / median / worst / accumulated front).
  - Exact 2D Empirical Attainment Functions (EAF), attainment surfaces (0%, 25%, 50%, 75%, 100%), pairwise $\Delta\text{EAF}(z)$ spatial advantage surfaces, and deterministic KS-EAF Monte Carlo permutation hypothesis tests.
  - Multi-objective quality indicators (`HV` exact 2D & 3D, `IGD`, `IGD+`, `GD`, `EPS`, `Spacing`) with direct bridge `FrontCollection.to_indicators_dataset() -> saes.Dataset`.
  - Flexible I/O (tidy CSV, `.pf` reference fronts, jMetal/PlatEMO `FUN.*.tsv` trees, ZIP archives, built-in ZDT1–3 & DTLZ2 demo suite), 7 dual Matplotlib/Plotly visualization modes (`attainment`, `runs`, `representative`, `eaf-diff`, `small-multiples`, `3d`, `pcp`) with full publication styling parity (`title`, `title_mode`, `legend_placement`, `font_size`, `font_family`, `label_mode`, `bold_mode`, `show_grid`, `dark_theme`, `width_px`, `height_px`), reference-only plotting (`algorithms=[]`, `show_reference=True`), non-overlapping legends & colorbars, and FastAPI routes auto-mounted under `/api/v1/plugins/pareto`.
- Lazy entry-point discovery integrated into `TestRegistry`, `TableRendererRegistry`, and `PlotterRegistry`.
- REST plugin discovery endpoint `GET /api/v1/plugins` (`PluginRegistryResponse`) and automatic mounting of plugin-provided FastAPI `APIRouter` instances under `/api/v1/plugins/<plugin_id>` in `saes.server.app.create_app()`.
- Expanded `docs/extensibility.md` and added dedicated GitHub Pages guide `docs/user-guide/pareto-plugin.md` covering multi-file, tidy CSV, `.pf`, and jMetal ZIP input formats, exact EAF/KS-EAF methodology, and REST endpoints (including `POST /api/v1/plugins/pareto/collections/create-multi`).

## [2.0.0] — 2026-11-24 (@rorro6787)

### Added


- Updated `.github/workflows/release.yml` to authenticate release stamp pushes and GitHub Releases via the `saes-release-bot` GitHub App (`actions/create-github-app-token@v1`) so protected `main` rulesets remain enforced.
- Exact confidence intervals on all parametric and non-parametric effect sizes (`saes.stats.effect_sizes`): noncentral-$t$ CIs for Cohen's $d$ / Hedges' $g$ (`cohens_d_ci`), noncentral-$F$ CIs for ANOVA $\eta^2$ (`eta_squared_ci`), Brunner–Munzel logit-transformed CIs for Vargha–Delaney $A_{12}$ and Cliff's $\delta$ (`vargha_delaney_a12_ci`, `cliffs_delta_ci`), and percentile bootstrap CIs for Kruskal–Wallis $\varepsilon^2$ (`epsilon_squared_ci`), automatically populated on every `StatisticalResult.effect_size`.
- Comprehensive multiple-comparison adjustments and post-hoc test suite (`saes.stats.posthoc`): extended `adjust_pvalues` to 11 procedures (`holm`, `bonferroni`, `hochberg`, `hommel`, `finner`, `holland`, `rom`, `li`, `fdr_bh`, `fdr_by`, `none`), added Shaffer's static (`adjust_pvalues_shaffer`) and exact Bergmann–Hommel exhaustive (`adjust_pvalues_bergmann_hommel`) matrix procedures, plus `tukey_hsd`, `games_howell`, `dunnett`, `dunn`, `conover_iman`, and `BrunnerMunzelTest` (`saes.statistics.brunner_munzel`).
- Blocked multi-instance omnibus tests (`saes.stats.ranking`): `FriedmanAlignedRanksTest` (`saes.statistics.friedman_aligned_ranks`), `QuadeTest` (`saes.statistics.quade`), and `RepeatedMeasuresANOVA` with Greenhouse–Geisser sphericity $\varepsilon$ (`saes.statistics.rm_anova`).
- Exact Bayesian testing suite (`saes.stats.bayesian`): `BayesianCorrelatedTTest` (Nadeau & Bengio 2003; Benavoli et al. 2017) via `saes.statistics.bayesian_correlated_ttest` and `BayesianPlackettLuceTest` (Calvo et al. 2018) via `saes.statistics.bayesian_plackett_luce`.
- Sensitivity analysis (`compute_minimum_detectable_effect` / `saes.statistics.minimum_detectable_effect`, `PowerAnalysisResult.sensitivity_audit`) and Two One-Sided Tests for statistical equivalence (`saes.tost` / `saes.statistics.tost` / `TOSTResult`, Schuirmann 1987; Lakens 2017).
- Normality assumption checkers `LillieforsChecker` (`saes.statistics.lilliefors`) and `AndersonDarlingChecker` (`saes.statistics.anderson`).
- Extensible plugin registries `TestRegistry` (`saes.stats.registry`) and `TableRenderer` / `TableRendererRegistry` (`saes.reports.renderers`), plus `.summary()` and `.to_dataframe()` convenience methods across primary Pydantic V2 result models.
- Standardized effect-size forest computation (`saes.statistics.effect_size_forest`, `EffectSizeComparisonItem`, `EffectSizeForestResult`) and two new registered publication plotters (`plackett-luce` and `effect-size-forest`, 10 total plotters in `PlotterRegistry`), plus exact analytical posterior density curves (`curve_x`, `curve_y`) on `BayesianCorrelatedTResult`.
- Dataset-aware design capability diagnostics (`can_run_cell_tests`, `can_run_blocked_omnibus`, Anderson–Darling $A^2$ metrics on `DistributionProfile`, and UI routing metadata `target_tab` / `target_mode` on `TestRecommendation`) in `DataExplorerEngine`.
- Typed FastAPI REST endpoints (stateless CSV and stored dataset routes) for full UI parity: `/posthoc`, `/tost`, `/bayesian/correlated-ttest`, `/effect-sizes`, plus expanded `RankingAnalysisResponse` (`bayesian_plackett_luce`, `friedman_aligned`, `quade`, `rm_anova`) and explicit `paired`, `rope`, `prior_strength`, and `posthoc_correction` query/form parameters across existing routes.
- Professional Material for MkDocs GitHub Pages documentation site (`mkdocs.yml`, custom CSS/MathJax 3/Mermaid, `mkdocstrings[python]` auto-API reference, live MkDocs build hooks in `docs/hooks.py` auto-syncing `version.txt`, `CHANGELOG.md`, `pyproject.toml` extras, `PlotterRegistry`, and FastAPI OpenAPI routes, 6 generated vector SVG benchmark figures, `[docs]` optional extra pinned to `mkdocs>=1.6.0,<2.0.0`, `make docs` / `make docs-serve` / `make docs-preview`, PR validation in `.github/workflows/docs.yml`, and automated post-release GitHub Pages deployment in `.github/workflows/release.yml`).
- Full PEP 621 PyPI metadata (`license`, `authors`, `keywords`, `classifiers`, `[project.urls]`) in `pyproject.toml`, `CITATION.cff` software citation metadata (with dynamic BibTeX section in docs), `statsmodels_version` tracking in `EnvironmentManifest`, and multi-version Python 3.11 / 3.12 / 3.13 GitHub Actions test matrix.

### Fixed

- Suppressed SciPy `brunnermunzel` complete-separation `RuntimeWarning` in `saes.stats.effect_sizes` and `saes.stats.posthoc` by gracefully falling back to the normal-approximation distribution before exact boundary clamping.
- Fixed `TestDecisionEngine.select_test()` to gate parametric vs. non-parametric tests on Shapiro–Wilk normality (checking paired differences for paired 2-group comparisons) and stopped silently inferring statistical pairing from matching `run_id` indices (explicit `paired: bool = False` default across `analyze`, `generate_table`, `profiles`, and `power`).
- Fixed `FriedmanNemenyiTest` to compute the exact tie-corrected Friedman $\chi^2_F$ statistic (matching `scipy.stats.friedmanchisquare` and R `friedman.test`) and aggregate multi-metric `all-metrics` scores within each instance so `n_blocks == n_instances` without inflating block sample sizes.
- Fixed `BayesianRankingTest` to follow exact Benavoli et al. (2017) Dirichlet Process posterior weights (removing the artificial $N=12$ effective sample cap and 3 pseudo-observations, adding exact optional absolute `rope` in metric units and `prior_strength`, and computing coherent multi-algorithm $P(\text{best})$ via Plackett–Luce).
- Replaced invalid uncalibrated `scipy.stats.kstest` normality check on standardized samples in `DataExplorerEngine` with the Lilliefors-corrected test (`statsmodels.stats.diagnostic.lilliefors`).
- Replaced invalid unblocked One-Way ANOVA / Welch ANOVA / Kruskal–Wallis computation over multi-instance means in `StatisticalTableGenerator` (returning `None` for multi-instance scope while exposing blocked Friedman, Aligned Friedman, and Quade statistics) and replaced parametric normal approximations in `_fast_bayesian_*` with exact DP Signed-Rank and Plackett–Luce calculations.
- Fixed `compute_post_hoc_power_audit` pairing inference (`paired=(n1 == n2)`) and pooled-SD vs. Welch inconsistency, and added per-instance multiplicity adjustment and non-parametric $A_{12}$/median win direction in `compute_performance_profiles`.
- Removed duplicated Section 6 cell in generated Jupyter notebooks (`saes.reports.reproducibility`) and replaced deprecated `seaborn.boxplot` call in `BoxplotGenerator` with native Matplotlib `ax.boxplot(..., orientation="vertical")` to eliminate Matplotlib 3.11 deprecation warnings.

### Changed

- **Breaking (v2.0.0 Consolidation)**: Consolidated the PEP 8 Python package and PyPI distribution from `saesV2` into canonical **`saes`** (`pip install saes`, `import saes`), succeeding SAES `1.5.0` on PyPI and removing Ruff `N999` suppression. Legacy SAES v1 users should pin `pip install "SAES<2"`.
- Modularized `saes.stats.tables` by extracting LaTeX, Markdown, CSV, HTML, DOCX, and PDF presentation renderers into `saes.reports.renderers` (fully re-exported for backward compatibility) with clean `ConfigurationError` handling when `[viz]` is not installed.
- Removed unused `tabulate` dependency from `pyproject.toml`.

## [0.3.1] — 2026-11-20 (@rorro6787)

### Changed

- Decoupled `saesV2.server.app` from `saes_ai` by removing optional runtime mounting of `saes_ai.server.routes` on `:8060`.
- Removed legacy `saes` module alias from `saesV2/__init__.py` and `ValidationIssueSchema` alias from `saesV2/server/schemas.py`.

### Fixed

- Use absolute `raw.githubusercontent.com` URL for the SAES logo in `README.md` so it renders properly on PyPI.

## [0.3.0] — 2026-11-19 (@rorro6787)

### Fixed

- Added `cells_count` property to `AnalysisReport` (`saesV2.app.pipeline`) so generated reproducibility scripts and notebooks can access `analysis.cells_count` without raising `AttributeError`.
- Resolved `__version__` dynamically from package metadata (`importlib.metadata`) with `version.txt` fallback and replaced hardcoded `"0.1.0"` versions in `saesV2.server` and `saesV2.reports.reproducibility`.
- Updated `README.md` (added SAES logo, fixed `saesV2` package/module names and removed obsolete `saes.chat` references) and `Makefile` help text.

## [0.2.0] — 2026-11-18 (@rorro6787)

### Added

- Initial release of SAES core statistics suite.
- One-way ANOVA and Welch's ANOVA tests.
- Two-sample independent, Welch's, and paired t-tests.
- Normality checking via Shapiro-Wilk test.
- Variance homogeneity checking via Levene's test.
- Automatic statistical test selection decision engine.
- Effect size calculations (Cohen's d, Eta-squared).
- High-level orchestration pipeline.
- `saesV2.export_plot(...)` programmatic Python API to export any registered statistical plot or diagram (`boxplot`, `violin`, `critical-distance`, `bayesian-rank`, `barplot`, `lineplot`, `ecdf`, `scatter`) as PNG (300 DPI), SVG, or PDF bytes.
- REST API plot export endpoints `POST /api/v1/plots/export` and `POST /api/v1/datasets/{filename}/plots/export` returning downloadable PNG, SVG, or PDF figures.
- Dolan-Moré (2002) performance profiles and meta-benchmarking engine (`saes.stats.profiles.compute_performance_profiles`, `saes.profiles`) computing solver efficiency $\rho(1)$, robustness $\lim \rho(\tau)$, $\tau$ curves, and global pairwise Win/Tie/Loss (W/T/L) and Copeland score ranking matrices across multi-problem benchmark suites.
- Statistical power and experimental design planning engine (`saes.stats.power.analyze_statistical_power`, `calculate_statistical_power`, `estimate_required_sample_size`, `generate_power_curves`, `saes.power`) implementing exact two-sample power via non-central Student $t$ distribution (`scipy.stats.nct`), Hodges-Lehmann non-parametric sample size bounds, and post-hoc power audits to prevent Type II errors in stochastic algorithm evaluation.
- FAIR science reproducibility pack generator (`saes.reports.reproducibility.generate_reproducibility_artifacts`, `saes.reproducibility`) creating standalone executable Python scripts (`reproduce.py` with `import saes`), Jupyter Notebooks (`.ipynb` nbformat 4), and environment SHA-256 integrity manifests.
- REST API endpoints for specialized scientific capabilities: `POST /api/v1/profiles`, `POST /api/v1/power`, `POST /api/v1/reproducibility`, and dataset-scoped counterparts `/api/v1/datasets/{filename}/profiles`, `/api/v1/datasets/{filename}/power`, `/api/v1/datasets/{filename}/reproducibility`.
- Publication-grade PDF styling & presentation customization in `_build_pdf_bytes`, `export_statistical_table`, and `saes.export_table` with support for custom title, custom caption, 5 distinct publication color themes (`slate`, `academic_bw`, `emerald`, `navy`, `crimson`), orientation (`landscape` vs `portrait`), font density scaling (`compact` 7pt, `standard` 8.5pt, `large` 10pt), best performer winner highlighting, zebra striping, and border rule styles (`full`, `horizontal` booktabs, `minimal`).
- REST API support for PDF table presentation options across `POST /api/v1/tables/export`, `GET /api/v1/datasets/{filename}/tables/export`, and `POST /api/v1/datasets/{filename}/tables/export`.
- Standalone LaTeX document generation (`latex_document_mode`: `standalone` vs `snippet`) with complete LaTeX document preambles and postambles (`\documentclass`, `\usepackage[table]{xcolor}`, `booktabs`, `amsmath`, `\begin{document}`, `\maketitle`) allowing immediate out-of-the-box compilation in Overleaf or TeXShop.
- Configurable LaTeX number notation modes (`latex_notation`: `scientific` `$2.55\text{e-}02_{...}$`, `siunitx` `\SI{2.55e-2}{...}`, and `standard` `$0.0255 \pm 0.0033$`) with cell shading (`\cellcolor{gray95}` for best, `\cellcolor{gray25}` for second best), adaptive `\tabcolsep` column spacing, and vertical grid borders matching standard scientific benchmark styles.
- Non-parametric hypothesis tests (`WilcoxonSignedRankTest`, `MannWhitneyUTest`, `KruskalWallisTest`), non-parametric effect sizes (`compute_vargha_delaney_a12`, `compute_cliffs_delta`, Epsilon-squared), and multiple-testing p-value corrections (`adjust_pvalues`: Holm-Bonferroni, Bonferroni-Dunn, Hochberg, Benjamini-Hochberg FDR) in `saes.stats.nonparametric` and `saes.statistics.*`.
- Scientific benchmark table generation (`StatisticalTableGenerator`, `saes.generate_table`, `saes.statistics.table`) and multi-format table exporter (`export_statistical_table`, `saes.export_table`) supporting Instance × Algorithm (+ / ≈ / −) benchmark tables, 1vs1 pairwise comparison matrices with per-instance statistical confidence symbol sequences (`+ / = / -`, `instance_symbols`, standalone LaTeX `1vs1 Table` with `\texttt{...}` and ordered instance caption), Friedman/ANOVA post-hoc control tables, and exports in PDF, Word (`.docx`), LaTeX, CSV, Markdown, and HTML.
- Dataset observation explorer, multi-metric side-by-side pivot reveal, distribution/normality profiler (Shapiro-Wilk, D'Agostino-Pearson $K^2$, Kolmogorov-Smirnov, Levene, Bartlett, IQR outliers), context-aware statistical test recommendation engine (`DataExplorerEngine`, `saes.explore`, `saes.statistics.explore`), and multi-format observation table exporter (`export_exploration_table`, `saes.export_exploration`).
- REST API endpoints `POST /api/v1/tables`, `POST /api/v1/tables/export`, `POST /api/v1/explore`, `POST /api/v1/explore/export`, and HTTP-cacheable dataset-scoped `GET`/`POST` counterparts `/api/v1/datasets/{filename}/tables`, `/api/v1/datasets/{filename}/tables/export`, `/api/v1/datasets/{filename}/explore`, and `/api/v1/datasets/{filename}/explore/export`.
- Non-parametric Friedman rank test with Iman-Davenport F and Nemenyi post-hoc Critical Distance (`FriedmanNemenyiTest`, `saes.statistics.friedman_nemenyi`), plus Bayesian Sign and Signed-Rank Simplex ROPE & posterior ranking tests (`BayesianRankingTest`, `saes.statistics.bayesian_ranking`, `bayesian_sign`, `bayesian_signed_rank`) with multi-metric (`all-metrics`) support.
- Publication-grade `CriticalDistancePlotGenerator` (`critical-distance`) and `BayesianRankPlotGenerator` (`bayesian-rank`, `bayesian-sign`, `bayesian-signed-rank`) supporting Matplotlib (`plot`) and Plotly (`plot_interactive`), registered in `PlotterRegistry` and exposed via `saes.plot(...)`.
- Scientific paper aspect ratio presets (`PAPER_FORMAT_PRESETS`: `single-col`, `golden`, `double-col`, `square`, `compact`) and palettes (`academic`, `nature`, `viridis`, `colorblind`, `set2`) in `saes.visualization.utils`.
- REST API endpoints `POST /api/v1/ranking` and `POST /api/v1/datasets/{filename}/ranking`, plus `interpretation` and `group_summaries` in `/api/v1/analyze` responses.
- PEP 561 `py.typed` marker, core `pydantic>=2.0.0` dependency, and lazy loading for `PlotterRegistry`.

### Fixed

- Fixed LaTeX table compilation errors in `render_latex_table` and `export_flat_table` where unescaped Unicode characters (`±`, `α`, `−`, `≈`, `—`, `²`) in benchmark table captions, cells, and headers caused fatal `pdflatex` compilation errors (`Unicode character not set up for use with LaTeX`). Added automated conversion of mathematical symbols to standard LaTeX math commands and `\footnotesize` scaling for publication compliance.

### Changed

- Decoupled and extracted `chat`, `mcp`, and `plugins` into the dedicated `saes-ai` package.
- `saes.server.app` now dynamically mounts `saes_ai.server.routes` when `saes-ai` is installed without internal legacy fallbacks.
- Cleaned core dependencies by removing `chat` extra and delegating AI tooling to `[ai]` optional extra (`saes-ai`).

## [1.5.0] — 2025-11-21 (@rorro6787)

### Added

- **Reproducibility support**: Added `seed` parameter to Bayesian statistical tests (`bayesian_sign_test`, `bayesian_signed_rank_test`) for deterministic results.
- **Reproducibility support**: Added `seed` parameter to `HistoPlot` class for consistent jitter in histogram generation.
- **Multi-platform CI**: Comprehensive GitHub Actions workflow testing on Windows, Linux (Ubuntu), and macOS.
- **Smoke tests**: Added automated smoke tests for CLI and API functionality across all platforms.
- **Environment files**: Added `requirements.txt`, `requirements-dev.txt`, and `environment.yml` for broader compatibility.
- **Headless mode documentation**: Complete documentation and examples for running SAES without display (CI/CD, servers).
- **Headless mode examples**: Python and shell script examples for automated workflows (`examples/headless_mode_example.py`, `examples/headless_cli_example.sh`, `examples/headless_cli_example.bat`).
- **New test suite**: Added `test_bayesian_seed.py` specifically for verifying seed reproducibility.
- **Documentation**: New reproducibility documentation page (`docs/usage/reproducibility.rst`) with best practices.

### Changed

- Updated `test_bayesian.py` to demonstrate both seed parameter usage and backward compatibility.
- Enhanced `README.md` with sections on reproducibility and headless mode.
- Improved documentation structure to include reproducibility guidance.

### Fixed

- Ensured all random operations can be made deterministic for reproducible research.

## [1.4.0] — 2025-11-15 (@rorro6787)

### Added

- Comprehensive test suite for Bayesian statistical tests (`bayesian_sign_test`, `bayesian_signed_rank_test`).
- Code of Conduct based on Contributor Covenant v2.1.
- `.editorconfig` file for consistent code style across editors.
- `.pre-commit-config.yaml` for automated code quality checks (`black`, `flake8`, `isort`).

### Changed

- **BREAKING**: Renamed plot modules to lowercase for Python naming consistency:
  - `SAES.plots.CDplot` → `SAES.plots.cdplot`
  - `SAES.plots.HistoPlot` → `SAES.plots.histoplot`
  - `SAES.plots.Pplot` → `SAES.plots.pplot`
- Migrated from `pip`/`venv` to `uv` for faster, more reliable dependency management.
- Reorganized dependencies in `pyproject.toml` into logical groups:
  - Runtime dependencies (core functionality)
  - `[test]`: Testing dependencies
  - `[dev]`: Development tools (`black`, `flake8`, `mypy`, `isort`, `pre-commit`)
  - `[docs]`: Documentation generation (Sphinx)
  - `[html]`: HTML notebook generation (`papermill`, `nbconvert`)
- Expanded `CONTRIBUTING.md` with detailed setup instructions using `uv`.
- Updated `README.md` with `uv` installation instructions.
- Improved documentation in `docs/conf.py` to dynamically read version from `version.txt`.
- Updated GitHub Actions workflows to use `uv` for dependency installation.
- Updated all notebooks to use new lowercase plot module names.

### Fixed

- Corrected `'frtom'` typo to `'from'` in all plot module docstrings (23 instances across 5 files).
- Removed debug code (`if __name__ == "__main__"` block) from `HistoPlot.py`.
- Fixed `pyproject.toml` structure (moved `requires-python` to correct location).
- Restored corrupted `boxplot.py` and `violin.py` files.

### Documentation

- Populated `CHANGELOG.md` with complete version history from v0.5.1 to v1.3.6.
- Replaced generic TODO comment in `apv_procedures.py` with comprehensive module docstring.
- Added detailed examples and usage instructions throughout documentation.

## [1.3.6] — 2025-03-18 (@rorro6787)

### Added

- Added `HistoPlot` visualization.
- Added Violin Plot visualization.

## [1.3.5] — 2025-03-13 (@rorro6787)

### Added

- Added ML notebook example.
- Added Friedman Aligned Ranks, Quade, ANOVA, and T-Test statistical tests.
- Added Friedman p-values, ANOVA, T-Test, and T-Test pivot tables.

### Changed

- Use of mean/median as estimator of best and second-best performing algorithm in LaTeX tables.

## [1.3.4] — 2025-03-06 (@rorro6787)

### Added

- Added scientific article references to all implementations.
- Bayesian posterior graphs now include a frequency bar for better visualization.

### Fixed

- Fixed dependencies compatibility with Google Colab.

## [1.3.2] — 2025-03-06 (@rorro6787)

### Added

- Added flexibility in the size of the Bayesian posterior graph.
- Added option to choose the pivot algorithm manually in the Wilcoxon pivot table.

### Security

- Fixed dependency vulnerability issues.

## [1.3.1] — 2025-03-05 (@rorro6787)

### Fixed

- Fixed problem in the `Pplot` generator that released incoherent results when comparing `alg1-alg2` vs. `alg2-alg1`.

## [1.3.0] — 2025-03-05 (@rorro6787)

### Added

- Added a new type of plot: the Bayesian Posterior Plot (`Pplot`).

## [1.2.0] — 2025-03-04 (@rorro6787)

### Added

- Added an HTML module for easy and intuitive HTML report generation.
- Added unit tests for all modules of the `SAES` library.

### Documentation

- Updated `README.md` and documentation with the HTML module.

## [1.1.0] — 2025-02-26 (@rorro6787)

### Added

- Added a multi-objective module for Pareto front plots in 2D, 3D, and parallel coordinates graphs for higher dimensions.
- Added extra notebooks with multi-objective optimization examples.

### Changed

- Changed structure of LaTeX tables, boxplot, and `cdplot` to object-oriented.
- Updated command-line interface.
- Updated documentation for multi-objective setup.
- Changed structure of unit tests (WIP).

## [1.0.3] — 2025-02-07 (@rorro6787)

### Fixed

- Fixed bug where datasets that were not diverse enough threw an exception.

## [1.0.2] — 2025-02-06 (@rorro6787)

### Fixed

- Fixed bug where the Friedman dataframe did not include the Friedman results column.

## [1.0.1] — 2025-02-06 (@rorro6787)

### Added

- Added tutorial in `multiobjective_optimization.ipynb` to download HTML without code.
- Added extra dependencies.

### Documentation

- Updated information in `README.md`.

## [1.0.0] — 2025-02-05 (@rorro6787)

### Added

- Added possibility to generate LaTeX tables in vertical orientation.

### Changed

- Updated documentation to showcase command-line features.
- Changed notebooks structure.

### Fixed

- Fixed various bugs.

## [0.6.0] — 2025-02-03 (@rorro6787)

### Added

- Added command-line executables.
- Added IQR tables to the median tables.
- Added exponential number format in tables.
- Added SAES tutorial and usage template to the notebooks structure.

### Changed

- Updated `README.md` and SAES documentation.

### Fixed

- Fixed CD plot bug where all CD plots were identical.
- Fixed various bugs.

## [0.5.1] — 2025-01-21 (@rorro6787)

### Added

- **Seamless CSV data processing**: Import and preprocess experiment results effortlessly, handling datasets of varying sizes.
- **Statistical analysis**:
  - Parametric tests: Normality test.
  - Non-parametric tests: Friedman test, Wilcoxon signed-rank test.
  - Post-hoc analysis: Nemenyi test (critical distance).
- **Report generation**: Automated LaTeX reports with Median table, Median table with Friedman test, Median table with Wilcoxon pairwise test (pivot-based), and Pairwise Wilcoxon test table (1-to-1 comparison).
- **Visualization**: Boxplot graphs for algorithm comparison and Critical Distance plots for statistical significance.
