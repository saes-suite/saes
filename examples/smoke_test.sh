#!/usr/bin/env bash
# Headless end-to-end reproducibility smoke test for SAES case studies & walkthrough notebook.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/saes-smoke-XXXXXX")"
trap 'rm -rf "${OUT_DIR}"' EXIT

export MPLBACKEND=Agg
export MPLCONFIGDIR="${OUT_DIR}/mplcache"
mkdir -p "${MPLCONFIGDIR}"

if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  RUNNER=("${REPO_ROOT}/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
  RUNNER=(uv run --no-sync --project "${REPO_ROOT}" python)
else
  RUNNER=(python3)
fi

echo "==> Running metaheuristics, ZCAT & Pareto/EAF case study..."
"${RUNNER[@]}" "${SCRIPT_DIR}/case_study_metaheuristics.py" --output-dir "${OUT_DIR}/metaheuristics"

echo "==> Running continuous black-box optimization case study..."
"${RUNNER[@]}" "${SCRIPT_DIR}/case_study_continuous.py" --output-dir "${OUT_DIR}/continuous"

echo "==> Running multi-dataset ML cross-validation & TOST case study..."
"${RUNNER[@]}" "${SCRIPT_DIR}/case_study_ml.py" --output-dir "${OUT_DIR}/ml"

echo "==> Executing 9-section Jupyter walkthrough notebook..."
"${RUNNER[@]}" -c '
import json, pathlib, sys
nb_path = pathlib.Path(sys.argv[1])
nb = json.loads(nb_path.read_text(encoding="utf-8"))
ns = {}
code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
assert len(code_cells) >= 9, f"Expected >= 9 code cells, got {len(code_cells)}"
for idx, cell in enumerate(code_cells, 1):
    exec(compile("".join(cell["source"]), f"{nb_path}#cell-{idx}", "exec"), ns)
print(f"Executed all {len(code_cells)} notebook code cells cleanly.")
' "${SCRIPT_DIR}/saes_walkthrough.ipynb"

echo "==> Verifying generated artifacts..."
EXPECTED_FILES=(
  "metaheuristics/summary.json"
  "metaheuristics/table_hv.tex"
  "metaheuristics/critical_distance_hv.svg"
  "metaheuristics/plackett_luce_hv.svg"
  "metaheuristics/effect_size_forest_dtlz2.svg"
  "metaheuristics/zcat_critical_distance_hv.svg"
  "metaheuristics/pareto_eaf_diff_zdt1.svg"
  "metaheuristics/repro_script.py"
  "metaheuristics/repro_notebook.ipynb"
  "metaheuristics/environment_manifest.json"
  "continuous/summary.json"
  "continuous/pairwise_continuous.tex"
  "continuous/omnibus_continuous.md"
  "continuous/continuous_cd_fitness.svg"
  "continuous/continuous_boxplot_rastrigin.svg"
  "ml/summary.json"
  "ml/table_ml_accuracy.tex"
  "ml/ml_cd_accuracy.svg"
  "ml/ml_plackett_luce_accuracy.svg"
)

for rel in "${EXPECTED_FILES[@]}"; do
  full="${OUT_DIR}/${rel}"
  if [ ! -s "${full}" ]; then
    echo "FAIL: Missing or empty artifact: ${rel}" >&2
    exit 1
  fi
done

echo "✅ SAES headless reproducibility smoke test passed (${#EXPECTED_FILES[@]} artifacts + 9-section notebook verified)."
