# REST API & Ecosystem Architecture

While `saes` is a standalone, zero-UI scientific Python library at its core, installing the optional `[api]` extra exposes a fully typed **FastAPI** REST server (`saes-api`, default port `:8060`) that powers the **SAES Web/Desktop Studio** (`saes-ui`) and **SAES Conversational AI Assistant** (`saes-ai`).

## Ecosystem Architecture (API-First & Thin Client)

```mermaid
flowchart LR
    PY["Python Scripts &<br/>Jupyter Notebooks"] -->|import saes| CORE["saes Core Engine<br/>NumPy · SciPy · Statsmodels · Pydantic V2"]
    CORE --> REST["Optional FastAPI Server<br/>saes[api] (:8060)"]
    REST -->|Typed JSON / SVG / PDF / LaTeX| UI["saes-ui (Thin Client)<br/>React 18 · TypeScript · Plotly · Tauri v2"]
    REST -->|Python / Agent Tools| AI["saes-ai (:8070)<br/>Conversational Statistical AI Assistant"]
    UI <-->|Streaming Chat + UI Actions| AI
```

Every statistical computation, assumption diagnostic, dataset capability check, and plot/table export lives strictly inside **`saes`** — guaranteeing 100% numerical parity between Python scripts, REST calls, AI tool calls, and the interactive UI.

## Launching the Optional REST Server

```bash
pip install "saes[all]"
saes-api
# Interactive OpenAPI / Swagger UI available at http://127.0.0.1:8060/docs
```

## Complete REST Endpoint Reference

*(Auto-discovered live from `saes.server.app` for `v{{ saes_version }}`.)*

{{ saes_auto_rest_endpoints_table }}

## Example `curl` Request

```bash
# Run Games-Howell post-hoc test on stored dataset
curl "http://127.0.0.1:8060/api/v1/datasets/metaheuristics_benchmark.csv/posthoc?metric=HV&instance=DTLZ2&method=games_howell&alpha=0.05"

# Compute Bayesian Correlated t-test for 10-fold CV (rho = 1/10, so rho/(1-rho) = 1/9)
curl "http://127.0.0.1:8060/api/v1/datasets/ml_classification_cv.csv/bayesian/correlated-ttest?metric=accuracy&algo_a=RandomForest&algo_b=SVM&rope=0.01&rho=0.1"
```

## Public Multi-User Web Production Mode (Opt-In)

By default, `saes-api` runs in single-user mode directly over `SAES_DATASETS_DIR` (ideal for local development, Tauri Desktop, and standard Docker). To host SAES publicly for multiple anonymous users, enable partitioned workspaces via environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `SAES_MULTIUSER_MODE` | `false` | Enables anonymous HMAC-signed `HttpOnly` UUIDv4 session cookies (`saes_session`) and per-session isolation under `<SAES_DATASETS_DIR>/sessions/<uuid4>/` |
| `SAES_SESSION_SECRET` | *(required in multi-user)* | Shared HMAC-SHA256 signing secret (shared with `saes-ai`) |
| `SAES_COOKIE_SECURE` | `false` | Set `true` behind HTTPS |
| `SAES_MAX_UPLOAD_MB` | `20` *(multi-user)* | Streaming upload & payload cap (`413` on overflow) |
| `SAES_MAX_DATASETS_PER_SESSION` | `20` *(multi-user)* | Maximum user datasets stored per session (built-in benchmarks are exposed as shared read-only datasets) |
| `SAES_SESSION_TTL_HOURS` | `24` | Inactivity TTL before background session cleanup |
| `SAES_RATE_LIMIT_RPM` | `0` *(disabled)* | Optional per-IP requests/minute limit (`429` with `Retry-After`) |

For ready-to-run single-origin Nginx Docker Compose (`docker-compose.web.yml`) and Google Cloud Run manifests (`deploy/cloudrun/`), see the [`saes-bundle`](https://github.com/saes-suite/saes-bundle) umbrella repository.
