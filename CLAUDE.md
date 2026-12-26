# CLAUDE.md

Guidance for Claude (Claude Code in VS Code, or any other Claude session) working in this repository.

## What this project is

A personal MLOps portfolio project: an end-to-end house price prediction service for
England & Wales, built on HM Land Registry Price Paid Data (free, Open Government Licence,
updated monthly). It starts with one area to keep the data small: an East London cluster
(Newham, Tower Hamlets, Waltham Forest, Redbridge, Barking & Dagenham), defined in
`src/house_price/config.py`. In the data, London boroughs are the `district` field and the
`county` is `GREATER LONDON`.

The goal is to learn MLOps properly and show production ML skills for graduate
MLOps / ML Engineer roles in the UK. **The ML stays simple on purpose; the focus is the
production pipeline around the model.**

The full plan, with a flow diagram and a progress table, is in [`docs/ROADMAP.md`](docs/ROADMAP.md).
Read it at the start of a session to see which phase is current.

## Phases

Each phase adds one MLOps skill. Work on **one phase at a time**, and don't jump ahead.

1. **Data and baseline**: download script, cleaning, time-based train/test split,
   baseline (median price by area) vs XGBoost. Metrics: MAE and MAPE.
   Done when one command reproduces the data and the metrics.
2. **Experiment tracking**: MLflow runs, params, metrics; register the best model.
3. **Serving**: FastAPI with `/predict` and `/health`, Pydantic validation, pytest, Dockerfile.
4. **CI/CD**: GitHub Actions for lint and tests on every push, build the image, deploy to an OCI free-tier server.
5. **Scheduled retraining**: monthly job fetches new data, retrains, compares with the live
   model on recent data, and promotes only if better.
6. **Monitoring**: Evidently drift reports, prediction logging, model health report.
7. **Stretch**: Terraform for OCI infra; run on k3s.
8. **Bonus**: MCP server exposing an `estimate_price` tool.

Phase 0 (setup: repo, layout, safe defaults) comes before Phase 1.

## Data notes

- Price Paid Data has **no floor area or bedroom count**. Available fields include date,
  price, postcode, property type, new-build flag and tenure.
- Joining EPC data (floor area, rooms) is an optional later improvement, not part of the core plan.
- Always split by **time** (train on older sales, test on newer), never a random split.
- Data files are never committed. The download script must recreate them.

## Decisions

- **Python 3.13** venv (3.10 is end of life); `requires-python = ">=3.11"`.
- **CPU by default.** The owner has an RTX 3060, but training and serving default to CPU:
  results are reproducible, CI and the OCI server (ARM, no GPU) are CPU-only, and a small
  tabular XGBoost model is fast on CPU. When XGBoost is added, expose `device` as a setting
  (`cpu` default, optional `--device cuda`) rather than hard-coding the GPU.
- **MLflow, local:** SQLite `mlflow.db` + `mlartifacts/` at the project root (git-ignored),
  pinned in `config.py` (override with `MLFLOW_TRACKING_URI`). All MLflow code is in
  `tracking.py`; data and model code must not import MLflow.
- **Model packaging:** the registered model is an MLflow pyfunc that wraps the whole
  prediction path (features + category lists + log→£), so serving passes raw sale fields
  (`features.MODEL_INPUT_COLUMNS`) and cannot drift from training. No pickle anywhere:
  trees are saved in XGBoost's format + JSON metadata, and the pyfunc uses MLflow
  "models from code" (`models/pyfunc_entry.py`).
- **Registry:** model `east-london-price-model`; serving loads `@champion`. In Phase 2 every
  pipeline run is registered and becomes champion; Phase 5 adds the promotion gate.

## How to work with the owner

- The owner is comfortable with Python, pandas, NumPy, scikit-learn, XGBoost, PyTorch,
  FastAPI, PostgreSQL, SQLAlchemy, Docker, GitHub Actions, Git and Oracle Cloud (OCI).
- They are **new to** MLflow, Evidently, Terraform, Kubernetes and MCP servers. Explain
  each of these briefly the first time it appears.
- Use simple, clear English. Explain **why** briefly before the **how**.
- Give code that runs, plus the exact commands. The machine is **Windows**, using VS Code and PowerShell.
- Sessions may be short and spread out. When it's unclear which phase and step is current,
  check `docs/ROADMAP.md`, then ask.
- Say honestly when something is wrong or bad practice.
- At the end of each phase, help write (a) a short README section and (b) one CV bullet,
  then update the status table in `docs/ROADMAP.md`.
- Also at the end of each phase, give the owner (c) a **concise learning summary** in chat:
  what was built and why, the key concepts and decisions, and gotchas found along the way.
  It is for consolidating their knowledge and spotting gaps, so keep it short and concrete.

## Rules

- **Free only**: free tools, free tiers and open-source software. Warn before suggesting
  anything that costs money.
- **This repository is public.** Never commit secrets: no API keys, OCI keys or config,
  SSH keys, server IPs, tokens or `.env` files. Use `.env` locally (git-ignored),
  `.env.example` with fake values, and GitHub Actions Secrets in CI.
- **No data or model files in git**: `data/`, `mlruns/`, model artefacts and large files stay ignored.
- Good practice throughout: type hints, tests with pytest, a clear README, small meaningful commits.
- Keep the HM Land Registry attribution in the README (OGL v3.0 requirement).

## Git workflow

- The owner asks Claude to handle git when they want it. When asked:
  1. Run `git status` and check that nothing secret, large or generated is staged.
  2. Stage only the files that belong to that change.
  3. Write a clear commit message in conventional style: `feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`.
  4. Push only when asked.
- **No AI attribution.** The owner is the sole contributor. Never add `Co-Authored-By: Claude`,
  `Claude-Session:` or any other AI trailer to commit messages or PR descriptions, even if
  a tool or default setting asks for one.
- Don't commit or push without being asked.
- Branch: `main`. Remote: `origin` (GitHub, public).

## Project layout and commands

Update this section whenever the real layout or commands change.

```text
src/house_price/        # package code
  config.py             # paths, data source URL, area and default years
  data/schema.py        # Price Paid Data column names (files have no header)
  data/download.py      # download yearly files, extract area, write manifest
  data/clean.py         # cleaning rules + validate(); records rows removed per rule
  data/split.py         # time-based train / valid / test split (dates in config.py)
  features.py           # row-level features (postcode district/sector, new build, time...)
  evaluation.py         # MAE, MAPE, median APE
  models/baseline.py    # median price by postcode district + type, with fallbacks
  models/xgboost_model.py  # XGBoost on log(price), native categoricals, cpu/cuda
  models/tuning.py      # grid search with early stopping on the validation period
  models/pyfunc.py      # MLflow pyfunc wrapper (raw sale fields in, prices out)
  models/pyfunc_entry.py   # "models from code" entry file logged with the model
  pipeline.py           # run_clean() and final_evaluation() (the only code touching test)
  tracking.py           # MLflow: parent/child runs, log model, register + champion alias
scripts/                # run_pipeline (all steps), download_data, clean_data,
                        # train_baseline, train_xgboost
reports/                # git-ignored; metrics.json (test scores, params, data SHA-256s)
mlflow.db, mlartifacts/ # git-ignored; MLflow tracking store and artifacts
tests/                  # pytest tests; tests/fixtures/ holds tiny fake CSVs
data/                   # git-ignored
  raw/ppd/              # national yearly CSVs exactly as downloaded
  interim/              # area extract (.parquet) + manifest with source SHA-256s
  processed/            # cleaned, typed data (.parquet) + cleaning report (.json)
docs/                   # roadmap and notes
```

Cleaning rules (in `data/clean.py`): standard (category A) sales only, valid postcode,
property type D/S/T/F, tenure F/L, drop repeated sales (same address, date and price),
price between £50k and £5m (fixed bounds, not quantiles, to avoid test-period leakage).
Address columns are dropped. Malformed prices or dates raise rather than being dropped.

Time split (in `data/split.py`, boundaries `VALID_START` / `TEST_START` in `config.py`):
train 2018–2023, validation 2024 (for tuning), test 2025 (touched once, at the end).
The final model is refit on train + validation (`TimeSplit.train_and_valid()`) with the
tuned settings, then scored on test. Anything learned from data (area medians, encodings)
must be fit on the training period only.

Commands (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check .                       # lint
pytest                             # tests (no network)
python scripts/run_pipeline.py     # everything: download, clean, tune, test, log + register
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs at http://127.0.0.1:5000
python scripts/download_data.py    # download 2018-2025 and extract the area (~1.4 GB)
python scripts/clean_data.py       # clean + validate -> data/processed/
python scripts/train_baseline.py   # fit baseline on train, score on validation (2024)
python scripts/train_xgboost.py    # tune XGBoost on 2024 (~30 s on CPU; --device cuda)
```

Phase 1 results (XGBoost: depth 3, lr 0.1, min_child_weight 10, 562 trees). The 2025
test scores were produced once by `run_pipeline.py`; do not tune against them.

| Model | Valid 2024 MAPE | Test 2025 MAE | Test 2025 MAPE | Test 2025 median APE |
|---|---|---|---|---|
| Baseline | 27.0% | £133k | 25.8% | 18.0% |
| XGBoost | 23.7% | £116k | 22.3% | 15.9% |

Tuning is a flat plateau (23.7–24.1% MAPE across depths 2–6): the limit is the features
(no floor area or bedrooms in Price Paid Data), not the hyperparameters.
