# CLAUDE.md

Guidance for Claude (Claude Code in VS Code, or any other Claude session) working in this repository.

## What this project is

A personal MLOps portfolio project: an end-to-end house price prediction service for
England & Wales, built on HM Land Registry Price Paid Data (free, Open Government Licence,
updated monthly). It starts with one area (Hampshire / Portsmouth) to keep the data small.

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

The layout below is the plan. It is created in the Phase 0 skeleton step. Update this
section whenever the real layout or commands change.

```
src/house_price/   # package code (data, features, models, api)
scripts/           # entry points, e.g. download and train
tests/             # pytest tests
data/              # git-ignored; raw/ and processed/
docs/              # roadmap and notes
```

Commands (PowerShell), once Phase 0 is in place:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check .          # lint
pytest                # tests
```
