# Project Roadmap — UK House Price Predictor

An end-to-end MLOps project: a house price prediction service for England & Wales,
built on HM Land Registry Price Paid Data. Each phase adds one production ML skill.

> The ML stays simple on purpose. The focus is the production pipeline around the model.

## Flow diagram

```mermaid
flowchart TB
    START(["Start"]) --> P0

    subgraph P0["Phase 0 · Setup"]
        direction LR
        S0a["Link GitHub repo<br/>and local folder"] --> S0b["Project skeleton<br/>src, tests, pyproject.toml"]
        S0b --> S0c[".gitignore, .env.example,<br/>LICENSE, README"]
        S0c --> S0d["First commit<br/>and push"]
    end

    P0 --> P1

    subgraph P1["Phase 1 · Data and baseline"]
        direction LR
        S1a["Download script<br/>Price Paid Data, East London"] --> S1b["Clean and<br/>validate data"]
        S1b --> S1c["Time-based<br/>train/test split"]
        S1c --> S1d["Baseline:<br/>median price by area"]
        S1d --> S1e["XGBoost<br/>model"]
        S1e --> S1f["Evaluate<br/>MAE and MAPE"]
    end

    P1 --> G1{"One command reproduces<br/>data and metrics?"}
    G1 -- No --> P1
    G1 -- Yes --> P2

    subgraph P2["Phase 2 · Experiment tracking"]
        direction LR
        S2a["Set up<br/>MLflow locally"] --> S2b["Log params,<br/>metrics, artefacts"]
        S2b --> S2c["Compare runs<br/>in MLflow UI"]
        S2c --> S2d["Register best model<br/>in model registry"]
    end

    P2 --> P3

    subgraph P3["Phase 3 · Serving"]
        direction LR
        S3a["FastAPI app<br/>/health and /predict"] --> S3b["Pydantic<br/>input validation"]
        S3b --> S3c["Load model<br/>from registry"]
        S3c --> S3d["pytest<br/>tests"]
        S3d --> S3e["Dockerfile,<br/>run in container"]
    end

    P3 --> P4

    subgraph P4["Phase 4 · CI/CD"]
        direction LR
        S4a["GitHub Actions:<br/>lint and tests on push"] --> S4b["Build<br/>Docker image"]
        S4b --> S4c["Secrets in<br/>GitHub Actions Secrets"]
        S4c --> S4d["Deploy to<br/>OCI free-tier server"]
    end

    P4 --> P5

    subgraph P5["Phase 5 · Scheduled retraining"]
        direction LR
        S5a["Monthly scheduled job"] --> S5b["Fetch new<br/>month of data"]
        S5b --> S5c["Retrain<br/>candidate model"]
        S5c --> S5d["Compare candidate vs<br/>live model on recent data"]
    end

    P5 --> G5{"Candidate<br/>better?"}
    G5 -- Yes --> S5e["Promote and<br/>redeploy"]
    G5 -- No --> S5f["Keep<br/>live model"]
    S5e --> P6
    S5f --> P6

    subgraph P6["Phase 6 · Monitoring"]
        direction LR
        S6a["Log<br/>predictions"] --> S6b["Evidently drift report:<br/>new vs training data"]
        S6b --> S6c["Model health<br/>report"]
    end

    P6 --> P7

    subgraph P7["Phase 7 · Stretch: infrastructure"]
        direction LR
        S7a["Terraform:<br/>OCI infra as code"] --> S7b["k3s cluster:<br/>run the service"]
    end

    P7 --> P8

    subgraph P8["Phase 8 · Bonus: MCP server"]
        direction LR
        S8a["MCP server with<br/>estimate_price tool"] --> S8b["Query the model<br/>from Claude desktop"]
    end

    P8 --> DONE(["Portfolio-ready project"])

    classDef gate fill:#fff4d6,stroke:#c9a227,color:#000
    class G1,G5 gate
```

## End of every phase

After each phase is done:

1. Write a short **README section** describing what was built.
2. Write **one CV bullet** for the phase.
3. Make small, meaningful **commits**, then push.
4. Check `git status` before pushing. This repo is public, so no secrets, keys or data files.

## Progress checklist

| Phase | What it adds | Done when | Status |
|---|---|---|---|
| 0. Setup | Repo, layout, safe defaults | Skeleton committed and pushed | Done |
| 1. Data and baseline | Reproducible data pipeline, baseline vs XGBoost | One command reproduces data and metrics (MAE, MAPE) | In progress (download, cleaning, split, baseline, XGBoost done; next: final 2025 evaluation + one-command pipeline) |
| 2. Experiment tracking | MLflow runs and model registry | Best model registered in MLflow | Not started |
| 3. Serving | FastAPI, Pydantic, pytest, Docker | `/predict` works in a container, tests pass | Not started |
| 4. CI/CD | GitHub Actions, deploy to OCI | Push to `main` tests, builds and deploys | Not started |
| 5. Scheduled retraining | Monthly retrain with a promotion gate | New model promoted only if better | Not started |
| 6. Monitoring | Prediction logs, Evidently drift | Drift and health report generated | Not started |
| 7. Stretch | Terraform, k3s | Infra created from code, service on k3s | Not started |
| 8. Bonus | MCP server | Claude desktop can call `estimate_price` | Not started |

## Rules for the whole project

- Free tools, free tiers and open-source software only.
- Tests, type hints, a clear README, and small commits.
- No secrets in code. Use `.env` locally (ignored by git) and GitHub Actions Secrets in CI.

## Data attribution

Contains HM Land Registry data © Crown copyright and database right 2026.
This data is licensed under the Open Government Licence v3.0.
