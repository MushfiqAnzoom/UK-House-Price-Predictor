# UK House Price Predictor

An end-to-end MLOps project: a house price prediction service for England & Wales,
built on [HM Land Registry Price Paid Data](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads).
It starts with one area to keep the data small: an East London cluster of boroughs
(Newham, Tower Hamlets, Waltham Forest, Redbridge, Barking & Dagenham).

The model is kept simple on purpose. The point of the project is the production pipeline
around it: reproducible data, experiment tracking, a tested API, CI/CD, scheduled
retraining with a promotion gate, and drift monitoring.

## Status

Phase 0 (project setup) is done. Phase 1 (data and baseline) is next. See the
[roadmap](docs/ROADMAP.md) for the full plan and progress table.

## Quickstart (Windows, PowerShell)

```powershell
git clone https://github.com/MushfiqAnzoom/UK-House-Price-Predictor.git
cd UK-House-Price-Predictor
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

ruff check .   # lint
pytest         # tests

python scripts/download_data.py   # download 2018-2025 data and extract the area (~1.4 GB)
python scripts/clean_data.py      # clean and validate the extract
python scripts/train_baseline.py  # median-price baseline, scored on 2024
python scripts/train_xgboost.py   # tune XGBoost on 2024 (add --device cuda for a GPU)
```

Requires Python 3.11+ (developed on 3.13).

## Project layout

```text
src/house_price/   # package code (data, features, models, api)
scripts/           # entry points, e.g. download and train
tests/             # pytest tests
data/              # git-ignored; raw/, interim/ and processed/, recreated by scripts
docs/              # roadmap and notes
```

## Licence

Code: [MIT](LICENSE).

## Data attribution

Contains HM Land Registry data © Crown copyright and database right 2026.
This data is licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
