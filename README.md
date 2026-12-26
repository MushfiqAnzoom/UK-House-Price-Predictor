# UK House Price Predictor

An end-to-end MLOps project: a house price prediction service for England & Wales,
built on [HM Land Registry Price Paid Data](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads).
It starts with one area to keep the data small: an East London cluster of boroughs
(Newham, Tower Hamlets, Waltham Forest, Redbridge, Barking & Dagenham).

The model is kept simple on purpose. The point of the project is the production pipeline
around it: reproducible data, experiment tracking, a tested API, CI/CD, scheduled
retraining with a promotion gate, and drift monitoring.

## Status

Phases 0 (setup) and 1 (data and baseline) are done. Phase 2 (experiment tracking) is
next. See the [roadmap](docs/ROADMAP.md) for the full plan and progress table.

## Phase 1: reproducible data pipeline and baseline

One command downloads the data, cleans it, tunes the model and scores it on a held-out
year. Two runs produce identical metrics.

```powershell
python scripts/run_pipeline.py   # ~45 s once the data is downloaded
```

### Pipeline

1. **Download**: the national yearly Price Paid files for 2018–2025 (1.4 GB) are fetched
   once and kept as-is. The East London rows (128k) are extracted, and a manifest records
   the SHA-256 of every source file, because HM Land Registry revises yearly files monthly.
2. **Clean and validate**: standard (category A) sales only, valid postcodes, known
   property types and tenures, no duplicate registrations, prices £50k–£5m. Every rule
   logs how many rows it removed (97,758 sales remain). A schema check fails loudly
   instead of passing bad data on.
3. **Time-based split**: train 2018–2023, tune on 2024, test on 2025. Never random:
   house prices drift, and a random split would let the model see the future.
4. **Models**: a baseline (median price of the same property type in the same postcode
   district) and XGBoost (location, property type, new build, tenure, sale date) trained
   on log(price).
5. **Final evaluation**: XGBoost settings are chosen on 2024, both models are refit on
   2018–2024, and each is scored once on 2025.

### Results on the 2025 test year (11,545 sales)

| Model | MAE | MAPE | Median APE |
|---|---|---|---|
| Baseline: median by postcode district + type | £133k | 25.8% | 18.0% |
| **XGBoost** | **£116k** | **22.3%** | **15.9%** |

XGBoost cuts the typical error by about £17k per sale and beats the baseline for every
property type. Flats remain hardest (26.7% MAPE): Price Paid Data has no floor area or
bedroom count, so a studio and a three-bed in the same street look alike. Tuning barely
moves the score (23.7–24.1% on 2024 across all settings tried), which points to the
features, not the model, as the limit. Joining EPC data (floor area) is the obvious next
improvement.

## Quickstart (Windows, PowerShell)

```powershell
git clone https://github.com/MushfiqAnzoom/UK-House-Price-Predictor.git
cd UK-House-Price-Predictor
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

ruff check .   # lint
pytest         # tests

python scripts/run_pipeline.py    # the whole pipeline: download, clean, tune, test on 2025
```

The steps can also be run one at a time:

```powershell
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
reports/           # git-ignored; metrics.json from the last pipeline run
docs/              # roadmap and notes
```

## Licence

Code: [MIT](LICENSE).

## Data attribution

Contains HM Land Registry data © Crown copyright and database right 2026.
This data is licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
