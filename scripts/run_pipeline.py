"""Run the whole pipeline: download -> clean -> tune -> test evaluation -> MLflow.

Downloads are skipped for files already on disk, so re-runs take about a minute.
Writes reports/metrics.json with test scores, chosen settings and data provenance, logs
the run to MLflow and registers the model as the new 'champion' version.

Usage (PowerShell, with the venv active):
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --device cuda       # tune and train on an NVIDIA GPU
    python scripts/run_pipeline.py --force-download    # re-download the yearly files
    python scripts/run_pipeline.py --no-mlflow         # skip MLflow logging
"""

import argparse
import json
import logging
from datetime import UTC, datetime

import pandas as pd

from house_price.config import (
    CHAMPION_ALIAS,
    DEFAULT_AREA,
    DEFAULT_END_YEAR,
    DEFAULT_START_YEAR,
    INTERIM_DATA_DIR,
    MLFLOW_TRACKING_URI,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REGISTERED_MODEL_NAME,
    TEST_START,
    VALID_START,
)
from house_price.data.download import build_area_dataset, sha256sum
from house_price.data.split import split_by_time
from house_price.models.xgboost_model import DEVICES
from house_price.pipeline import final_evaluation, run_clean
from house_price.tracking import configure_mlflow, log_pipeline_run, provenance_tags

logger = logging.getLogger("run_pipeline")
REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full training pipeline")
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow logging")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logger.info("Step 1/4: download and extract %s", DEFAULT_AREA.name)
    interim_path = build_area_dataset(
        years=range(DEFAULT_START_YEAR, DEFAULT_END_YEAR + 1),
        area=DEFAULT_AREA,
        raw_dir=RAW_DATA_DIR,
        interim_dir=INTERIM_DATA_DIR,
        force=args.force_download,
    )

    logger.info("Step 2/4: clean and validate")
    processed_path = run_clean(interim_path, PROCESSED_DATA_DIR, DEFAULT_AREA.name)

    logger.info("Step 3/4: tune on 2024, refit on 2018-2024, score once on 2025")
    split = split_by_time(pd.read_parquet(processed_path), VALID_START, TEST_START)
    evaluation = final_evaluation(split, device=args.device)
    results = evaluation.summary

    manifest_path = interim_path.with_name(f"ppd_{DEFAULT_AREA.name}.manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    processed_sha256 = sha256sum(processed_path)
    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "area": manifest["area"],
        "data": {
            "processed_file": processed_path.name,
            "processed_sha256": processed_sha256,
            "sources": [{k: s[k] for k in ("file", "sha256")} for s in manifest["sources"]],
        },
        **results,
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    out_path = REPORTS_DIR / "metrics.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("Test period (2025) results:")
    for model, by_type in results["test"].items():
        for group, m in by_type.items():
            logger.info(
                f"  {model:<9} {group:<8} n={m['n']:6.0f}  MAE £{m['mae']:9,.0f}  "
                f"MAPE {m['mape']:5.1f}%  median APE {m['median_ape']:5.1f}%"
            )
    logger.info("Wrote %s", out_path)

    if args.no_mlflow:
        logger.info("Step 4/4: skipped (--no-mlflow)")
        return
    logger.info("Step 4/4: log to MLflow and register the model")
    configure_mlflow()
    logged = log_pipeline_run(
        evaluation,
        input_example=split.test,
        tags=provenance_tags(manifest, processed_sha256),
        artifacts={"reports": out_path, "data": manifest_path},
    )
    logger.info(
        "MLflow run %s; model %s version %s is now '%s'",
        logged.run_id,
        REGISTERED_MODEL_NAME,
        logged.registered_version,
        CHAMPION_ALIAS,
    )
    logger.info("Browse runs: mlflow ui --backend-store-uri %s", MLFLOW_TRACKING_URI)


if __name__ == "__main__":
    main()
