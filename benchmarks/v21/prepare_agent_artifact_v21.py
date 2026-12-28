"""Create a versioned V2.1 M5 Agent artifact without overwriting V2."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
PROJECT = WORKSPACE
ROOT = PROJECT / "data-planning-global"
SOURCE = ROOT / "m5_sku_store"
TARGET = ROOT / "m5_sku_store_v2_1"


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    if TARGET.exists():
        shutil.rmtree(TARGET)
    shutil.copytree(SOURCE, TARGET)
    artifact_path = TARGET / "artifact.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    artifact["model_version"] = "2.1.0-benchmark"
    artifact["data_time_range"] = {
        "observed_start": "2011-01-29",
        "observed_end": "2016-04-16",
        "training_target_weeks": artifact["training_target_weeks"],
        "calibration_target_weeks": artifact["calibration_target_weeks"],
        "runtime_origin_week": artifact["runtime_origin_week"],
        "runtime_target_weeks": artifact["runtime_target_weeks"],
    }
    artifact["deployment_scope"] = {
        "scope": "historical_benchmark_demonstration_only",
        "not_for_production_purchase": True,
        "reason": (
            "M5 contains demand and price only. Inventory, costs, MOQ, lead "
            "time, budget, capacity and service targets in Agent replenishment "
            "are explicit simulated assumptions."
        ),
    }
    artifact["model_registry"] = {
        "m5_global": {
            "version": "2.1.0-benchmark",
            "status": "integrated_benchmark_demo",
            "point_model": "Global LightGBM Tweedie",
            "probability_model": "LightGBM Quantile Regression + CQR",
        },
        "retail_stocks_v21": {
            "version": "2.1.0-offline",
            "status": "benchmark_only_not_routed",
            "reason": (
                "Internal selection chose Tweedie over the old L1 for bias "
                "control, but retrospective WAPE still exceeded the Zero "
                "baseline. It is not promoted to production Agent routing."
            ),
        },
    }
    artifact["source_v2_artifact_sha256"] = sha256(SOURCE / "checksums.json")
    artifact_path.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    checksums = {}
    for path in sorted(TARGET.rglob("*")):
        if path.is_file() and path.name != "checksums.json":
            checksums[path.relative_to(TARGET).as_posix()] = sha256(path)
    (TARGET / "checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "source_v2_preserved": SOURCE.exists(),
                "v21_artifact": TARGET.as_posix(),
                "model_version": artifact["model_version"],
                "data_time_range": artifact["data_time_range"],
                "deployment_scope": artifact["deployment_scope"],
                "files": len(checksums),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
