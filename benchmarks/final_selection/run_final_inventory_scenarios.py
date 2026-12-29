"""Run the unchanged six inventory scenarios from the final forecast route.

The historical ``benchmarks/inventory_scenarios`` outputs are not overwritten.
This wrapper verifies that the Retail Stocks route selected the same frozen
conditional-mean predictions before invoking the existing deterministic
CP-SAT/Base-stock/no-reorder experiment.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
OUT = Path(__file__).resolve().parent / "inventory"
ROUTE_PATH = REPO / "data-planning-global" / "final_forecast_routes.json"
SCRIPT = ROOT / "inventory_scenarios" / "run_inventory_scenario_experiment.py"


def sha256(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in {".json", ".txt", ".csv", ".md"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    route = json.loads(ROUTE_PATH.read_text(encoding="utf-8"))
    dataset = route["inventory_optimization"]["dataset"]
    selected = route["routes"][dataset]["selected_model"]
    configured = route["inventory_optimization"]["forecast_model"]
    if selected != configured:
        raise AssertionError(
            "Inventory forecast route no longer matches the selected Retail Stocks model."
        )
    if selected != "Global_LightGBM_Tweedie":
        raise AssertionError(
            "The frozen inventory prediction artifact contains the selected "
            "Tweedie route only. Rebuild predictions before routing a "
            "different model."
        )

    spec = importlib.util.spec_from_file_location("frozen_inventory_scenarios", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the frozen inventory script")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    predictions = REPO / route["routes"][dataset]["predictions"]
    if not predictions.exists():
        raise FileNotFoundError(f"Frozen route predictions are missing: {predictions}")
    module.PREDICTIONS = predictions
    panel_override = os.environ.get("RETAIL_PANEL_PATH", "")
    if panel_override:
        module.PANEL = Path(panel_override).expanduser().resolve()
    module.OUT = OUT
    OUT.mkdir(parents=True, exist_ok=True)
    module.main()

    metrics_path = OUT / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["version"] = "final-simplified-inventory"
    metrics["forecast_route"] = {
        "route_file": ROUTE_PATH.relative_to(REPO).as_posix(),
        "route_sha256": sha256(ROUTE_PATH),
        "selected_model": selected,
        "predictions": predictions.relative_to(REPO).as_posix(),
        "predictions_sha256": sha256(predictions),
        "retrained": False,
    }
    metrics["fixed_parameters"]["forecast_source"] = (
        f"{predictions.relative_to(REPO).as_posix()} "
        "(selected Retail Stocks conditional_mean, origin_week=42)"
    )
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": metrics_path.relative_to(REPO).as_posix(),
                "forecast_route": metrics["forecast_route"],
                "validation": metrics["validation"],
                "selected_metrics": {
                    scenario: values["Deterministic_CP_SAT"]
                    for scenario, values in metrics["results"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
