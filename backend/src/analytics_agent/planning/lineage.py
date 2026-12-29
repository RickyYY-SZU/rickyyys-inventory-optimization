"""Content-addressed dataset provenance. Never infer that a folder is real inventory."""

import hashlib
import json

from analytics_agent.planning.data import planning_data_dir


def dataset_identity(scenario: str) -> dict:
    root = planning_data_dir(scenario)
    manifest = root / "manifest.json"
    meta = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    files = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.glob("*.csv"))
        if p.name != "demand_forecast_actual.csv"
    }
    version = hashlib.sha256(json.dumps([meta, files], sort_keys=True).encode()).hexdigest()
    declared = str(meta.get("scenario", "")).lower()
    # Explicit provenance required. A legacy manifest without a declaration is unknown.
    kind = (
        "simulated"
        if "simulat" in declared
        else (
            "actual" if declared in {"actual", "actual_inventory", "real_inventory"} else "unknown"
        )
    )
    return {
        "source": "planning_csv",
        "requested_scenario": scenario,
        "inventory_kind": kind,
        "dataset_version": version,
        "file_hashes": files,
    }


def require_actual_inventory() -> dict:
    identity = dataset_identity("actual")
    if identity["inventory_kind"] != "actual":
        raise ValueError(
            "实际库存不可验证：当前 actual 数据目录声明为模拟或未知场景。请恢复真实快照及 manifest 后重试；不会将模拟库存标记为真实。"
        )
    return identity
