"""Stage 6 - Data validation with Great Expectations (GX Core 1.x).

Two suites run inside the Prefect flow:

* ``raw_cell2cell_suite``     - gate on the ingested extracts. "critical" expectations (schema,
  key uniqueness, label domain, volume) stop the flow; "warning" expectations document known
  defects that cleaning must repair (negative equipment days, missing revenue block).
* ``processed_churn_suite``   - every expectation is critical. It proves cleaning worked and that
  no direct identifier or excluded demographic reaches the processed zone.

Results are written to GX Data Docs (gx/uncommitted/data_docs) and reports/validation_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import great_expectations as gx
import great_expectations.expectations as gxe
import pandas as pd

from src.governance.audit import audit_event

GX_ROOT = Path("gx_project")
CREDIT = ["1-Highest", "2-High", "3-Good", "4-Medium", "5-Low", "6-VeryLow", "7-Lowest"]
PRIZM = ["Other", "Suburban", "Town", "Rural"]
SPLITS = ["train", "validation", "test", "holdout_scoring"]
MODEL_NUMERIC = ["MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge", "OverageMinutes",
                 "PercChangeMinutes", "PercChangeRevenues", "DroppedCalls", "BlockedCalls",
                 "CustomerCareCalls", "MonthsInService", "CurrentEquipmentDays", "HandsetPrice",
                 "Handsets", "HandsetModels"]


def _c(exp, severity="critical"):
    exp.meta = {"severity": severity}
    return exp


def raw_expectations(columns: list[str], min_rows: int = 5000) -> list:
    return [
        _c(gxe.ExpectTableColumnsToMatchSet(column_set=columns, exact_match=True)),
        _c(gxe.ExpectTableRowCountToBeBetween(min_value=min_rows, max_value=200000)),
        _c(gxe.ExpectColumnValuesToBeUnique(column="CustomerID")),
        _c(gxe.ExpectColumnValuesToNotBeNull(column="CustomerID")),
        _c(gxe.ExpectColumnValuesToBeInSet(column="Churn", value_set=["Yes", "No"])),
        _c(gxe.ExpectColumnValuesToBeInSet(column="CreditRating", value_set=CREDIT)),
        _c(gxe.ExpectColumnValuesToBeInSet(column="PrizmCode", value_set=PRIZM)),
        _c(gxe.ExpectColumnValuesToBeBetween(column="MonthsInService", min_value=1, max_value=120)),
        _c(gxe.ExpectColumnValuesToNotBeNull(column="MonthlyRevenue", mostly=0.99), "warning"),
        _c(gxe.ExpectColumnValuesToNotBeNull(column="AgeHH1", mostly=0.99), "warning"),
        _c(gxe.ExpectColumnValuesToBeBetween(column="CurrentEquipmentDays", min_value=0), "warning"),
        _c(gxe.ExpectColumnValuesToBeBetween(column="MonthlyRevenue", min_value=0), "warning"),
    ]


def processed_expectations(columns: list[str], min_rows: int = 5000) -> list:
    exps = [
        gxe.ExpectTableColumnsToMatchSet(column_set=columns, exact_match=True),
        gxe.ExpectTableRowCountToBeBetween(min_value=min_rows, max_value=200000),
        gxe.ExpectColumnValuesToBeUnique(column="customer_key"),
        gxe.ExpectColumnValuesToMatchRegex(column="customer_key", regex=r"^[0-9a-f]{16}$"),
        gxe.ExpectColumnValuesToBeInSet(column="Churn", value_set=[0, 1]),
        gxe.ExpectColumnMeanToBeBetween(column="Churn", min_value=0.27, max_value=0.31),
        gxe.ExpectColumnValuesToBeInSet(column="split", value_set=SPLITS),
        gxe.ExpectColumnValuesToBeBetween(column="MonthlyRevenue", min_value=0),
        gxe.ExpectColumnValuesToBeBetween(column="TotalRecurringCharge", min_value=0),
        gxe.ExpectColumnValuesToBeBetween(column="CurrentEquipmentDays", min_value=0),
        gxe.ExpectColumnValuesToBeInSet(column="handset_over_1yr", value_set=[0, 1]),
        gxe.ExpectColumnValuesToBeInSet(column="contract_window_11_16", value_set=[0, 1]),
    ]
    exps += [gxe.ExpectColumnValuesToNotBeNull(column=c) for c in MODEL_NUMERIC]
    return [_c(e) for e in exps]


def _context():
    return gx.get_context(mode="file", project_root_dir=str(GX_ROOT))


def run_suite(df: pd.DataFrame, suite_name: str, expectations: list, asset_name: str) -> dict:
    ctx = _context()
    try:
        ctx.suites.delete(suite_name)
    except Exception:  # first run
        pass
    suite = ctx.suites.add(gx.ExpectationSuite(name=suite_name))
    for exp in expectations:
        suite.add_expectation(exp)
    try:
        source = ctx.data_sources.get("retainright_pandas")
    except Exception:
        source = ctx.data_sources.add_pandas("retainright_pandas")
    try:
        asset = source.get_asset(asset_name)
    except Exception:
        asset = source.add_dataframe_asset(asset_name)
    try:
        batch_def = asset.get_batch_definition("full")
    except Exception:
        batch_def = asset.add_batch_definition_whole_dataframe("full")
    vd_name = f"{suite_name}_validation"
    try:
        ctx.validation_definitions.delete(vd_name)
    except Exception:
        pass
    vd = ctx.validation_definitions.add(gx.ValidationDefinition(name=vd_name, data=batch_def, suite=suite))
    cp_name = f"{suite_name}_checkpoint"
    try:
        ctx.checkpoints.delete(cp_name)
    except Exception:
        pass
    checkpoint = ctx.checkpoints.add(gx.Checkpoint(
        name=cp_name, validation_definitions=[vd],
        actions=[gx.checkpoint.UpdateDataDocsAction(name="update_data_docs")],
        result_format={"result_format": "SUMMARY"},
    ))
    result = checkpoint.run(batch_parameters={"dataframe": df})
    vres = list(result.run_results.values())[0]
    rows = []
    for r in vres.results:
        cfg = r.expectation_config
        rows.append({
            "expectation": cfg.type,
            "column": cfg.kwargs.get("column", "(table)"),
            "severity": (cfg.meta or {}).get("severity", "critical"),
            "success": bool(r.success),
            "unexpected_count": (r.result or {}).get("unexpected_count"),
        })
    critical_failures = [x for x in rows if x["severity"] == "critical" and not x["success"]]
    summary = {
        "suite": suite_name,
        "evaluated": len(rows),
        "passed": sum(x["success"] for x in rows),
        "warnings_failed": sum((not x["success"]) and x["severity"] == "warning" for x in rows),
        "critical_failed": len(critical_failures),
        "gate_passed": not critical_failures,
        "results": rows,
    }
    audit_event("validate", role="pipeline_service", dataset=asset_name, suite=suite_name,
                status="passed" if summary["gate_passed"] else "failed",
                evaluated=summary["evaluated"], passed=summary["passed"])
    return summary


def write_summary(summaries: list[dict], path: str | Path = "reports/validation_summary.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(summaries, indent=2, default=str), encoding="utf-8")
