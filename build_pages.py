"""Export the processed tables to the static site in docs/."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import app

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
POPULATION_FLOOR = 1_000_000


def _plain(value):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, (dict, list)):
        return value
    return value


def records(frame: pd.DataFrame, columns: list[str]) -> list[dict]:
    rows = []
    for raw in frame.loc[:, columns].itertuples(index=False, name=None):
        rows.append({column: _plain(value) for column, value in zip(columns, raw)})
    return rows


def table_records(frame: pd.DataFrame) -> list[dict]:
    copied = frame.copy()
    for column in copied.columns:
        if pd.api.types.is_float_dtype(copied[column]):
            copied[column] = copied[column].map(lambda value: None if pd.isna(value) else round(float(value), 3))
    return records(copied, list(copied.columns))


def build_payload() -> dict:
    bubble = app.load_bubble_frame()
    rankings = {
        "1990-2023": records(
            app.inflow_rankings(False),
            ["country_name", "years", "mean_population", "net_inflow_persons", "net_inflow_pct"],
        ),
        "1990-2024": records(
            app.inflow_rankings(True),
            ["country_name", "years", "mean_population", "net_inflow_persons", "net_inflow_pct"],
        ),
    }
    scores = app.attractiveness_scores()
    sample, coefficients, vif, comparisons = app.fit_net_migration()
    labeled = sample.loc[sample["residual"].abs().nlargest(8).index]
    policy = app.load_policy_events()
    names = (
        pd.read_parquet(app.MASTER_PATH, columns=["iso3", "country_name"])
        .drop_duplicates("iso3")
        .set_index("iso3")["country_name"]
    )
    migration = pd.read_parquet(
        app.MASTER_PATH,
        columns=["iso3", "year", "net_migration_wpp_persons"],
    )
    timeline = {}
    for code in sorted(policy["country_iso3"].unique()):
        events = policy.loc[policy["country_iso3"].eq(code)].sort_values("year")
        index = app.difficulty_path(events)
        country_migration = migration.loc[migration["iso3"].eq(code)].sort_values("year")
        timeline[code] = {
            "name": str(names.get(code, code)),
            "migration": records(country_migration, ["year", "net_migration_wpp_persons"]),
            "index": records(index, ["year", "difficulty_index", "raw_level", "clipped"]),
            "events": records(events, ["year", "event", "policy_type", "difficulty_delta", "source_url"]),
        }
    refugees = app.load_refugees().sort_values(["country_name", "year"])
    refugee_rows = {}
    for code, group in refugees.groupby("iso3", sort=False):
        refugee_rows[str(code)] = {
            "name": str(group["country_name"].iloc[0]),
            "rows": records(
                group,
                ["year", *[column for column, _label in app.REFUGEE_MEASURES]],
            ),
        }
    return {
        "bubble": records(
            bubble,
            [
                "country_name",
                "year",
                "region",
                "net_inflow_pct",
                "migrant_stock_persons",
                "gdp_pc_current_usd",
                "gdp_pc_ppp_current_usd",
                "unemployment_pct",
                "wpp_period",
            ],
        ),
        "rankings": rankings,
        "scores": records(
            scores,
            [
                "country_name",
                "year",
                "region",
                "attractiveness",
                "attractiveness_intensity",
                "net_inflow_pct",
                "z_log_gdp",
                "z_hdi",
                "z_log_emigrant",
                "z_log_students",
                "z_emigrant_per_1000",
                "z_students_per_1000",
            ],
        ),
        "regression": {
            "n": int(coefficients.attrs["n"]),
            "r2": round(float(coefficients.attrs["r2"]), 3),
            "r2_adj": round(float(coefficients.attrs["r2_adj"]), 3),
            "countries": int(coefficients.attrs["countries"]),
            "year_min": int(coefficients.attrs["year_min"]),
            "year_max": int(coefficients.attrs["year_max"]),
            "drop_hdi_r2": round(float(comparisons["去掉 HDI"].attrs["r2"]), 3),
            "drop_gdp_r2": round(float(comparisons["去掉人均 GDP"].attrs["r2"]), 3),
            "coefficients": table_records(coefficients),
            "vif": table_records(vif),
            "drop_hdi": table_records(comparisons["去掉 HDI"]),
            "drop_gdp": table_records(comparisons["去掉人均 GDP"]),
            "points": records(sample, ["country_name", "year", "fitted", "net_migration_rate_per_1000", "residual"]),
            "labels": records(labeled, ["country_name", "year", "fitted", "net_migration_rate_per_1000"]),
        },
        "timeline": timeline,
        "refugees": refugee_rows,
        "refugee_labels": [label for _column, label in app.REFUGEE_MEASURES],
        "population_floor": POPULATION_FLOOR,
    }


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    payload = build_payload()
    target = DOCS / "data.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{target} {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()
