"""Download official migration and development series and build three tables.

master.parquet
    Country-year panel for net inflow and the non-displacement attractiveness
    inputs. Join key is ISO 3166-1 alpha-3 plus year. Country names are stored
    as labels only and are never used to join.

refugees.parquet
    UNHCR year-end stocks by country of asylum. Not merged into the other tables.

skilled_migration.parquet
    UNESCO inbound internationally mobile students, plus OECD standardised
    permanent inflows in the Work category only. Humanitarian inflows are not
    included. Not merged into the refugee table or into master.

Series that do not have a public bulk file (GTCI scores, policy-event deltas,
visa refusal rates, the IOM portal API) are recorded in manifest.json and are
not invented.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
YEAR_MIN = 1990
YEAR_MAX = 2024
ISO3_RE = re.compile(r"^[A-Z]{3}$")
STOCK_YEARS = [1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024]

WB_INDICATORS = {
    "population_wb": "SP.POP.TOTL",
    "gdp_pc_current_usd": "NY.GDP.PCAP.CD",
    "gdp_pc_ppp_current_usd": "NY.GDP.PCAP.PP.CD",
    "unemployment_pct": "SL.UEM.TOTL.ZS",
}

SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": (
            "Mozilla/5.0 (compatible; global-immigration-data-analytics/0.1; "
            "+https://www.un.org/development/desa/pd/content/international-migrant-stock)"
        )
    }
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, refresh: bool, referer: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        print(f"  cache {dest.name} ({dest.stat().st_size:,} bytes)")
        return dest
    headers = {"Referer": referer} if referer else {}
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = SESSION.get(url, headers=headers, timeout=300)
            response.raise_for_status()
            dest.write_bytes(response.content)
            print(f"  saved {dest.name} ({dest.stat().st_size:,} bytes)")
            return dest
        except requests.RequestException as exc:
            last_error = exc
            print(f"  retry {attempt}/3 {dest.name}: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"download failed: {url}") from last_error


def require_unique(frame: pd.DataFrame, keys: list[str], label: str) -> None:
    duplicate_count = int(frame.duplicated(keys).sum())
    if duplicate_count:
        sample = frame.loc[frame.duplicated(keys, keep=False), keys].head(8)
        raise RuntimeError(f"{label} has {duplicate_count} duplicate {keys}:\n{sample}")


def iso3_series(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.upper()


def keep_iso3(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["iso3"] = iso3_series(out["iso3"])
    return out.loc[out["iso3"].str.match(ISO3_RE, na=False)].copy()


def source_record(source_id: str, publisher: str, url: str, path: Path, **extra) -> dict:
    record = {
        "id": source_id,
        "publisher": publisher,
        "url": url,
        "local_file": str(path.relative_to(ROOT)).replace("\\", "/"),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    record.update(extra)
    return record


def load_m49(refresh: bool) -> tuple[pd.DataFrame, dict]:
    url = "https://unstats.un.org/unsd/methodology/m49/overview/"
    path = download(url, RAW / "m49_overview.html", refresh)
    tables = pd.read_html(path)
    english = next(
        table for table in tables if "ISO-alpha3 Code" in table.columns and "M49 Code" in table.columns
    )
    crosswalk = english.rename(
        columns={
            "M49 Code": "m49",
            "ISO-alpha3 Code": "iso3",
            "Country or Area": "m49_name",
            "Region Name": "m49_region",
            "Sub-region Name": "m49_subregion",
        }
    )
    crosswalk["m49"] = pd.to_numeric(crosswalk["m49"], errors="coerce")
    crosswalk = keep_iso3(crosswalk.dropna(subset=["m49"]))
    crosswalk["m49"] = crosswalk["m49"].astype(int)
    require_unique(crosswalk, ["m49"], "M49 crosswalk")
    require_unique(crosswalk, ["iso3"], "M49 ISO3")
    crosswalk = crosswalk[["m49", "iso3", "m49_name", "m49_region", "m49_subregion"]]
    record = source_record(
        "unsd_m49",
        "United Nations Statistics Division",
        url,
        path,
        role="Join UN numeric location codes to ISO 3166-1 alpha-3. Names are not used as keys.",
        rows=int(len(crosswalk)),
    )
    return crosswalk, record


def load_world_bank(refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    country_url = "https://api.worldbank.org/v2/country?format=json&per_page=400"
    country_path = download(country_url, RAW / "worldbank_countries.json", refresh)
    country_payload = json.loads(country_path.read_text(encoding="utf-8"))
    countries = pd.DataFrame(country_payload[1])
    countries["iso3"] = iso3_series(countries["id"])
    countries["wb_region_id"] = countries["region"].apply(lambda item: item.get("id"))
    countries["wb_region"] = countries["region"].apply(lambda item: item.get("value"))
    countries = countries.loc[
        countries["iso3"].str.match(ISO3_RE, na=False) & countries["wb_region_id"].ne("NA")
    ].copy()
    require_unique(countries, ["iso3"], "World Bank countries")
    labels = countries[["iso3", "name", "wb_region"]].rename(columns={"name": "wb_name"})

    pieces = []
    indicator_meta = {}
    for column, code in WB_INDICATORS.items():
        url = (
            "https://api.worldbank.org/v2/country/all/indicator/"
            f"{code}?format=json&per_page=20000&date={YEAR_MIN}:{YEAR_MAX}"
        )
        path = download(url, RAW / f"worldbank_{code}.json", refresh)
        payload = json.loads(path.read_text(encoding="utf-8"))
        indicator_meta[code] = {
            "lastupdated": payload[0].get("lastupdated"),
            "pages": payload[0].get("pages"),
            "total": payload[0].get("total"),
        }
        if int(payload[0].get("pages", 1)) != 1:
            raise RuntimeError(f"World Bank response for {code} was paginated; raise per_page.")
        frame = pd.DataFrame(payload[1])
        frame["iso3"] = iso3_series(frame["countryiso3code"])
        frame["year"] = pd.to_numeric(frame["date"], errors="coerce")
        frame[column] = pd.to_numeric(frame["value"], errors="coerce")
        frame = frame.loc[frame["iso3"].isin(set(labels["iso3"]))]
        frame = frame.dropna(subset=["year", column])
        frame["year"] = frame["year"].astype(int)
        frame = frame.loc[frame["year"].between(YEAR_MIN, YEAR_MAX), ["iso3", "year", column]]
        require_unique(frame, ["iso3", "year"], code)
        pieces.append(frame)

    panel = pieces[0]
    for piece in pieces[1:]:
        panel = panel.merge(piece, on=["iso3", "year"], how="outer", validate="one_to_one")
    record = source_record(
        "worldbank_wdi",
        "World Bank, World Development Indicators",
        "https://api.worldbank.org/v2/",
        country_path,
        indicator_files={
            column: {
                "code": code,
                "url": (
                    "https://api.worldbank.org/v2/country/all/indicator/"
                    f"{code}?format=json&per_page=20000&date={YEAR_MIN}:{YEAR_MAX}"
                ),
                "sha256": sha256_file(RAW / f"worldbank_{code}.json"),
                **indicator_meta[code],
            }
            for column, code in WB_INDICATORS.items()
        },
        country_metadata_url=country_url,
        rows=int(len(panel)),
        notes=(
            "Aggregates are removed with the API region id 'NA', not by country name. "
            "Indicator rows are kept only when countryiso3code matches the country-list ISO3."
        ),
    )
    return panel, labels, record


def load_wpp(refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    url = (
        "https://population.un.org/wpp/assets/Excel%20Files/"
        "1_Indicator%20(Standard)/CSV_FILES/WPP2024_Demographic_Indicators_Medium.csv.gz"
    )
    notes_url = (
        "https://population.un.org/wpp/assets/Excel%20Files/"
        "1_Indicator%20(Standard)/CSV_FILES/WPP2024_Demographic_Indicators_notes.csv"
    )
    path = download(url, RAW / "WPP2024_Demographic_Indicators_Medium.csv.gz", refresh)
    notes_path = download(notes_url, RAW / "WPP2024_Demographic_Indicators_notes.csv", refresh)
    frame = pd.read_csv(
        path,
        compression="gzip",
        encoding="utf-8-sig",
        low_memory=False,
        usecols=[
            "LocID",
            "ISO3_code",
            "LocTypeName",
            "Location",
            "Variant",
            "Time",
            "TPopulation1July",
            "NetMigrations",
            "CNMR",
        ],
    )
    areas = frame.loc[frame["LocTypeName"].eq("Country/Area")].copy()
    code_map = areas[["LocID", "ISO3_code"]].drop_duplicates()
    code_map["m49"] = pd.to_numeric(code_map["LocID"], errors="coerce")
    code_map = code_map.dropna(subset=["m49"])
    code_map["m49"] = code_map["m49"].astype(int)
    code_map["iso3"] = iso3_series(code_map["ISO3_code"])
    code_map = keep_iso3(code_map)[["m49", "iso3"]].drop_duplicates()
    require_unique(code_map, ["m49"], "WPP location code")
    require_unique(code_map, ["iso3"], "WPP ISO3")
    frame = areas
    frame["iso3"] = iso3_series(frame["ISO3_code"])
    frame["year"] = pd.to_numeric(frame["Time"], errors="coerce")
    frame = keep_iso3(frame.dropna(subset=["year"]))
    frame["year"] = frame["year"].astype(int)
    frame = frame.loc[frame["year"].between(YEAR_MIN, YEAR_MAX)].copy()
    # Units are published as thousands. CNMR is already per 1,000 population.
    frame["population_wpp_persons"] = pd.to_numeric(frame["TPopulation1July"], errors="coerce") * 1000
    frame["net_migration_wpp_persons"] = pd.to_numeric(frame["NetMigrations"], errors="coerce") * 1000
    frame["net_migration_rate_per_1000"] = pd.to_numeric(frame["CNMR"], errors="coerce")
    frame["wpp_variant"] = frame["Variant"].astype("string")
    frame["wpp_period"] = pd.Series(
        ["estimate" if year <= 2023 else "medium_projection" for year in frame["year"]],
        index=frame.index,
        dtype="string",
    )
    frame = frame.rename(columns={"Location": "wpp_name"})
    keep = [
        "iso3",
        "year",
        "wpp_name",
        "population_wpp_persons",
        "net_migration_wpp_persons",
        "net_migration_rate_per_1000",
        "wpp_variant",
        "wpp_period",
    ]
    frame = frame.dropna(
        subset=["population_wpp_persons", "net_migration_wpp_persons", "net_migration_rate_per_1000"],
        how="all",
    )
    frame = frame[keep]
    require_unique(frame, ["iso3", "year"], "WPP")
    record = source_record(
        "un_wpp_2024",
        "United Nations DESA, Population Division",
        url,
        path,
        notes_url=notes_url,
        notes_sha256=sha256_file(notes_path),
        rows=int(len(frame)),
        citation=(
            "United Nations, Department of Economic and Social Affairs, Population Division (2024). "
            "World Population Prospects 2024, Online Edition."
        ),
        notes=(
            "Annual net migration is the WPP flow series. International Migrant Stock is a stock, "
            "so it is not used as net inflow. TPopulation1July and NetMigrations are published in "
            "thousands and multiplied by 1,000. net_migration_rate_per_1000 is the published CNMR, "
            "not a recomputed ratio. WPP 2024 estimates run through 2023; 2024 in this medium file "
            "is the medium-variant projection and is flagged in wpp_period. "
            "LocID is also returned as a numeric code-to-ISO3 map. The UNSD M49 overview does not "
            "list location 158; WPP publishes that LocID with ISO3 TWN."
        ),
    )
    return frame, code_map, record


def _stock_both_sexes(path: Path, sheet: str, value_name: str) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=sheet, header=None, engine="openpyxl")
    header_rows = raw.index[raw.iloc[:, 4].astype(str).str.strip().eq("Location code")]
    if len(header_rows) != 1:
        raise RuntimeError(f"{path.name} {sheet} does not have one Location code header.")
    header_idx = int(header_rows[0])
    year_labels = []
    for column in range(5, 13):
        year = pd.to_numeric(raw.iat[header_idx, column], errors="coerce")
        if pd.isna(year):
            raise RuntimeError(f"{path.name} {sheet} year header missing in column {column}.")
        year_labels.append(int(year))
    if year_labels != STOCK_YEARS:
        raise RuntimeError(f"{path.name} {sheet} years {year_labels} != {STOCK_YEARS}.")
    body = raw.iloc[header_idx + 1 :, [1, 2, 3, 4, *range(5, 13)]].copy()
    body.columns = ["location_name", "coverage", "data_type", "m49", *map(str, STOCK_YEARS)]
    body["m49"] = pd.to_numeric(body["m49"], errors="coerce")
    body = body.dropna(subset=["m49"])
    body["m49"] = body["m49"].astype(int)
    # M49 reserves 900-999, and this workbook uses codes >= 900 for regions and groups.
    body = body.loc[body["m49"].lt(900)].copy()
    long = body.melt(
        id_vars=["location_name", "coverage", "data_type", "m49"],
        value_vars=[str(year) for year in STOCK_YEARS],
        var_name="year",
        value_name=value_name,
    )
    long["year"] = long["year"].astype(int)
    long[value_name] = pd.to_numeric(long[value_name], errors="coerce")
    return long


def location_iso3_crosswalk(m49: pd.DataFrame, wpp_codes: pd.DataFrame) -> pd.DataFrame:
    """Prefer the UNSD M49 ISO3 column. Fill codes that M49 does not list from WPP LocID.

    Both inputs are numeric location code to ISO3. Names are not consulted. If the two
    official files assign different ISO3 codes to the same location code, stop.
    """
    left = m49[["m49", "iso3"]].rename(columns={"iso3": "iso3_m49"})
    right = wpp_codes.rename(columns={"iso3": "iso3_wpp"})
    combined = left.merge(right, on="m49", how="outer", validate="one_to_one")
    both = combined["iso3_m49"].notna() & combined["iso3_wpp"].notna()
    conflict = combined.loc[both & combined["iso3_m49"].ne(combined["iso3_wpp"])]
    if not conflict.empty:
        raise RuntimeError(f"M49 and WPP disagree on ISO3 for location codes:\n{conflict}")
    combined["iso3"] = combined["iso3_m49"].fillna(combined["iso3_wpp"])
    combined["iso3_source"] = pd.Series(pd.NA, index=combined.index, dtype="string")
    combined.loc[combined["iso3_m49"].notna(), "iso3_source"] = "unsd_m49"
    combined.loc[combined["iso3_m49"].isna() & combined["iso3_wpp"].notna(), "iso3_source"] = "un_wpp_2024_locid"
    return combined.dropna(subset=["iso3"])[["m49", "iso3", "iso3_source"]]


def load_migrant_stock(
    crosswalk: pd.DataFrame, refresh: bool
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    base = "https://www.un.org/development/desa/pd/sites/www.un.org.development.desa.pd/files/"
    referer = "https://www.un.org/development/desa/pd/content/international-migrant-stock"
    destination_url = base + "undesa_pd_2024_ims_stock_by_sex_and_destination.xlsx"
    origin_url = base + "undesa_pd_2024_ims_stock_by_sex_and_origin.xlsx"
    destination_path = download(
        destination_url,
        RAW / "undesa_pd_2024_ims_stock_by_sex_and_destination.xlsx",
        refresh,
        referer,
    )
    origin_path = download(
        origin_url,
        RAW / "undesa_pd_2024_ims_stock_by_sex_and_origin.xlsx",
        refresh,
        referer,
    )
    stock = _stock_both_sexes(destination_path, "Table 1", "migrant_stock_persons")
    share = _stock_both_sexes(destination_path, "Table 3", "migrant_stock_pct_population")
    share = share[["m49", "year", "migrant_stock_pct_population"]]
    destination = stock.merge(share, on=["m49", "year"], how="left", validate="one_to_one")
    origin = _stock_both_sexes(origin_path, "Table 1", "emigrant_stock_persons")
    origin = origin[["m49", "year", "location_name", "emigrant_stock_persons"]]

    def attach_iso3(frame: pd.DataFrame, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        merged = frame.merge(crosswalk[["m49", "iso3"]], on="m49", how="left", validate="many_to_one")
        unmapped = (
            merged.loc[merged["iso3"].isna(), ["m49", "location_name"]]
            .drop_duplicates()
            .sort_values("m49")
        )
        mapped = keep_iso3(merged.dropna(subset=["iso3"]))
        print(f"  {label}: {len(unmapped)} location codes have no ISO3 in M49 or WPP and were excluded")
        return mapped, unmapped

    destination, unmapped_destination = attach_iso3(destination, "destination stock")
    origin, unmapped_origin = attach_iso3(origin, "origin stock")
    destination = destination[
        [
            "iso3",
            "year",
            "migrant_stock_persons",
            "migrant_stock_pct_population",
            "data_type",
            "coverage",
        ]
    ].rename(columns={"data_type": "migrant_stock_basis", "coverage": "migrant_stock_coverage"})
    origin = origin[["iso3", "year", "emigrant_stock_persons"]]
    destination = destination.dropna(
        subset=["migrant_stock_persons", "migrant_stock_pct_population"], how="all"
    )
    origin = origin.dropna(subset=["emigrant_stock_persons"])
    require_unique(destination, ["iso3", "year"], "migrant stock destination")
    require_unique(origin, ["iso3", "year"], "migrant stock origin")
    record = source_record(
        "un_desa_ims_2024",
        "United Nations DESA, Population Division",
        referer,
        destination_path,
        origin_url=origin_url,
        origin_sha256=sha256_file(origin_path),
        destination_rows=int(len(destination)),
        origin_rows=int(len(origin)),
        license="CC BY 3.0 IGO",
        citation=(
            "United Nations Department of Economic and Social Affairs, Population Division (2024). "
            "International Migrant Stock 2024."
        ),
        notes=(
            "Benchmark years only: 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024. "
            "No interpolation. Location code is joined to ISO3 through UNSD M49, and through "
            "WPP LocID only where the M49 overview has no ISO3. "
            "emigrant_stock_persons is the published origin stock and is the diaspora-network "
            "measure; it is not a separately estimated network index. "
            "migrant_stock_pct_population is the published Table 3 percentage."
        ),
    )
    unmapped = {
        "destination": unmapped_destination.to_dict(orient="records"),
        "origin": unmapped_origin.to_dict(orient="records"),
    }
    return destination, origin, record, unmapped


def load_hdi(refresh: bool) -> tuple[pd.DataFrame, dict]:
    url = "https://hdr.undp.org/sites/default/files/2025_HDR/HDR25_Composite_indices_complete_time_series.csv"
    path = download(url, RAW / "HDR25_Composite_indices_complete_time_series.csv", refresh)
    wide = pd.read_csv(path, encoding="cp1252")
    value_columns = [column for column in wide.columns if re.fullmatch(r"hdi_\d{4}", column)]
    if not value_columns:
        raise RuntimeError("UNDP file has no hdi_YYYY columns.")
    long = wide.melt(id_vars=["iso3"], value_vars=value_columns, var_name="year", value_name="hdi")
    long["iso3"] = iso3_series(long["iso3"])
    long = long.loc[~long["iso3"].str.startswith("ZZ", na=False)].copy()
    long = keep_iso3(long)
    long["year"] = long["year"].str.slice(4).astype(int)
    long["hdi"] = pd.to_numeric(long["hdi"], errors="coerce")
    long = long.loc[long["year"].between(YEAR_MIN, YEAR_MAX)].dropna(subset=["hdi"])
    long = long[["iso3", "year", "hdi"]]
    require_unique(long, ["iso3", "year"], "HDI")
    record = source_record(
        "undp_hdi_hdr2025",
        "UNDP Human Development Report Office",
        url,
        path,
        documentation_url="https://hdr.undp.org/data-center/documentation-and-downloads",
        rows=int(len(long)),
        encoding="cp1252",
        notes="Aggregate rows whose iso3 starts with ZZ are excluded. Only the hdi_YYYY columns are used.",
    )
    return long, record


def load_unhcr(valid_iso3: set[str], refresh: bool) -> tuple[pd.DataFrame, dict]:
    base = "https://api.unhcr.org/population/v1/population/"
    raw_path = RAW / "unhcr_population_coa_1990_2024.json"
    if raw_path.exists() and raw_path.stat().st_size > 0 and not refresh:
        pages = json.loads(raw_path.read_text(encoding="utf-8"))
        print(f"  cache {raw_path.name} ({raw_path.stat().st_size:,} bytes)")
    else:
        pages = []
        page = 1
        while True:
            response = SESSION.get(
                base,
                params={
                    "limit": 1000,
                    "page": page,
                    "yearFrom": YEAR_MIN,
                    "yearTo": YEAR_MAX,
                    "coa_all": "true",
                    "cf_type": "ISO",
                },
                timeout=180,
            )
            response.raise_for_status()
            payload = response.json()
            pages.append(payload)
            print(f"  UNHCR page {page}/{payload.get('maxPages')}: {len(payload.get('items', []))} rows")
            if page >= int(payload.get("maxPages", page)):
                break
            page += 1
            time.sleep(0.2)
        raw_path.write_text(json.dumps(pages), encoding="utf-8")
    items = [item for payload in pages for item in payload.get("items", [])]
    frame = pd.DataFrame(items)
    frame["iso3"] = iso3_series(frame["coa_iso"])
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    value_columns = [
        "refugees",
        "asylum_seekers",
        "returned_refugees",
        "idps",
        "returned_idps",
        "stateless",
        "ooc",
    ]
    for column in value_columns:
        frame[column] = pd.to_numeric(frame[column].replace("-", pd.NA), errors="coerce")
    dropped = sorted(set(frame["iso3"].dropna()) - valid_iso3 - {pd.NA})
    dropped = [code for code in dropped if isinstance(code, str)]
    frame = keep_iso3(frame.dropna(subset=["year"]))
    frame["year"] = frame["year"].astype(int)
    frame = frame.loc[frame["iso3"].isin(valid_iso3) & frame["year"].between(YEAR_MIN, YEAR_MAX)]
    frame = frame[["iso3", "year", *value_columns]]
    frame = frame.dropna(subset=value_columns, how="all")
    require_unique(frame, ["iso3", "year"], "UNHCR")
    record = source_record(
        "unhcr_refugee_statistics",
        "UNHCR Refugee Data Finder",
        "https://api.unhcr.org/population/v1/population/",
        raw_path,
        query={
            "yearFrom": YEAR_MIN,
            "yearTo": YEAR_MAX,
            "coa_all": True,
            "cf_type": "ISO",
            "coo": "omitted so the API returns the asylum-country total",
        },
        rows=int(len(frame)),
        dropped_non_country_codes=dropped,
        documentation_url="https://api.unhcr.org/docs/refugee-statistics.html",
        notes=(
            "Country-of-asylum stocks only. This table is not merged with migrant stock, "
            "international students, or OECD work inflows. '-' is stored as missing."
        ),
    )
    return frame, record


def load_students(refresh: bool) -> tuple[pd.DataFrame, dict]:
    indicator = "26637"
    data_url = "https://api.uis.unesco.org/api/public/data/indicators"
    geo_url = "https://api.uis.unesco.org/api/public/definitions/geounits?geoUnitType=NATIONAL"
    data_path = RAW / "uis_inbound_students_26637.json"
    geo_path = RAW / "uis_geounits_national.json"
    if refresh or not data_path.exists():
        response = SESSION.get(
            data_url,
            params={"indicator": indicator, "startYear": YEAR_MIN, "endYear": YEAR_MAX},
            timeout=180,
        )
        response.raise_for_status()
        data_path.write_bytes(response.content)
        print(f"  saved {data_path.name} ({data_path.stat().st_size:,} bytes)")
    else:
        print(f"  cache {data_path.name}")
    if refresh or not geo_path.exists():
        response = SESSION.get(geo_url, timeout=180)
        response.raise_for_status()
        geo_path.write_bytes(response.content)
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    records = payload["records"] if isinstance(payload, dict) else payload
    national = {item["id"] for item in json.loads(geo_path.read_text(encoding="utf-8")) if item.get("type") == "NATIONAL"}
    frame = pd.DataFrame(records)
    frame["iso3"] = iso3_series(frame["geoUnit"])
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    frame["inbound_intl_students"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = keep_iso3(frame.dropna(subset=["year"]))
    frame = frame.loc[frame["iso3"].isin(national) & frame["year"].between(YEAR_MIN, YEAR_MAX)]
    frame = frame.dropna(subset=["inbound_intl_students"])
    frame = frame[["iso3", "year", "inbound_intl_students", "qualifier"]].rename(
        columns={"qualifier": "inbound_intl_students_qualifier"}
    )
    require_unique(frame, ["iso3", "year"], "UNESCO students")
    record = source_record(
        "unesco_uis_inbound_students",
        "UNESCO Institute for Statistics",
        data_url + "?indicator=26637",
        data_path,
        indicator_code=indicator,
        indicator_name="Total inbound internationally mobile students, both sexes (number)",
        geounit_url=geo_url,
        geounit_sha256=sha256_file(geo_path),
        rows=int(len(frame)),
        license="CC BY-SA 4.0",
        notes=(
            "National geo units only, using the UIS national code list. "
            "This series is written to skilled_migration.parquet and is not merged into refugees or master."
        ),
    )
    return frame, record


def load_oecd_work(refresh: bool) -> tuple[pd.DataFrame, dict]:
    url = (
        "https://sdmx.oecd.org/public/rest/data/"
        "OECD.ELS.IMD,DSD_MIG_INT@DF_MIG_INT_PER/all"
        f"?startPeriod={YEAR_MIN}&endPeriod={YEAR_MAX}&format=csvfilewithlabels"
    )
    path = download(url, RAW / "oecd_permanent_inflows.csv", refresh)
    frame = pd.read_csv(path, low_memory=False)
    frame = frame.loc[
        frame["MIGRATION_TYPE"].eq("WO")
        & frame["FREQ"].eq("A")
        & frame["UNIT_MEASURE"].eq("PS")
    ].copy()
    frame["iso3"] = iso3_series(frame["REF_AREA"])
    frame["year"] = pd.to_numeric(frame["TIME_PERIOD"], errors="coerce")
    frame["oecd_permanent_work_inflows"] = pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
    frame["oecd_work_inflow_status"] = frame["OBS_STATUS"].astype("string")
    frame = keep_iso3(frame.dropna(subset=["year"]))
    frame["year"] = frame["year"].astype(int)
    frame = frame.loc[frame["year"].between(YEAR_MIN, YEAR_MAX)]
    frame = frame.dropna(subset=["oecd_permanent_work_inflows"])
    frame = frame[["iso3", "year", "oecd_permanent_work_inflows", "oecd_work_inflow_status"]]
    require_unique(frame, ["iso3", "year"], "OECD work inflows")
    record = source_record(
        "oecd_permanent_work_inflows",
        "OECD",
        url,
        path,
        dataset="OECD.ELS.IMD:DSD_MIG_INT@DF_MIG_INT_PER",
        migration_type="WO Work",
        rows=int(len(frame)),
        license="CC BY 4.0",
        notes=(
            "Only the Work entry category is kept. Humanitarian, family, free-movement, "
            "accompanying family, and other categories are discarded so forced migration "
            "is not mixed into the skilled-migration table. Values are persons (UNIT_MULT 0)."
        ),
    )
    return frame, record


def coverage(frame: pd.DataFrame) -> list[dict]:
    rows = []
    n = len(frame)
    for column in frame.columns:
        missing = int(frame[column].isna().sum())
        observed = frame[column].dropna()
        year_min = year_max = None
        countries = None
        code_column = "iso3" if "iso3" in frame.columns else "country_iso3" if "country_iso3" in frame.columns else None
        if column != "year" and code_column and "year" in frame.columns and observed.shape[0]:
            years = frame.loc[frame[column].notna(), "year"]
            year_min = int(years.min())
            year_max = int(years.max())
            countries = int(frame.loc[frame[column].notna(), code_column].nunique())
        rows.append(
            {
                "column": column,
                "non_null": int(n - missing),
                "missing": missing,
                "missing_pct": round(100 * missing / n, 2) if n else None,
                "iso3": countries,
                "year_min": year_min,
                "year_max": year_max,
            }
        )
    return rows


def print_coverage(title: str, frame: pd.DataFrame) -> None:
    code_column = "iso3" if "iso3" in frame.columns else "country_iso3"
    print(f"\n{title} shape: {frame.shape[0]} rows x {frame.shape[1]} columns")
    print(
        f"  {code_column}: {frame[code_column].nunique()}   "
        f"years: {int(frame['year'].min())}-{int(frame['year'].max())}"
    )
    report = pd.DataFrame(coverage(frame))
    print(report.to_string(index=False))


def load_policy_events() -> tuple[pd.DataFrame, dict]:
    """Read the supplied event list. difficulty_delta and rank are never recalculated.

    Rank is copied through only when the file already contains that column.
    """
    path = ROOT / "data" / "supplied" / "policy_events.csv"
    if not path.exists():
        raise RuntimeError(f"Supplied policy file is missing: {path}")
    # Event titles contain unquoted thousands separators (£38,700, €43,800, S$5,500).
    # Split from the right so those commas stay in the event text and difficulty_delta
    # remains the original token.
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = lines[0].split(",")
    required = ["country", "country_iso3", "year", "event", "policy_type", "difficulty_delta", "source_url"]
    if header[: len(required)] != required:
        raise RuntimeError(f"policy_events.csv header is {header}, expected {required}.")
    rows = []
    for line_number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) < 7:
            raise RuntimeError(f"policy_events.csv line {line_number} has fewer than 7 fields.")
        rows.append(
            {
                "country": parts[0],
                "country_iso3": parts[1],
                "year": parts[2],
                "event": ",".join(parts[3:-3]),
                "policy_type": parts[-3],
                "difficulty_delta": parts[-2],
                "source_url": parts[-1],
                **({"rank": parts[header.index("rank")]} if "rank" in header else {}),
            }
        )
    raw = pd.DataFrame(rows, columns=header if "rank" in header else required)
    required = ["country", "country_iso3", "year", "event", "policy_type", "difficulty_delta", "source_url"]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise RuntimeError(f"policy_events.csv is missing columns: {missing}")
    delta_text = raw["difficulty_delta"].str.strip()
    if not delta_text.str.fullmatch(r"[+-]?\d+").all():
        raise RuntimeError("Refusing to rewrite difficulty_delta: a value is not a plain integer.")
    parsed_delta = pd.to_numeric(delta_text, errors="coerce")
    comparable = delta_text.str.replace("+", "", regex=False)
    if parsed_delta.isna().any() or not parsed_delta.astype("int64").astype(str).eq(comparable).all():
        raise RuntimeError("Refusing to store difficulty_delta because the numeric value would change.")
    frame = raw.copy()
    frame["difficulty_delta"] = parsed_delta.astype("int64")
    frame["year"] = pd.to_numeric(frame["year"], errors="raise").astype("int64")
    frame["country_iso3"] = iso3_series(frame["country_iso3"])
    if not frame["country_iso3"].str.match(ISO3_RE, na=False).all():
        raise RuntimeError("country_iso3 contains a value that is not an ISO3 code.")
    if "rank" in raw.columns:
        frame["rank"] = raw["rank"]
    frame = frame[list(raw.columns)]
    if "rank" not in raw.columns and "rank" in frame.columns:
        raise RuntimeError("rank was not in the source file and must not be created.")
    record = source_record(
        "policy_events_supplied",
        "User-supplied event list; each row keeps its own source_url",
        "data/supplied/policy_events.csv",
        path,
        rows=int(len(frame)),
        columns=frame.columns.tolist(),
        rank_column="preserved" if "rank" in frame.columns else "absent_not_created",
        notes=(
            "Copied byte-for-byte from the supplied CSV. difficulty_delta is stored as the same integer; "
            "it is not rescaled, cumulated, or replaced. No rank column is added when the file does not have one. "
            "Rows are not merged into master, refugees, or skilled_migration."
        ),
    )
    return frame, record


def build_labels(*frames: pd.DataFrame) -> pd.DataFrame:
    labels = pd.DataFrame({"iso3": pd.Series(dtype="string")})
    for frame in frames:
        piece = frame[["iso3"]].drop_duplicates()
        labels = pd.concat([labels, piece], ignore_index=True)
    labels = keep_iso3(labels).drop_duplicates()
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official sources and build the country-year tables.")
    parser.add_argument("--refresh", action="store_true", help="Download again even if a raw file is cached.")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    print("1/8 UNSD M49")
    crosswalk, m49_record = load_m49(args.refresh)
    print("2/8 World Bank WDI")
    wb, wb_labels, wb_record = load_world_bank(args.refresh)
    print("3/8 UN WPP 2024")
    wpp, wpp_codes, wpp_record = load_wpp(args.refresh)
    print("4/8 UN DESA International Migrant Stock 2024")
    iso3_codes = location_iso3_crosswalk(crosswalk, wpp_codes)
    filled = iso3_codes.loc[iso3_codes["iso3_source"].eq("un_wpp_2024_locid"), ["m49", "iso3"]]
    if not filled.empty:
        print("  location codes filled from WPP LocID because M49 has no ISO3:")
        print(filled.to_string(index=False))
    destination, origin, stock_record, unmapped = load_migrant_stock(iso3_codes, args.refresh)
    print("5/8 UNDP HDI")
    hdi, hdi_record = load_hdi(args.refresh)
    valid_iso3 = set(crosswalk["iso3"]).union(wb_labels["iso3"]).union(wpp_codes["iso3"])
    print("6/8 UNHCR refugees")
    refugees, unhcr_record = load_unhcr(valid_iso3, args.refresh)
    print("7/8 UNESCO inbound students")
    students, student_record = load_students(args.refresh)
    print("8/8 OECD permanent work inflows")
    oecd_work, oecd_record = load_oecd_work(args.refresh)
    print("policy events (supplied file; difficulty_delta and rank are not rewritten)")
    policy_events, policy_record = load_policy_events()

    wpp_labels = wpp[["iso3", "wpp_name"]].drop_duplicates()
    require_unique(wpp_labels, ["iso3"], "WPP names")
    m49_labels = crosswalk[["iso3", "m49_name", "m49_region", "m49_subregion"]]
    labels = build_labels(wb, wpp, destination, origin, hdi)
    labels = labels.merge(wb_labels, on="iso3", how="left", validate="one_to_one")
    labels = labels.merge(wpp_labels, on="iso3", how="left", validate="one_to_one")
    labels = labels.merge(m49_labels, on="iso3", how="left", validate="one_to_one")
    labels["country_name"] = labels["wb_name"].fillna(labels["wpp_name"]).fillna(labels["m49_name"])
    labels["wb_region"] = labels["wb_region"].astype("string")
    labels = labels[["iso3", "country_name", "wb_region", "m49_region", "m49_subregion"]]

    master = wb.drop(columns=[], errors="ignore").merge(
        wpp.drop(columns=["wpp_name"]), on=["iso3", "year"], how="outer", validate="one_to_one"
    )
    master = master.merge(destination, on=["iso3", "year"], how="outer", validate="one_to_one")
    master = master.merge(origin, on=["iso3", "year"], how="outer", validate="one_to_one")
    master = master.merge(hdi, on=["iso3", "year"], how="outer", validate="one_to_one")
    master = master.merge(labels, on="iso3", how="left", validate="many_to_one")
    measure_columns = [
        "population_wb",
        "gdp_pc_current_usd",
        "gdp_pc_ppp_current_usd",
        "unemployment_pct",
        "population_wpp_persons",
        "net_migration_wpp_persons",
        "net_migration_rate_per_1000",
        "migrant_stock_persons",
        "migrant_stock_pct_population",
        "emigrant_stock_persons",
        "hdi",
    ]
    master = master.dropna(subset=measure_columns, how="all")
    master = master.sort_values(["iso3", "year"]).reset_index(drop=True)
    column_order = [
        "iso3",
        "country_name",
        "year",
        "wb_region",
        "m49_region",
        "m49_subregion",
        *measure_columns[:7],
        "wpp_variant",
        "wpp_period",
        "migrant_stock_persons",
        "migrant_stock_pct_population",
        "migrant_stock_basis",
        "migrant_stock_coverage",
        "emigrant_stock_persons",
        "hdi",
    ]
    master = master[column_order]
    require_unique(master, ["iso3", "year"], "master")

    skilled = students.merge(oecd_work, on=["iso3", "year"], how="outer", validate="one_to_one")
    skilled_labels = labels[["iso3", "country_name", "wb_region"]]
    skilled = skilled.merge(skilled_labels, on="iso3", how="left", validate="many_to_one")
    skilled = skilled.sort_values(["iso3", "year"]).reset_index(drop=True)
    skilled = skilled[
        [
            "iso3",
            "country_name",
            "year",
            "wb_region",
            "inbound_intl_students",
            "inbound_intl_students_qualifier",
            "oecd_permanent_work_inflows",
            "oecd_work_inflow_status",
        ]
    ]
    require_unique(skilled, ["iso3", "year"], "skilled_migration")

    refugee_labels = labels[["iso3", "country_name", "wb_region"]]
    refugees = refugees.merge(refugee_labels, on="iso3", how="left", validate="many_to_one")
    refugees = refugees.sort_values(["iso3", "year"]).reset_index(drop=True)
    refugees = refugees[
        [
            "iso3",
            "country_name",
            "year",
            "wb_region",
            "refugees",
            "asylum_seekers",
            "returned_refugees",
            "idps",
            "returned_idps",
            "stateless",
            "ooc",
        ]
    ]
    require_unique(refugees, ["iso3", "year"], "refugees")

    forbidden_overlap = {"refugees", "asylum_seekers", "idps", "inbound_intl_students", "oecd_permanent_work_inflows"}
    if forbidden_overlap.intersection(master.columns):
        raise RuntimeError("master contains refugee or skilled-migration columns.")
    if set(refugees.columns).intersection(skilled.columns) - {"iso3", "country_name", "year", "wb_region"}:
        raise RuntimeError("refugee and skilled tables share a measure column.")

    if "difficulty_delta" in master.columns or "rank" in master.columns:
        raise RuntimeError("policy difficulty_delta and rank must stay out of master.")
    master_path = PROCESSED / "master.parquet"
    refugee_path = PROCESSED / "refugees.parquet"
    skilled_path = PROCESSED / "skilled_migration.parquet"
    policy_path = PROCESSED / "policy_events.parquet"
    master.to_parquet(master_path, index=False)
    refugees.to_parquet(refugee_path, index=False)
    skilled.to_parquet(skilled_path, index=False)
    policy_events.to_parquet(policy_path, index=False)

    not_ingested = [
        {
            "id": "gtci",
            "publisher": "INSEAD and Portulans Institute",
            "url": "https://www.globaltalentcompetitivenessindex.org/",
            "report_url": "https://www.globaltalentcompetitivenessindex.org/wp-content/uploads/reports/2025/global-talent-competitiveness-index-2025.pdf",
            "reason": (
                "GTCI 2025 does not publish a bulk open data file. The report states that its contents "
                "are proprietary and may not be reproduced without permission, so scores were not transcribed."
            ),
        },
        {
            "id": "iom_global_migration_data_portal",
            "publisher": "IOM GMDAC",
            "url": "https://www.migrationdataportal.org/handbooks/global-migration-data-portal-api-documentation",
            "reason": (
                "The portal API requires an api-key and was not called. Its international series largely "
                "redistribute UN and World Bank data, which were downloaded from those publishers instead."
            ),
        },
        {
            "id": "policy_difficulty_calibration",
            "publisher": "OECD International Migration Outlook; USCIS; IRCC; Migration Policy Institute",
            "url": "https://www.oecd.org/en/publications/international-migration-outlook_1999124x.html",
            "reason": (
                "No official bulk file of visa refusal rates or points thresholds was downloaded. "
                "The supplied policy_events difficulty_delta values were left unchanged and were not calibrated."
            ),
        },
        {
            "id": "oecd_visa_refusal_and_points_thresholds",
            "publisher": "OECD",
            "url": "https://data-explorer.oecd.org/",
            "reason": (
                "The retrieved OECD migration dataflow is permanent-type inflows by entry category. "
                "It does not contain visa refusal rates or points-system thresholds, so no calibration series was created."
            ),
        },
    ]

    manifest = {
        "retrieved_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "join_key": ["iso3", "year"],
        "iso3_rule": (
            "World Bank, WPP, UNDP, UNHCR (cf_type=ISO), UNESCO, and OECD already publish ISO3. "
            "UN DESA migrant-stock location codes are joined on the numeric location code: UNSD M49 "
            "ISO-alpha3 first, then WPP LocID where the M49 overview lists no ISO3 (location 158, TWN). "
            "Country names are labels, not join keys."
        ),
        "tables": {
            "master": {
                "path": "data/processed/master.parquet",
                "rows": int(len(master)),
                "columns": master.columns.tolist(),
                "sha256": sha256_file(master_path),
                "does_not_contain": ["UNHCR refugee stocks", "UNESCO students", "OECD work inflows"],
            },
            "refugees": {
                "path": "data/processed/refugees.parquet",
                "rows": int(len(refugees)),
                "columns": refugees.columns.tolist(),
                "sha256": sha256_file(refugee_path),
            },
            "skilled_migration": {
                "path": "data/processed/skilled_migration.parquet",
                "rows": int(len(skilled)),
                "columns": skilled.columns.tolist(),
                "sha256": sha256_file(skilled_path),
            },
            "policy_events": {
                "path": "data/processed/policy_events.parquet",
                "rows": int(len(policy_events)),
                "columns": policy_events.columns.tolist(),
                "sha256": sha256_file(policy_path),
                "preserved_verbatim": ["difficulty_delta"],
                "rank": "not present in the supplied file; not created",
            },
        },
        "missingness": {
            "master": coverage(master),
            "refugees": coverage(refugees),
            "skilled_migration": coverage(skilled),
            "policy_events": coverage(policy_events),
        },
        "sources": [
            m49_record,
            wb_record,
            wpp_record,
            stock_record,
            hdi_record,
            unhcr_record,
            student_record,
            oecd_record,
            policy_record,
        ],
        "iso3_filled_from_wpp_locid": filled.to_dict(orient="records"),
        "unmapped_migrant_stock_locations": unmapped,
        "not_ingested": not_ingested,
        "derivations": [
            {
                "column": "population_wpp_persons",
                "formula": "TPopulation1July * 1000",
                "reason": "WPP notes publish this indicator in thousands.",
            },
            {
                "column": "net_migration_wpp_persons",
                "formula": "NetMigrations * 1000",
                "reason": "WPP notes publish this indicator in thousands.",
            },
            {
                "column": "wpp_period",
                "formula": "estimate if year <= 2023 else medium_projection",
                "reason": "WPP 2024 documentation: estimates cover 1950-2023; the medium variant projects 2024 onward.",
            },
        ],
    }
    manifest_path = PROCESSED / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print_coverage("master", master)
    print_coverage("refugees", refugees)
    print_coverage("skilled_migration", skilled)
    print_coverage("policy_events", policy_events)
    print(
        "  rank column: "
        + ("preserved" if "rank" in policy_events.columns else "absent in the source file, not created")
    )
    print("  difficulty_delta values:", policy_events["difficulty_delta"].tolist())
    print("\nSpot checks (published values, not filled):")
    usa_stock = master.loc[(master["iso3"].eq("USA")) & (master["year"].eq(2020)), "migrant_stock_persons"]
    usa_gdp = master.loc[(master["iso3"].eq("USA")) & (master["year"].eq(2020)), "gdp_pc_current_usd"]
    chn_net = master.loc[(master["iso3"].eq("CHN")) & (master["year"].eq(2023)), "net_migration_wpp_persons"]
    deu_hdi = master.loc[(master["iso3"].eq("DEU")) & (master["year"].eq(2022)), "hdi"]
    print(f"  USA 2020 migrant stock persons: {None if usa_stock.empty else int(usa_stock.iloc[0])}")
    print(f"  USA 2020 GDP per capita current USD: {None if usa_gdp.empty else round(float(usa_gdp.iloc[0]), 2)}")
    print(f"  CHN 2023 WPP net migration persons: {None if chn_net.empty else int(chn_net.iloc[0])}")
    print(f"  DEU 2022 HDI: {None if deu_hdi.empty else float(deu_hdi.iloc[0])}")
    print(f"\nWrote {master_path}")
    print(f"Wrote {refugee_path}")
    print(f"Wrote {skilled_path}")
    print(f"Wrote {policy_path}")
    print(f"Wrote {manifest_path}")
    if unmapped["destination"] or unmapped["origin"]:
        print("\nMigrant-stock location codes excluded because M49 has no ISO3:")
        for side, rows in unmapped.items():
            for row in rows:
                print(f"  {side}: M49 {row['m49']} {row['location_name']}")


if __name__ == "__main__":
    main()
