"""Interactive shell for net-inflow attractiveness.

The sidebar opens each analysis on its own page: the bubble chart, net-inflow
rankings, scale and intensity scores, the regression with collinearity checks,
the policy timeline, and a separate UNHCR refugee page.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parent
MASTER_PATH = ROOT / "data" / "processed" / "master.parquet"
SKILLED_PATH = ROOT / "data" / "processed" / "skilled_migration.parquet"
POLICY_PATH = ROOT / "data" / "processed" / "policy_events.parquet"
REFUGEE_PATH = ROOT / "data" / "processed" / "refugees.parquet"
DIFFICULTY_BASELINE = 50
POPULATION_FLOOR = 1_000_000
REFUGEE_MEASURES = (
    ("refugees", "难民"),
    ("asylum_seekers", "寻求庇护者"),
    ("returned_refugees", "返乡难民"),
    ("idps", "境内流离失所者"),
    ("returned_idps", "返乡境内流离失所者"),
    ("stateless", "无国籍者"),
    ("ooc", "其他需要国际保护的人"),
)
PREDICTORS = ("z_log_gdp", "z_hdi", "z_log_emigrant", "z_log_students")
PREDICTOR_LABELS = {
    "const": "截距",
    "z_log_gdp": "人均 GDP（对数，标准化）",
    "z_hdi": "人类发展指数（标准化）",
    "z_log_emigrant": "侨民存量（对数，标准化）",
    "z_log_students": "入境留学生（对数，标准化）",
}
FONT = "Microsoft YaHei, Segoe UI, sans-serif"

# Official World Bank region labels, stripped, mapped only for display.
WB_REGION_ZH = {
    "East Asia & Pacific": "东亚与太平洋",
    "Europe & Central Asia": "欧洲与中亚",
    "Latin America & Caribbean": "拉丁美洲与加勒比",
    "Middle East, North Africa, Afghanistan & Pakistan": "中东、北非、阿富汗与巴基斯坦",
    "North America": "北美洲",
    "South Asia": "南亚",
    "Sub-Saharan Africa": "撒哈拉以南非洲",
}
M49_REGION_ZH = {
    "Africa": "非洲",
    "Americas": "美洲",
    "Asia": "亚洲",
    "Europe": "欧洲",
    "Oceania": "大洋洲",
}
REGION_COLORS = {
    "东亚与太平洋": "#4C9AFF",
    "欧洲与中亚": "#36D6A5",
    "拉丁美洲与加勒比": "#F5C451",
    "中东、北非、阿富汗与巴基斯坦": "#FF7A59",
    "北美洲": "#C084FC",
    "南亚": "#F472B6",
    "撒哈拉以南非洲": "#67E8F9",
    "非洲": "#A3E635",
    "美洲": "#FB923C",
    "亚洲": "#38BDF8",
    "欧洲": "#34D399",
    "大洋洲": "#E879F9",
    "未分区": "#94A3B8",
}


@st.cache_data
def load_bubble_frame() -> pd.DataFrame:
    frame = pd.read_parquet(MASTER_PATH)
    wb_region = frame["wb_region"].astype("string").str.strip()
    m49_region = frame["m49_region"].astype("string").str.strip()
    region = wb_region.map(WB_REGION_ZH)
    region = region.fillna(m49_region.map(M49_REGION_ZH)).fillna("未分区")
    out = pd.DataFrame(
        {
            "iso3": frame["iso3"],
            "country_name": frame["country_name"],
            "year": frame["year"].astype(int),
            "region": region,
            "gdp_pc_current_usd": frame["gdp_pc_current_usd"],
            "gdp_pc_ppp_current_usd": frame["gdp_pc_ppp_current_usd"],
            "unemployment_pct": frame["unemployment_pct"],
            "migrant_stock_persons": frame["migrant_stock_persons"],
            # Published CNMR is per 1,000 population. Dividing by 10 expresses it as a percent.
            "net_inflow_pct": frame["net_migration_rate_per_1000"] / 10,
            "wpp_period": frame["wpp_period"],
        }
    )
    out = out.dropna(subset=["migrant_stock_persons", "net_inflow_pct"])
    out = out.loc[out["migrant_stock_persons"].gt(0)]
    return out.sort_values(["year", "country_name"]).reset_index(drop=True)


def bubble_figure(year_frame: pd.DataFrame, year: int, y_column: str, y_title: str, log_y: bool) -> "px.Figure":
    period = year_frame["wpp_period"].dropna().unique()
    period_note = "中方案预测" if "medium_projection" in set(period) else "估计"
    figure = px.scatter(
        year_frame,
        x="net_inflow_pct",
        y=y_column,
        size="migrant_stock_persons",
        color="region",
        color_discrete_map=REGION_COLORS,
        hover_name="country_name",
        custom_data=["year", "migrant_stock_persons", "net_inflow_pct", y_column],
        size_max=62,
        log_y=log_y,
    )
    value_format = "%{customdata[3]:,.1f}%" if y_column == "unemployment_pct" else "%{customdata[3]:,.0f}"
    figure.update_traces(
        marker=dict(line=dict(width=0.6, color="#0e1117"), opacity=0.88),
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "年份：%{customdata[0]}<br>"
            "地区：%{fullData.name}<br>"
            "净流入占比：%{customdata[2]:.2f}%<br>"
            f"{y_title}：{value_format}<br>"
            "移民存量：%{customdata[1]:,.0f} 人"
            "<extra></extra>"
        ),
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        font=dict(family=FONT, size=16, color="#f0f3f6"),
        title=dict(
            text=f"{year} 年净流入占比与{y_title}<br><sup>{period_note}</sup>",
            font=dict(size=24, color="#f8fafc"),
            x=0.01,
            xanchor="left",
        ),
        xaxis=dict(
            title="净流入占比（占年中人口的百分比）",
            gridcolor="#2a3140",
            zerolinecolor="#64748b",
            tickfont=dict(size=14),
            title_font=dict(size=16),
        ),
        yaxis=dict(
            title=y_title + ("，对数轴" if log_y else ""),
            gridcolor="#2a3140",
            tickfont=dict(size=14),
            title_font=dict(size=16),
        ),
        legend=dict(
            title="地区",
            orientation="h",
            yanchor="top",
            y=-0.18,
            x=0,
            font=dict(size=13),
        ),
        margin=dict(l=110, r=36, t=88, b=130),
        height=720,
    )
    return figure


def _zscore(values: pd.Series) -> pd.Series:
    return (values - values.mean()) / values.std(ddof=0)


@st.cache_data
def analysis_sample() -> pd.DataFrame:
    """Country-years with every attractiveness input that has an official bulk file.

    Students stay in the skilled table and are joined on ISO3 and year. GTCI is
    absent. The 2024 medium projection is excluded.
    """
    master = pd.read_parquet(
        MASTER_PATH,
        columns=[
            "iso3",
            "country_name",
            "year",
            "wb_region",
            "gdp_pc_current_usd",
            "hdi",
            "emigrant_stock_persons",
            "population_wpp_persons",
            "net_migration_rate_per_1000",
            "wpp_period",
        ],
    )
    students = pd.read_parquet(SKILLED_PATH)[["iso3", "year", "inbound_intl_students"]]
    frame = master.merge(students, on=["iso3", "year"], how="inner")
    frame = frame.dropna(
        subset=[
            "net_migration_rate_per_1000",
            "gdp_pc_current_usd",
            "hdi",
            "emigrant_stock_persons",
            "inbound_intl_students",
        ]
    )
    frame = frame.loc[
        frame["gdp_pc_current_usd"].gt(0)
        & frame["emigrant_stock_persons"].gt(0)
        & frame["inbound_intl_students"].gt(0)
        & frame["wpp_period"].eq("estimate")
    ].copy()
    frame["year"] = frame["year"].astype(int)
    return frame.reset_index(drop=True)


@st.cache_data
def attractiveness_scores() -> pd.DataFrame:
    """Equal-weight sum of within-year z-scores. GTCI is not imputed."""
    frame = analysis_sample()
    pieces = []
    for _, group in frame.groupby("year", sort=True):
        group = group.copy()
        group["z_log_gdp"] = _zscore(np.log(group["gdp_pc_current_usd"]))
        group["z_hdi"] = _zscore(group["hdi"])
        group["z_log_emigrant"] = _zscore(np.log(group["emigrant_stock_persons"]))
        group["z_log_students"] = _zscore(np.log(group["inbound_intl_students"]))
        group["attractiveness"] = group[
            ["z_log_gdp", "z_hdi", "z_log_emigrant", "z_log_students"]
        ].sum(axis=1)
        population = group["population_wpp_persons"]
        usable = population.gt(0)
        group["emigrant_per_1000"] = np.where(usable, group["emigrant_stock_persons"] / population * 1000, np.nan)
        group["students_per_1000"] = np.where(usable, group["inbound_intl_students"] / population * 1000, np.nan)
        group["z_emigrant_per_1000"] = _zscore(group["emigrant_per_1000"])
        group["z_students_per_1000"] = _zscore(group["students_per_1000"])
        group["attractiveness_intensity"] = group[
            ["z_log_gdp", "z_hdi", "z_emigrant_per_1000", "z_students_per_1000"]
        ].sum(axis=1)
        pieces.append(group)
    scored = pd.concat(pieces, ignore_index=True)
    region = scored["wb_region"].astype("string").str.strip().map(WB_REGION_ZH)
    scored["region"] = region.fillna("未分区")
    scored["net_inflow_pct"] = scored["net_migration_rate_per_1000"] / 10
    return scored


def attractiveness_scatter(
    year_frame: pd.DataFrame,
    year: int,
    score_column: str,
    score_name: str,
    network_column: str,
    student_column: str,
    network_label: str,
    student_label: str,
) -> go.Figure:
    figure = px.scatter(
        year_frame.dropna(subset=[score_column]),
        x=score_column,
        y="net_inflow_pct",
        color="region",
        color_discrete_map=REGION_COLORS,
        hover_name="country_name",
        custom_data=["z_log_gdp", "z_hdi", network_column, student_column],
    )
    figure.update_traces(
        marker=dict(size=12, line=dict(width=0.5, color="#0e1117"), opacity=0.88),
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            f"{score_name}：%{{x:.2f}}<br>"
            "净流入占比：%{y:.2f}%<br>"
            "人均 GDP：%{customdata[0]:.2f}<br>"
            "HDI：%{customdata[1]:.2f}<br>"
            f"{network_label}：%{{customdata[2]:.2f}}<br>"
            f"{student_label}：%{{customdata[3]:.2f}}"
            "<extra></extra>"
        ),
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        font=dict(family=FONT, size=15, color="#f0f3f6"),
        title=dict(
            text=f"{year} 年{score_name}与净流入占比<br><sup>四项等权，缺 GTCI</sup>",
            font=dict(size=22, color="#f8fafc"),
            x=0.01,
            xanchor="left",
        ),
        xaxis=dict(title=f"{score_name}（当年标准化后相加）", gridcolor="#2a3140", zerolinecolor="#64748b"),
        yaxis=dict(title="净流入占比（%）", gridcolor="#2a3140", zerolinecolor="#64748b"),
        legend=dict(title="地区", orientation="h", yanchor="top", y=-0.22, x=0, font=dict(size=12)),
        margin=dict(l=70, r=24, t=78, b=120),
        height=640,
    )
    return figure


@st.cache_data
def fit_net_migration() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """OLS of the published net-migration rate on the available attractiveness dimensions.

    GTCI is omitted because no bulk score file was ingested. Predictors are
    standardized inside the pooled estimation sample. Students stay in their own table
    and are joined on ISO3 and year only for this regression.
    """
    frame = analysis_sample()
    frame["z_log_gdp"] = _zscore(np.log(frame["gdp_pc_current_usd"]))
    frame["z_hdi"] = _zscore(frame["hdi"])
    frame["z_log_emigrant"] = _zscore(np.log(frame["emigrant_stock_persons"]))
    frame["z_log_students"] = _zscore(np.log(frame["inbound_intl_students"]))
    design = sm.add_constant(frame.loc[:, PREDICTORS], has_constant="add")
    fitted = sm.OLS(frame["net_migration_rate_per_1000"], design).fit()
    frame["fitted"] = fitted.fittedvalues
    frame["residual"] = fitted.resid
    coefficients = _coefficient_frame(fitted)
    coefficients.attrs["n"] = int(fitted.nobs)
    coefficients.attrs["r2"] = float(fitted.rsquared)
    coefficients.attrs["r2_adj"] = float(fitted.rsquared_adj)
    coefficients.attrs["countries"] = int(frame["iso3"].nunique())
    coefficients.attrs["year_min"] = int(frame["year"].min())
    coefficients.attrs["year_max"] = int(frame["year"].max())
    vif = _vif_frame(design)
    comparisons = {}
    for dropped, label in (("z_hdi", "去掉 HDI"), ("z_log_gdp", "去掉人均 GDP")):
        columns = [name for name in PREDICTORS if name != dropped]
        reduced_design = sm.add_constant(frame.loc[:, columns], has_constant="add")
        reduced = sm.OLS(frame["net_migration_rate_per_1000"], reduced_design).fit()
        reduced_table = _coefficient_frame(reduced)
        reduced_table.attrs["r2"] = float(reduced.rsquared)
        reduced_table.attrs["r2_adj"] = float(reduced.rsquared_adj)
        comparisons[label] = reduced_table
    return frame, coefficients, vif, comparisons


def _coefficient_frame(fitted) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "变量": [PREDICTOR_LABELS[name] for name in fitted.params.index],
            "系数": fitted.params.to_numpy(),
            "标准误": fitted.bse.to_numpy(),
            "t": fitted.tvalues.to_numpy(),
            "p值": fitted.pvalues.to_numpy(),
        }
    )


def _vif_frame(design: pd.DataFrame) -> pd.DataFrame:
    matrix = design.to_numpy(dtype=float)
    rows = []
    for index, name in enumerate(design.columns):
        if name == "const":
            continue
        rows.append({"变量": PREDICTOR_LABELS[name], "VIF": float(variance_inflation_factor(matrix, index))})
    return pd.DataFrame(rows)


def text_table(frame: pd.DataFrame) -> None:
    """Render an HTML table so the numbers stay selectable in a screenshot."""
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    st.table(display)


def regression_figure(sample: pd.DataFrame) -> go.Figure:
    labeled = sample.loc[sample["residual"].abs().nlargest(8).index].copy()
    labeled["label"] = labeled["country_name"] + " " + labeled["year"].astype(str)
    low = float(min(sample["fitted"].min(), sample["net_migration_rate_per_1000"].min()))
    high = float(max(sample["fitted"].max(), sample["net_migration_rate_per_1000"].max()))
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=sample["fitted"],
            y=sample["net_migration_rate_per_1000"],
            mode="markers",
            name="国家-年",
            marker=dict(size=9, color="#4C9AFF", opacity=0.75, line=dict(width=0.4, color="#0e1117")),
            customdata=np.stack(
                [sample["country_name"], sample["year"], sample["residual"]],
                axis=1,
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "年份：%{customdata[1]}<br>"
                "拟合值：%{x:.2f}<br>"
                "实际净迁移率：%{y:.2f}<br>"
                "残差：%{customdata[2]:.2f}"
                "<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="拟合线",
            line=dict(color="#F5C451", width=2),
            hovertemplate="拟合值 = 实际值<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=labeled["fitted"],
            y=labeled["net_migration_rate_per_1000"],
            mode="text",
            text=labeled["label"],
            textposition="top center",
            name="绝对残差最大的 8 个点",
            textfont=dict(family=FONT, size=12, color="#f8fafc"),
            hoverinfo="skip",
        )
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        font=dict(family=FONT, size=16, color="#f0f3f6"),
        title=dict(
            text="净迁移率：实际值与 OLS 拟合值<br><sup>标签为绝对残差最大的国家-年</sup>",
            font=dict(size=24, color="#f8fafc"),
            x=0.01,
            xanchor="left",
        ),
        xaxis=dict(title="拟合净迁移率（每千人）", gridcolor="#2a3140", zerolinecolor="#64748b"),
        yaxis=dict(title="实际净迁移率（每千人）", gridcolor="#2a3140", zerolinecolor="#64748b"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
        margin=dict(l=80, r=30, t=88, b=110),
        height=720,
    )
    return figure


@st.cache_data
def load_policy_events() -> pd.DataFrame:
    """Read policy events, including official rows appended through 2026-12-03."""
    frame = pd.read_parquet(POLICY_PATH)
    frame["year"] = frame["year"].astype(int)
    frame["difficulty_delta"] = frame["difficulty_delta"].astype(int)
    return frame


def difficulty_path(events: pd.DataFrame, year_min: int = 1990, year_max: int = 2024) -> pd.DataFrame:
    """Turn supplied deltas into a 0-100 index without changing the source values.

    The index starts at 50, adds each year's delta sum, and is clipped to 0-100.
    Events before year_min still move the level that the chart starts from.
    No visa-refusal or points-threshold series is applied.
    """
    yearly = events.groupby("year")["difficulty_delta"].sum()
    first_event = int(yearly.index.min()) if len(yearly) else year_min
    last_year = max(year_max, int(yearly.index.max()) if len(yearly) else year_max)
    level = DIFFICULTY_BASELINE
    rows = []
    for year in range(min(first_event, year_min), last_year + 1):
        delta = int(yearly.get(year, 0))
        level += delta
        rows.append(
            {
                "year": year,
                "year_delta": delta,
                "cumulative_delta": level - DIFFICULTY_BASELINE,
                "raw_level": level,
                "difficulty_index": int(min(100, max(0, level))),
                "clipped": level < 0 or level > 100,
            }
        )
    path = pd.DataFrame(rows)
    return path.loc[path["year"].ge(year_min)].reset_index(drop=True)


def timeline_figure(
    country_name: str,
    migration: pd.DataFrame,
    events: pd.DataFrame,
    index: pd.DataFrame,
) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=index["year"],
            y=index["difficulty_index"],
            name="显示指数（0–100）",
            mode="lines",
            fill="tozeroy",
            line=dict(color="#F5C451", width=2),
            fillcolor="rgba(245, 196, 81, 0.28)",
            yaxis="y2",
            customdata=index["raw_level"],
            hovertemplate="年份：%{x}<br>显示指数：%{y}<br>未截断累加：%{customdata:.0f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=index["year"],
            y=index["raw_level"],
            name="未截断累加",
            mode="lines",
            line=dict(color="#E879F9", width=2, dash="dash"),
            yaxis="y2",
            hovertemplate="年份：%{x}<br>未截断累加：%{y:.0f}<extra></extra>",
        )
    )
    clipped = index.loc[index["clipped"]]
    if len(clipped):
        figure.add_trace(
            go.Scatter(
                x=clipped["year"],
                y=clipped["difficulty_index"],
                name="触及边界的年份",
                mode="markers",
                marker=dict(size=9, color="#FB7185", symbol="diamond"),
                customdata=clipped["raw_level"],
                yaxis="y2",
                hovertemplate="年份：%{x}<br>显示指数：%{y}<br>未截断累加：%{customdata:.0f}<extra></extra>",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=migration["year"],
            y=migration["net_migration_wpp_persons"],
            name="净流入",
            mode="lines+markers",
            line=dict(color="#4C9AFF", width=2.5),
            marker=dict(size=5),
            hovertemplate="年份：%{x}<br>净流入：%{y:,.0f} 人<extra></extra>",
        )
    )
    visible_events = events.loc[events["year"].between(int(index["year"].min()), int(index["year"].max()))]
    if len(visible_events):
        event_level = visible_events.merge(index[["year", "difficulty_index"]], on="year", how="left")
        figure.add_trace(
            go.Scatter(
                x=event_level["year"],
                y=event_level["difficulty_index"],
                name="政策事件",
                mode="markers",
                marker=dict(size=11, color="#FF7A59", symbol="line-ns", line=dict(width=2, color="#FF7A59")),
                customdata=np.stack(
                    [event_level["event"], event_level["difficulty_delta"], event_level["policy_type"]],
                    axis=1,
                ),
                yaxis="y2",
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "年份：%{x}<br>"
                    "类型：%{customdata[2]}<br>"
                    "难度变化：%{customdata[1]:+d}"
                    "<extra></extra>"
                ),
            )
        )
        for year in sorted(visible_events["year"].unique()):
            figure.add_vline(x=year, line_width=1, line_dash="dot", line_color="rgba(255, 122, 89, 0.75)")
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        font=dict(family=FONT, size=16, color="#f0f3f6"),
        title=dict(
            text=f"{country_name}：净流入与移民难度<br><sup>竖线为政策事件，难度指数未做拒签率校准</sup>",
            font=dict(size=24, color="#f8fafc"),
            x=0.01,
            xanchor="left",
        ),
        xaxis=dict(title="年份", gridcolor="#2a3140", dtick=5),
        yaxis=dict(title="净流入（人）", gridcolor="#2a3140", zerolinecolor="#64748b"),
        yaxis2=dict(
            title="难度累加（起点 50）",
            overlaying="y",
            side="right",
            range=[
                min(0.0, float(index["raw_level"].min())) - 5,
                max(100.0, float(index["raw_level"].max())) + 5,
            ],
            showgrid=False,
        ),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
        margin=dict(l=90, r=90, t=88, b=110),
        height=720,
        hovermode="x unified",
    )
    return figure


@st.cache_data
def inflow_rankings(include_projection: bool) -> pd.DataFrame:
    """Rank countries by cumulative net inflow and by mean annual inflow share.

    The default window is the 1990-2023 estimate period. The 2024 medium
    projection is included only when requested. The share is the mean of the
    published per-1,000 rate divided by 10.
    """
    frame = pd.read_parquet(
        MASTER_PATH,
        columns=[
            "iso3",
            "country_name",
            "year",
            "wpp_period",
            "population_wpp_persons",
            "net_migration_wpp_persons",
            "net_migration_rate_per_1000",
        ],
    )
    last_year = 2024 if include_projection else 2023
    frame = frame.loc[frame["year"].between(1990, last_year)]
    if not include_projection:
        frame = frame.loc[frame["wpp_period"].eq("estimate")]
    frame = frame.dropna(subset=["net_migration_wpp_persons", "net_migration_rate_per_1000"])
    ranked = (
        frame.groupby(["iso3", "country_name"], as_index=False)
        .agg(
            years=("year", "nunique"),
            mean_population=("population_wpp_persons", "mean"),
            net_inflow_persons=("net_migration_wpp_persons", "sum"),
            net_inflow_pct=("net_migration_rate_per_1000", "mean"),
        )
    )
    ranked = ranked.loc[ranked["years"].ge(30)].copy()
    ranked["net_inflow_pct"] = ranked["net_inflow_pct"] / 10
    return ranked


def ranking_figure(top: pd.DataFrame, value: str, title: str, axis_title: str, number_format: str) -> go.Figure:
    ordered = top.sort_values(value, ascending=True)
    figure = go.Figure(
        go.Bar(
            x=ordered[value],
            y=ordered["country_name"],
            orientation="h",
            marker=dict(color="#4C9AFF"),
            hovertemplate="%{y}<br>" + number_format + "<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        font=dict(family=FONT, size=15, color="#f0f3f6"),
        title=dict(text=title, font=dict(size=22, color="#f8fafc"), x=0.01, xanchor="left"),
        xaxis=dict(title=axis_title, gridcolor="#2a3140"),
        yaxis=dict(title=""),
        margin=dict(l=20, r=24, t=64, b=56),
        height=640,
    )
    return figure


@st.cache_data
def load_refugees() -> pd.DataFrame:
    frame = pd.read_parquet(REFUGEE_PATH)
    frame["year"] = frame["year"].astype(int)
    return frame


def refugee_figure(country_name: str, country_frame: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    colors = ["#4C9AFF", "#F5C451", "#36D6A5", "#FF7A59", "#C084FC", "#F472B6", "#67E8F9"]
    for (column, label), color in zip(REFUGEE_MEASURES, colors, strict=True):
        figure.add_trace(
            go.Scatter(
                x=country_frame["year"],
                y=country_frame[column],
                name=label,
                mode="lines",
                line=dict(color=color, width=2),
                hovertemplate=f"{label}：%{{y:,.0f}} 人<extra></extra>",
            )
        )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        font=dict(family=FONT, size=15, color="#f0f3f6"),
        title=dict(
            text=f"{country_name}：联合国难民署人口<br><sup>与净流入、留学生分表</sup>",
            font=dict(size=24, color="#f8fafc"),
            x=0.01,
            xanchor="left",
        ),
        xaxis=dict(title="年份", gridcolor="#2a3140", dtick=5),
        yaxis=dict(title="人数", gridcolor="#2a3140"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
        margin=dict(l=80, r=30, t=88, b=120),
        height=680,
    )
    return figure


def main() -> None:
    st.set_page_config(
        page_title="高净流入国家的吸引力与移民难度",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("高净流入国家的吸引力与移民难度")
    page = st.sidebar.radio(
        "分析",
        ["净流入与吸引力", "净流入排名", "吸引力得分", "回归", "政策时间线", "难民"],
    )

    if page == "净流入与吸引力":
        frame = load_bubble_frame()
        metric = st.radio(
            "纵轴",
            ["人均 GDP（现价美元）", "人均 GDP（PPP）", "失业率"],
            horizontal=True,
        )
        metric_column = {
            "人均 GDP（现价美元）": "gdp_pc_current_usd",
            "人均 GDP（PPP）": "gdp_pc_ppp_current_usd",
            "失业率": "unemployment_pct",
        }[metric]
        plotted = frame.dropna(subset=[metric_column])
        if metric != "失业率":
            plotted = plotted.loc[plotted[metric_column].gt(0)]
        years = sorted(int(year) for year in plotted["year"].unique())
        year = st.select_slider("年份", options=years, value=years[-1])
        year_frame = plotted.loc[plotted["year"].eq(year)]
        st.plotly_chart(
            bubble_figure(year_frame, year, metric_column, metric, log_y=metric != "失业率"),
            width="stretch",
        )
        st.caption(
            f"{year} 年有 {len(year_frame)} 个国家同时具备净流入、{metric}和移民存量。"
            "横轴由联合国 WPP 公布的每千人净迁移率除以 10 得到，表示净迁移占年中人口的百分比。"
            "气泡面积是联合国移民存量，只在 1990、1995、2000、2005、2010、2015、2020、2024 有公布值。"
            "人均 GDP 与购买力平价来自世界银行，失业率也来自世界银行。2024 年的净流入是 WPP 中方案预测。"
        )

    elif page == "净流入排名":
        include_projection = st.toggle("计入 2024 年中方案预测", value=False)
        population_floor = st.toggle("只看年均年中人口不少于 100 万", value=False)
        rankings = inflow_rankings(include_projection)
        if population_floor:
            rankings = rankings.loc[rankings["mean_population"].ge(POPULATION_FLOOR)]
        by_persons = rankings.nlargest(15, "net_inflow_persons")
        by_share = rankings.nlargest(15, "net_inflow_pct")
        window = "1990–2024" if include_projection else "1990–2023"
        persons_col, share_col = st.columns(2)
        with persons_col:
            st.plotly_chart(
                ranking_figure(
                    by_persons,
                    "net_inflow_persons",
                    f"{window} 累计净流入 Top 15",
                    "累计净流入（人）",
                    "%{x:,.0f} 人",
                ),
                width="stretch",
            )
        with share_col:
            st.plotly_chart(
                ranking_figure(
                    by_share,
                    "net_inflow_pct",
                    f"{window} 年均净流入占比 Top 15",
                    "年均净流入占比（%）",
                    "%{x:.2f}%",
                ),
                width="stretch",
            )
        floor_note = "已限定年均年中人口不少于 100 万。" if population_floor else "包含所有达到年份要求的国家或地区。"
        projection_note = "2024 年中方案预测已计入。" if include_projection else "2024 年中方案预测未计入。"
        st.caption(
            f"累计净流入是 WPP 年净迁移人数在 {window} 的合计。"
            "年均净流入占比是公布的每千人净迁移率的平均值再除以 10。"
            f"只保留至少有 30 个年份数据的国家或地区。{projection_note}{floor_note}"
        )

    elif page == "吸引力得分":
        scored = attractiveness_scores()
        score_years = sorted(int(year) for year in scored["year"].unique())
        score_year = st.select_slider("得分年份", options=score_years, value=score_years[-1])
        score_mode = st.radio("散点图使用", ["规模得分", "强度得分"], horizontal=True)
        score_year_frame = scored.loc[scored["year"].eq(score_year)]
        scale_col, intensity_col = st.columns(2)
        with scale_col:
            st.plotly_chart(
                ranking_figure(
                    score_year_frame.nlargest(15, "attractiveness"),
                    "attractiveness",
                    f"{score_year} 年规模得分 Top 15",
                    "规模 z 分数之和",
                    "%{x:.2f}",
                ),
                width="stretch",
            )
        with intensity_col:
            st.plotly_chart(
                ranking_figure(
                    score_year_frame.dropna(subset=["attractiveness_intensity"]).nlargest(15, "attractiveness_intensity"),
                    "attractiveness_intensity",
                    f"{score_year} 年强度得分 Top 15",
                    "强度 z 分数之和",
                    "%{x:.2f}",
                ),
                width="stretch",
            )
        if score_mode == "规模得分":
            scatter = attractiveness_scatter(
                score_year_frame,
                score_year,
                "attractiveness",
                "规模得分",
                "z_log_emigrant",
                "z_log_students",
                "侨民存量",
                "入境留学生",
            )
        else:
            scatter = attractiveness_scatter(
                score_year_frame,
                score_year,
                "attractiveness_intensity",
                "强度得分",
                "z_emigrant_per_1000",
                "z_students_per_1000",
                "每千人侨民",
                "每千人留学生",
            )
        st.plotly_chart(scatter, width="stretch")
        intensity_count = int(score_year_frame["attractiveness_intensity"].notna().sum())
        st.caption(
            f"{score_year} 年有 {len(score_year_frame)} 个国家四项数据齐全，其中 {intensity_count} 个能计算强度得分。"
            "规模得分是 z(对数人均 GDP) + z(HDI) + z(对数侨民存量) + z(对数入境留学生)。"
            "强度得分把后两项换成 z(每千人侨民) 和 z(每千人留学生)，人口用 WPP 年中人口。"
            "两项都在当年截面上标准化，四项等权。侨民和留学生仍在各自的表里，按 ISO3 和年份连接。"
            "GTCI 没有可下载的官方分数表，所以没有第五项，也没有用其他数字代替。"
        )

    elif page == "回归":
        sample, coefficients, vif, comparisons = fit_net_migration()
        st.subheader("完整模型")
        text_table(coefficients)
        vif_col, drop_hdi_col, drop_gdp_col = st.columns(3)
        with vif_col:
            st.subheader("方差膨胀因子")
            text_table(vif)
        with drop_hdi_col:
            st.subheader("去掉 HDI")
            text_table(comparisons["去掉 HDI"])
        with drop_gdp_col:
            st.subheader("去掉人均 GDP")
            text_table(comparisons["去掉人均 GDP"])
        st.plotly_chart(regression_figure(sample), width="stretch")
        gdp_vif = float(vif.loc[vif["变量"].str.startswith("人均 GDP"), "VIF"].iloc[0])
        hdi_vif = float(vif.loc[vif["变量"].str.startswith("人类发展指数"), "VIF"].iloc[0])
        gdp_alone = comparisons["去掉 HDI"].loc[comparisons["去掉 HDI"]["变量"].str.startswith("人均 GDP"), "系数"].iloc[0]
        hdi_alone = comparisons["去掉人均 GDP"].loc[
            comparisons["去掉人均 GDP"]["变量"].str.startswith("人类发展指数"), "系数"
        ].iloc[0]
        st.caption(
            f"样本 {int(coefficients.attrs['n'])} 个国家-年，"
            f"{coefficients.attrs['countries']} 个国家，"
            f"{coefficients.attrs['year_min']}–{coefficients.attrs['year_max']} 年估计期。"
            f"完整模型 R² = {coefficients.attrs['r2']:.3f}，调整 R² = {coefficients.attrs['r2_adj']:.3f}。"
            f"去掉 HDI 后 R² = {comparisons['去掉 HDI'].attrs['r2']:.3f}，"
            f"去掉人均 GDP 后 R² = {comparisons['去掉人均 GDP'].attrs['r2']:.3f}。"
            "因变量是 WPP 公布的每千人净迁移率。四个解释变量在全样本内标准化，和吸引力页的当年标准化不是同一组 z 分数。"
            f"人均 GDP 与 HDI 的 VIF 分别是 {gdp_vif:.2f} 和 {hdi_vif:.2f}。"
            f"去掉 HDI 后，人均 GDP 的系数是 {gdp_alone:.3f}；去掉人均 GDP 后，HDI 的系数是 {hdi_alone:.3f}。"
            "完整模型里 HDI 的负号出现在控制人均 GDP 之后，要和这两个对照一起看。"
            "侨民存量来自联合国来源国存量，入境留学生来自 UNESCO，二者按 ISO3 和年份连接。"
            "GTCI 没有进入回归，因为没有可下载的官方分数表。2024 年中方案预测未进入样本。"
        )

    elif page == "政策时间线":
        policy = load_policy_events()
        names = (
            pd.read_parquet(MASTER_PATH, columns=["iso3", "country_name"])
            .drop_duplicates("iso3")
            .set_index("iso3")["country_name"]
        )
        options = sorted(policy["country_iso3"].unique())
        selected = st.selectbox(
            "国家",
            options=options,
            index=options.index("USA") if "USA" in options else 0,
            format_func=lambda code: f"{names.get(code, code)}（{code}）",
        )
        country_events = policy.loc[policy["country_iso3"].eq(selected)].sort_values(["year"])
        country_name = str(names.get(selected, selected))
        migration = pd.read_parquet(
            MASTER_PATH,
            columns=["iso3", "year", "net_migration_wpp_persons", "wpp_period"],
        )
        migration = migration.loc[migration["iso3"].eq(selected)].sort_values("year")
        index = difficulty_path(country_events)
        st.plotly_chart(timeline_figure(country_name, migration, country_events, index), width="stretch")
        clipped_years = [int(year) for year in index.loc[index["clipped"], "year"]]
        if not clipped_years:
            clip_note = "这段时期的累加结果没有超出 0–100。"
        elif clipped_years == list(range(clipped_years[0], clipped_years[-1] + 1)):
            clip_note = f"指数在 {clipped_years[0]}–{clipped_years[-1]} 年触及 0 或 100 的边界。"
        else:
            clip_note = "指数在 " + "、".join(str(year) for year in clipped_years) + " 年触及 0 或 100 的边界。"
        st.caption(
            "净流入是 WPP 的年净迁移人数，2024 年为中方案预测。"
            "难度从 50 起，按所给 difficulty_delta 逐年累加，同年多条事件先相加再计入。"
            "金色面积是限制在 0–100 后的显示指数，紫色虚线是未截断累加，菱形标出触及边界的年份。"
            "1990 年以前的事件不单独画竖线，但已经计入 1990 年的起点。原始 delta 没有被改写。"
            "OECD 签证拒签率和积分门槛没有入库，所以这里没有做校准。"
            "原有 difficulty_delta 没有改写。2025 年至 2026 年 12 月 3 日追加的事件来自各国官网，正数表示收紧，负数表示放宽，0 表示方向混合或门槛维持不变。"
            "净流入仍只画到 WPP 2024 年。新加坡已宣布、2027 年 1 月 1 日才生效的起薪上调没有计入。"
            + clip_note
        )
        event_table = country_events[["year", "event", "policy_type", "difficulty_delta", "source_url"]].rename(
            columns={
                "year": "年份",
                "event": "事件",
                "policy_type": "类型",
                "difficulty_delta": "难度变化",
                "source_url": "来源",
            }
        )
        text_table(event_table)

    else:
        refugees = load_refugees()
        options = sorted(refugees["iso3"].unique())
        names = refugees.drop_duplicates("iso3").set_index("iso3")["country_name"]
        selected = st.selectbox(
            "国家或地区",
            options=options,
            index=options.index("DEU") if "DEU" in options else 0,
            format_func=lambda code: f"{names.get(code, code)}（{code}）",
        )
        country_frame = refugees.loc[refugees["iso3"].eq(selected)].sort_values("year")
        country_name = str(names.get(selected, selected))
        st.plotly_chart(refugee_figure(country_name, country_frame), width="stretch")
        latest = country_frame.iloc[-1]
        latest_values = []
        for column, _label in REFUGEE_MEASURES:
            value = latest[column]
            latest_values.append("" if pd.isna(value) else f"{value:,.0f}")
        latest_table = pd.DataFrame(
            {"指标": [label for _, label in REFUGEE_MEASURES], str(int(latest["year"])) + " 年人数": latest_values}
        )
        text_table(latest_table)
        st.caption(
            "本页只读取 UNHCR 难民表。难民、寻求庇护者和境内流离失所者没有并入净流入，也没有与 UNESCO 留学生或 OECD 工作类永久移民相加。"
            "官方公布的 0 保持为 0，缺失保持为空。"
        )


if __name__ == "__main__":
    main()
