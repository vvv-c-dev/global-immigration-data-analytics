"""Interactive shell for net-inflow attractiveness.

Tab 1 draws the bubble chart. Tab 3 fits the net-migration regression.
The policy-timeline tab is still a placeholder.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st

ROOT = Path(__file__).resolve().parent
MASTER_PATH = ROOT / "data" / "processed" / "master.parquet"
SKILLED_PATH = ROOT / "data" / "processed" / "skilled_migration.parquet"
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
            "migrant_stock_persons": frame["migrant_stock_persons"],
            # Published CNMR is per 1,000 population. Dividing by 10 expresses it as a percent.
            "net_inflow_pct": frame["net_migration_rate_per_1000"] / 10,
            "wpp_period": frame["wpp_period"],
        }
    )
    out = out.dropna(subset=["gdp_pc_current_usd", "migrant_stock_persons", "net_inflow_pct"])
    out = out.loc[out["migrant_stock_persons"].gt(0) & out["gdp_pc_current_usd"].gt(0)]
    return out.sort_values(["year", "country_name"]).reset_index(drop=True)


def bubble_figure(year_frame: pd.DataFrame, year: int) -> "px.Figure":
    period = year_frame["wpp_period"].dropna().unique()
    period_note = "中方案预测" if "medium_projection" in set(period) else "估计"
    figure = px.scatter(
        year_frame,
        x="net_inflow_pct",
        y="gdp_pc_current_usd",
        size="migrant_stock_persons",
        color="region",
        color_discrete_map=REGION_COLORS,
        hover_name="country_name",
        custom_data=["year", "migrant_stock_persons", "net_inflow_pct", "gdp_pc_current_usd"],
        size_max=62,
        log_y=True,
    )
    figure.update_traces(
        marker=dict(line=dict(width=0.6, color="#0e1117"), opacity=0.88),
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "年份：%{customdata[0]}<br>"
            "地区：%{fullData.name}<br>"
            "净流入占比：%{customdata[2]:.2f}%<br>"
            "人均 GDP：%{customdata[3]:,.0f} 美元<br>"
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
            text=f"{year} 年净流入占比与人均 GDP<br><sup>{period_note}</sup>",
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
            title="人均 GDP（现价美元，对数轴）",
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
def fit_net_migration() -> tuple[pd.DataFrame, pd.DataFrame]:
    """OLS of the published net-migration rate on the available attractiveness dimensions.

    GTCI is omitted because no bulk score file was ingested. Predictors are
    standardized inside the estimation sample. Students stay in their own table
    and are joined here on ISO3 and year only for this regression.
    """
    master = pd.read_parquet(MASTER_PATH)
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
    frame["z_log_gdp"] = _zscore(np.log(frame["gdp_pc_current_usd"]))
    frame["z_hdi"] = _zscore(frame["hdi"])
    frame["z_log_emigrant"] = _zscore(np.log(frame["emigrant_stock_persons"]))
    frame["z_log_students"] = _zscore(np.log(frame["inbound_intl_students"]))
    design = sm.add_constant(frame.loc[:, PREDICTORS], has_constant="add")
    fitted = sm.OLS(frame["net_migration_rate_per_1000"], design).fit()
    frame["fitted"] = fitted.fittedvalues
    frame["residual"] = fitted.resid
    coefficients = pd.DataFrame(
        {
            "变量": [PREDICTOR_LABELS[name] for name in fitted.params.index],
            "系数": fitted.params.to_numpy(),
            "标准误": fitted.bse.to_numpy(),
            "t": fitted.tvalues.to_numpy(),
            "p值": fitted.pvalues.to_numpy(),
        }
    )
    coefficients.attrs["n"] = int(fitted.nobs)
    coefficients.attrs["r2"] = float(fitted.rsquared)
    coefficients.attrs["r2_adj"] = float(fitted.rsquared_adj)
    coefficients.attrs["countries"] = int(frame["iso3"].nunique())
    coefficients.attrs["year_min"] = int(frame["year"].min())
    coefficients.attrs["year_max"] = int(frame["year"].max())
    return frame, coefficients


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


def main() -> None:
    st.set_page_config(
        page_title="高净流入国家的吸引力与移民难度",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.title("高净流入国家的吸引力与移民难度")
    bubble_tab, regression_tab, timeline_tab = st.tabs(["净流入与吸引力", "回归", "政策时间线"])

    with bubble_tab:
        frame = load_bubble_frame()
        years = sorted(int(year) for year in frame["year"].unique())
        year = st.select_slider("年份", options=years, value=years[-1])
        year_frame = frame.loc[frame["year"].eq(year)]
        st.plotly_chart(bubble_figure(year_frame, year), width="stretch")
        st.caption(
            f"{year} 年有 {len(year_frame)} 个国家同时具备净流入、人均 GDP 和移民存量。"
            "横轴由联合国 WPP 公布的每千人净迁移率除以 10 得到，表示净迁移占年中人口的百分比。"
            "气泡面积是联合国移民存量，只在 1990、1995、2000、2005、2010、2015、2020、2024 有公布值。"
            "2024 年的净流入是 WPP 中方案预测。"
        )

    with regression_tab:
        sample, coefficients = fit_net_migration()
        st.plotly_chart(regression_figure(sample), width="stretch")
        st.caption(
            f"样本 {int(coefficients.attrs['n'])} 个国家-年，"
            f"{coefficients.attrs['countries']} 个国家，"
            f"{coefficients.attrs['year_min']}–{coefficients.attrs['year_max']} 年估计期。"
            f"R² = {coefficients.attrs['r2']:.3f}，调整 R² = {coefficients.attrs['r2_adj']:.3f}。"
            "因变量是 WPP 公布的每千人净迁移率。四个解释变量在样本内标准化。"
            "侨民存量来自联合国来源国存量，入境留学生来自 UNESCO，二者按 ISO3 和年份连接。"
            "GTCI 没有进入回归，因为没有可下载的官方分数表。2024 年中方案预测未进入样本。"
        )
        display = coefficients.copy()
        for column in ("系数", "标准误", "t", "p值"):
            display[column] = display[column].map(lambda value: f"{value:.3f}")
        st.dataframe(display, width="stretch", hide_index=True)

    with timeline_tab:
        st.info("政策时间线还没做。下一步画净流入折线、政策事件竖线和难度指数面积。")


if __name__ == "__main__":
    main()
