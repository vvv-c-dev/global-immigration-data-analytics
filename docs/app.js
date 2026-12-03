const COLORS = {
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
};
const METRICS = {
  gdp: { field: "gdp_pc_current_usd", label: "人均 GDP（现价美元）", log: true },
  ppp: { field: "gdp_pc_ppp_current_usd", label: "人均 GDP（PPP）", log: true },
  unemployment: { field: "unemployment_pct", label: "失业率", log: false },
};
const REFUGEE_FIELDS = ["refugees", "asylum_seekers", "returned_refugees", "idps", "returned_idps", "stateless", "ooc"];
const REFUGEE_COLORS = ["#4C9AFF", "#F5C451", "#36D6A5", "#FF7A59", "#C084FC", "#F472B6", "#67E8F9"];
const baseLayout = {
  paper_bgcolor: "#0e1117",
  plot_bgcolor: "#161b22",
  font: { family: "Microsoft YaHei, Segoe UI, sans-serif", color: "#f0f3f6", size: 15 },
  margin: { l: 90, r: 40, t: 72, b: 80 },
  legend: { orientation: "h", y: -0.18 },
};

let DATA = null;

function layout(extra) {
  return Object.assign({}, baseLayout, extra, {
    xaxis: Object.assign({ gridcolor: "#2a3140", zerolinecolor: "#64748b" }, extra.xaxis),
    yaxis: Object.assign({ gridcolor: "#2a3140", zerolinecolor: "#64748b" }, extra.yaxis),
  });
}

function draw(id, traces, figureLayout) {
  Plotly.react(id, traces, figureLayout, { responsive: true, displayModeBar: false });
}

function htmlTable(rows) {
  const columns = Object.keys(rows[0]);
  const head = columns.map((column) => `<th>${column}</th>`).join("");
  const body = rows.map((row) => `<tr>${columns.map((column) => `<td>${row[column] ?? ""}</td>`).join("")}</tr>`).join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function topBars(rows, value, title, axis) {
  const ordered = [...rows].sort((a, b) => a[value] - b[value]);
  return [{
    type: "bar",
    orientation: "h",
    x: ordered.map((row) => row[value]),
    y: ordered.map((row) => row.country_name),
    marker: { color: "#4C9AFF" },
    hovertemplate: "%{y}<br>%{x}<extra></extra>",
  }];
}

function bubbleRows() {
  const metric = METRICS[document.querySelector("input[name=metric]:checked").value];
  const years = [...new Set(DATA.bubble.filter((row) => usable(row, metric)).map((row) => row.year))].sort((a, b) => a - b);
  const slider = document.querySelector("#bubble-year");
  slider.max = String(years.length - 1);
  if (Number(slider.value) > years.length - 1) slider.value = String(years.length - 1);
  const year = years[Number(slider.value)];
  document.querySelector("#bubble-year-label").textContent = year;
  const rows = DATA.bubble.filter((row) => row.year === year && usable(row, metric));
  const regions = [...new Set(rows.map((row) => row.region))];
  const maxStock = Math.max(...rows.map((row) => row.migrant_stock_persons));
  const traces = regions.map((region) => {
    const group = rows.filter((row) => row.region === region);
    return {
      type: "scatter",
      mode: "markers",
      name: region,
      x: group.map((row) => row.net_inflow_pct),
      y: group.map((row) => row[metric.field]),
      text: group.map((row) => row.country_name),
      marker: {
        size: group.map((row) => row.migrant_stock_persons),
        sizemode: "area",
        sizeref: (2 * maxStock) / (62 * 62),
        sizemin: 4,
        color: COLORS[region] || "#94A3B8",
        line: { width: 0.6, color: "#0e1117" },
        opacity: 0.88,
      },
      hovertemplate: "<b>%{text}</b><br>净流入占比：%{x:.2f}%<br>" + metric.label + "：%{y:,.2f}<extra></extra>",
    };
  });
  const period = rows.some((row) => row.wpp_period === "medium_projection") ? "中方案预测" : "估计";
  draw("bubble-plot", traces, layout({
    title: { text: `${year} 年净流入占比与${metric.label}<br><sup>${period}</sup>` },
    height: 720,
    xaxis: { title: "净流入占比（占年中人口的百分比）" },
    yaxis: { title: metric.label + (metric.log ? "，对数轴" : ""), type: metric.log ? "log" : "linear" },
  }));
  document.querySelector("#bubble-note").textContent =
    `${year} 年有 ${rows.length} 个国家同时具备净流入、${metric.label}和移民存量。横轴由联合国 WPP 公布的每千人净迁移率除以 10 得到。气泡面积是联合国移民存量。人均 GDP、购买力平价和失业率来自世界银行。2024 年的净流入是 WPP 中方案预测。`;
}

function usable(row, metric) {
  const value = row[metric.field];
  if (value === null || value === undefined) return false;
  return metric.log ? value > 0 : true;
}

function ranking() {
  const includeProjection = document.querySelector("#include-projection").checked;
  const floor = document.querySelector("#population-floor").checked;
  const windowLabel = includeProjection ? "1990–2024" : "1990–2023";
  const key = includeProjection ? "1990-2024" : "1990-2023";
  let rows = DATA.rankings[key];
  if (floor) rows = rows.filter((row) => row.mean_population >= DATA.population_floor);
  const persons = [...rows].sort((a, b) => b.net_inflow_persons - a.net_inflow_persons).slice(0, 15);
  const share = [...rows].sort((a, b) => b.net_inflow_pct - a.net_inflow_pct).slice(0, 15);
  draw("rank-persons", topBars(persons, "net_inflow_persons"), layout({
    title: { text: `${windowLabel} 累计净流入 Top 15` },
    height: 640,
    xaxis: { title: "累计净流入（人）" },
    yaxis: { title: "" },
    margin: { l: 160, r: 24, t: 64, b: 56 },
  }));
  draw("rank-share", topBars(share, "net_inflow_pct"), layout({
    title: { text: `${windowLabel} 年均净流入占比 Top 15` },
    height: 640,
    xaxis: { title: "年均净流入占比（%）" },
    yaxis: { title: "" },
    margin: { l: 180, r: 24, t: 64, b: 56 },
  }));
  document.querySelector("#ranking-note").textContent =
    `累计净流入是 WPP 年净迁移人数在 ${windowLabel} 的合计。年均净流入占比是公布的每千人净迁移率的平均值再除以 10。只保留至少有 30 个年份数据的国家或地区。${includeProjection ? "2024 年中方案预测已计入。" : "2024 年中方案预测未计入。"}${floor ? "已限定年均年中人口不少于 100 万。" : "包含所有达到年份要求的国家或地区。"}`;
}

function scoreRows(year) {
  return DATA.scores.filter((row) => row.year === year);
}

function scores() {
  const years = [...new Set(DATA.scores.map((row) => row.year))].sort((a, b) => a - b);
  const slider = document.querySelector("#score-year");
  slider.max = String(years.length - 1);
  const year = years[Number(slider.value)];
  document.querySelector("#score-year-label").textContent = year;
  const rows = scoreRows(year);
  const scale = [...rows].sort((a, b) => b.attractiveness - a.attractiveness).slice(0, 15);
  const intensity = [...rows].filter((row) => row.attractiveness_intensity !== null)
    .sort((a, b) => b.attractiveness_intensity - a.attractiveness_intensity).slice(0, 15);
  draw("score-scale", topBars(scale, "attractiveness"), layout({
    title: { text: `${year} 年规模得分 Top 15` },
    height: 640,
    xaxis: { title: "规模 z 分数之和" },
    margin: { l: 170, r: 24, t: 64, b: 56 },
  }));
  draw("score-intensity", topBars(intensity, "attractiveness_intensity"), layout({
    title: { text: `${year} 年强度得分 Top 15` },
    height: 640,
    xaxis: { title: "强度 z 分数之和" },
    margin: { l: 170, r: 24, t: 64, b: 56 },
  }));
  const mode = document.querySelector("input[name=score-mode]:checked").value;
  const intensityMode = mode === "intensity";
  const plotted = intensityMode ? rows.filter((row) => row.attractiveness_intensity !== null) : rows;
  const scoreField = intensityMode ? "attractiveness_intensity" : "attractiveness";
  const scoreName = intensityMode ? "强度得分" : "规模得分";
  const regions = [...new Set(plotted.map((row) => row.region))];
  const traces = regions.map((region) => {
    const group = plotted.filter((row) => row.region === region);
    return {
      type: "scatter",
      mode: "markers",
      name: region,
      x: group.map((row) => row[scoreField]),
      y: group.map((row) => row.net_inflow_pct),
      text: group.map((row) => row.country_name),
      marker: { size: 12, color: COLORS[region] || "#94A3B8", line: { width: 0.5, color: "#0e1117" } },
      hovertemplate: `<b>%{text}</b><br>${scoreName}：%{x:.2f}<br>净流入占比：%{y:.2f}%<extra></extra>`,
    };
  });
  draw("score-scatter", traces, layout({
    title: { text: `${year} 年${scoreName}与净流入占比<br><sup>四项等权，缺 GTCI</sup>` },
    height: 640,
    xaxis: { title: `${scoreName}（当年标准化后相加）` },
    yaxis: { title: "净流入占比（%）" },
    margin: { l: 70, r: 24, t: 78, b: 120 },
  }));
  const intensityCount = rows.filter((row) => row.attractiveness_intensity !== null).length;
  document.querySelector("#score-note").textContent =
    `${year} 年有 ${rows.length} 个国家四项数据齐全，其中 ${intensityCount} 个能计算强度得分。规模得分使用侨民存量和入境留学生的对数。强度得分把这两项换成每千人侨民和每千人留学生。GTCI 没有可下载的官方分数表，所以没有第五项。`;
}

function regression() {
  const model = DATA.regression;
  document.querySelector("#coef-table").innerHTML = htmlTable(model.coefficients);
  document.querySelector("#vif-table").innerHTML = htmlTable(model.vif);
  document.querySelector("#drop-hdi-table").innerHTML = htmlTable(model.drop_hdi);
  document.querySelector("#drop-gdp-table").innerHTML = htmlTable(model.drop_gdp);
  const points = model.points;
  const low = Math.min(...points.map((row) => Math.min(row.fitted, row.net_migration_rate_per_1000)));
  const high = Math.max(...points.map((row) => Math.max(row.fitted, row.net_migration_rate_per_1000)));
  draw("regression-plot", [
    {
      type: "scatter",
      mode: "markers",
      name: "国家-年",
      x: points.map((row) => row.fitted),
      y: points.map((row) => row.net_migration_rate_per_1000),
      text: points.map((row) => `${row.country_name} ${row.year}`),
      customdata: points.map((row) => row.residual),
      marker: { size: 9, color: "#4C9AFF", opacity: 0.75 },
      hovertemplate: "<b>%{text}</b><br>拟合值：%{x:.2f}<br>实际净迁移率：%{y:.2f}<br>残差：%{customdata:.2f}<extra></extra>",
    },
    {
      type: "scatter",
      mode: "lines",
      name: "拟合线",
      x: [low, high],
      y: [low, high],
      line: { color: "#F5C451", width: 2 },
    },
    {
      type: "scatter",
      mode: "text",
      name: "绝对残差最大的 8 个点",
      x: model.labels.map((row) => row.fitted),
      y: model.labels.map((row) => row.net_migration_rate_per_1000),
      text: model.labels.map((row) => `${row.country_name} ${row.year}`),
      textfont: { color: "#f8fafc", size: 12 },
      hoverinfo: "skip",
    },
  ], layout({
    title: { text: "净迁移率：实际值与 OLS 拟合值<br><sup>标签为绝对残差最大的国家-年</sup>" },
    height: 720,
    xaxis: { title: "拟合净迁移率（每千人）" },
    yaxis: { title: "实际净迁移率（每千人）" },
  }));
  const gdpVif = model.vif.find((row) => row["变量"].startsWith("人均 GDP"))["VIF"];
  const hdiVif = model.vif.find((row) => row["变量"].startsWith("人类发展指数"))["VIF"];
  const gdpAlone = model.drop_hdi.find((row) => row["变量"].startsWith("人均 GDP"))["系数"];
  const hdiAlone = model.drop_gdp.find((row) => row["变量"].startsWith("人类发展指数"))["系数"];
  document.querySelector("#regression-note").textContent =
    `样本 ${model.n} 个国家-年，${model.countries} 个国家，${model.year_min}–${model.year_max} 年估计期。完整模型 R² = ${model.r2}，调整 R² = ${model.r2_adj}。去掉 HDI 后 R² = ${model.drop_hdi_r2}，去掉人均 GDP 后 R² = ${model.drop_gdp_r2}。人均 GDP 与 HDI 的 VIF 分别是 ${gdpVif} 和 ${hdiVif}。去掉 HDI 后，人均 GDP 的系数是 ${gdpAlone}；去掉人均 GDP 后，HDI 的系数是 ${hdiAlone}。四个解释变量在全样本内标准化。GTCI 没有进入回归。`;
}

function clipNote(index) {
  const years = index.filter((row) => row.clipped).map((row) => row.year);
  if (!years.length) return "这段时期的累加结果没有超出 0–100。";
  const consecutive = years.every((year, position) => position === 0 || year === years[position - 1] + 1);
  if (consecutive) return `指数在 ${years[0]}–${years[years.length - 1]} 年触及 0 或 100 的边界。`;
  return `指数在 ${years.join("、")} 年触及 0 或 100 的边界。`;
}

function timeline() {
  const code = document.querySelector("#timeline-country").value;
  const country = DATA.timeline[code];
  const index = country.index;
  const yearMin = Math.min(...index.map((row) => row.year));
  const yearMax = Math.max(...index.map((row) => row.year));
  const events = country.events.filter((row) => row.year >= yearMin && row.year <= yearMax);
  const clipped = index.filter((row) => row.clipped);
  const rawMin = Math.min(...index.map((row) => row.raw_level));
  const rawMax = Math.max(...index.map((row) => row.raw_level));
  draw("timeline-plot", [
    {
      type: "scatter",
      name: "显示指数（0–100）",
      x: index.map((row) => row.year),
      y: index.map((row) => row.difficulty_index),
      mode: "lines",
      fill: "tozeroy",
      line: { color: "#F5C451", width: 2 },
      fillcolor: "rgba(245, 196, 81, 0.28)",
      yaxis: "y2",
    },
    {
      type: "scatter",
      name: "未截断累加",
      x: index.map((row) => row.year),
      y: index.map((row) => row.raw_level),
      mode: "lines",
      line: { color: "#E879F9", width: 2, dash: "dash" },
      yaxis: "y2",
    },
    {
      type: "scatter",
      name: "触及边界的年份",
      x: clipped.map((row) => row.year),
      y: clipped.map((row) => row.difficulty_index),
      mode: "markers",
      marker: { size: 9, color: "#FB7185", symbol: "diamond" },
      yaxis: "y2",
    },
    {
      type: "scatter",
      name: "净流入",
      x: country.migration.map((row) => row.year),
      y: country.migration.map((row) => row.net_migration_wpp_persons),
      mode: "lines+markers",
      line: { color: "#4C9AFF", width: 2.5 },
    },
    {
      type: "scatter",
      name: "政策事件",
      x: events.map((row) => row.year),
      y: events.map((row) => {
        const level = index.find((item) => item.year === row.year);
        return level ? level.difficulty_index : null;
      }),
      mode: "markers",
      text: events.map((row) => row.event),
      marker: { size: 11, color: "#FF7A59", symbol: "line-ns" },
      yaxis: "y2",
      hovertemplate: "<b>%{text}</b><br>年份：%{x}<extra></extra>",
    },
  ], layout({
    title: { text: `${country.name}：净流入与移民难度<br><sup>竖线为政策事件，难度指数未做拒签率校准</sup>` },
    height: 720,
    xaxis: { title: "年份", dtick: 5 },
    yaxis: { title: "净流入（人）" },
    yaxis2: {
      title: "难度累加（起点 50）",
      overlaying: "y",
      side: "right",
      range: [Math.min(0, rawMin) - 5, Math.max(100, rawMax) + 5],
      showgrid: false,
    },
    shapes: events.map((row) => ({
      type: "line",
      x0: row.year,
      x1: row.year,
      y0: 0,
      y1: 1,
      yref: "paper",
      line: { color: "rgba(255, 122, 89, 0.75)", width: 1, dash: "dot" },
    })),
    margin: { l: 90, r: 90, t: 88, b: 110 },
  }));
  document.querySelector("#timeline-note").textContent =
    `净流入是 WPP 的年净迁移人数，2024 年为中方案预测，没有外推到 2026 年。金色面积是限制在 0–100 后的显示指数，紫色虚线是未截断累加，菱形标出触及边界的年份。原有 difficulty_delta 没有改写。2025 年至 2026 年 12 月 3 日追加的事件来自各国官网，正数表示收紧，负数表示放宽，0 表示方向混合或门槛维持不变。新加坡已宣布、2027 年 1 月 1 日才生效的起薪上调没有计入。OECD 拒签率没有用来校准。${clipNote(index)}`;
  document.querySelector("#timeline-table").innerHTML = htmlTable(country.events.map((row) => ({
    年份: row.year,
    事件: row.event,
    类型: row.policy_type,
    难度变化: row.difficulty_delta,
    来源: row.source_url ? `<a href="${row.source_url}">${row.source_url}</a>` : "",
  })));
}

function refugees() {
  const code = document.querySelector("#refugee-country").value;
  const country = DATA.refugees[code];
  const traces = REFUGEE_FIELDS.map((field, index) => ({
    type: "scatter",
    mode: "lines",
    name: DATA.refugee_labels[index],
    x: country.rows.map((row) => row.year),
    y: country.rows.map((row) => row[field]),
    line: { color: REFUGEE_COLORS[index], width: 2 },
  }));
  draw("refugee-plot", traces, layout({
    title: { text: `${country.name}：联合国难民署人口<br><sup>与净流入、留学生分表</sup>` },
    height: 680,
    xaxis: { title: "年份", dtick: 5 },
    yaxis: { title: "人数" },
    margin: { l: 80, r: 30, t: 88, b: 120 },
  }));
  const latest = country.rows[country.rows.length - 1];
  document.querySelector("#refugee-table").innerHTML = htmlTable(REFUGEE_FIELDS.map((field, index) => ({
    指标: DATA.refugee_labels[index],
    [`${latest.year} 年人数`]: latest[field] === null ? "" : Math.round(latest[field]).toLocaleString("en-US"),
  })));
  document.querySelector("#refugee-note").textContent =
    "本页只读取 UNHCR 难民表。难民、寻求庇护者和境内流离失所者没有并入净流入，也没有与 UNESCO 留学生或 OECD 工作类永久移民相加。";
}

function show(page) {
  document.querySelectorAll("main section").forEach((section) => {
    section.hidden = section.id !== page;
  });
  document.querySelectorAll("aside button").forEach((button) => {
    button.classList.toggle("active", button.dataset.page === page);
  });
  ({ bubble: bubbleRows, ranking, score: scores, regression, timeline, refugee: refugees })[page]();
  document.querySelectorAll(`#${page} .plot`).forEach((node) => Plotly.Plots.resize(node));
}

function bind() {
  document.querySelectorAll("aside button").forEach((button) => {
    button.addEventListener("click", () => show(button.dataset.page));
  });
  document.querySelectorAll("input[name=metric], #bubble-year").forEach((node) => node.addEventListener("input", bubbleRows));
  document.querySelector("#include-projection").addEventListener("change", ranking);
  document.querySelector("#population-floor").addEventListener("change", ranking);
  document.querySelector("#score-year").addEventListener("input", scores);
  document.querySelectorAll("input[name=score-mode]").forEach((node) => node.addEventListener("change", scores));
  document.querySelector("#timeline-country").addEventListener("change", timeline);
  document.querySelector("#refugee-country").addEventListener("change", refugees);
}

function fillSelect(id, entries, selected) {
  const select = document.querySelector(id);
  select.innerHTML = entries.map(([value, label]) => `<option value="${value}">${label}</option>`).join("");
  select.value = selected;
}

async function start() {
  const response = await fetch("data.json");
  DATA = await response.json();
  const bubbleYears = [...new Set(DATA.bubble.map((row) => row.year))].sort((a, b) => a - b);
  const bubbleSlider = document.querySelector("#bubble-year");
  bubbleSlider.max = String(bubbleYears.length - 1);
  bubbleSlider.value = String(bubbleYears.length - 1);
  const scoreYears = [...new Set(DATA.scores.map((row) => row.year))].sort((a, b) => a - b);
  const scoreSlider = document.querySelector("#score-year");
  scoreSlider.max = String(scoreYears.length - 1);
  scoreSlider.value = String(scoreYears.length - 1);
  const timelineEntries = Object.entries(DATA.timeline).map(([code, country]) => [code, `${country.name}（${code}）`]);
  timelineEntries.sort((a, b) => a[1].localeCompare(b[1]));
  fillSelect("#timeline-country", timelineEntries, "USA");
  const refugeeEntries = Object.entries(DATA.refugees).map(([code, country]) => [code, `${country.name}（${code}）`]);
  refugeeEntries.sort((a, b) => a[1].localeCompare(b[1]));
  fillSelect("#refugee-country", refugeeEntries, "DEU");
  bind();
  show("bubble");
}

start();
