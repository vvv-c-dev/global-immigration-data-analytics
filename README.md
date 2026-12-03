# 高净流入国家的吸引力与移民难度

用联合国、世界银行、UNDP、UNESCO、OECD 和 UNHCR 的公开数据，比较 1990 年以来的净流入、吸引力与移民政策难度。国家连接只用 ISO3，不按国名匹配。难民和技术移民分表存放，不混进同一指标。

直接打开：

**https://global-immigration-analytics.streamlit.app/**

这是 Streamlit Community Cloud 上的交互面板，仓库 `master` 更新后会重新部署。静态副本在 GitHub Pages：https://vvv-c-dev.github.io/global-immigration-data-analytics/ ，数据由 `build_pages.py` 从 `data/processed/` 导出。本机运行下面的命令后打开 http://localhost:8501 。

## 页面

- **净流入与吸引力**：净流入占比、人均 GDP（可换成购买力平价或失业率）和移民存量。
- **净流入排名**：累计净流入和年均净流入占比。默认只合计 1990–2023 年估计值，2024 年中方案预测和“年均人口不少于 100 万”都是开关。
- **吸引力得分**：规模得分与强度得分并列。四项等权，缺 GTCI，没有用其他数字代替。
- **回归**：净迁移率对四项标准化指标的 OLS，附方差膨胀因子和去掉 HDI、去掉人均 GDP 的对照。
- **政策时间线**：净流入、政策事件、0–100 显示指数和未截断累加。原有 `difficulty_delta` 没有改写。2025 年至 2026 年 12 月 3 日的事件来自各国官网；净流入仍只到 WPP 的 2024 年。
- **难民**：只读 UNHCR 表，不与净流入或留学生相加。

## 运行

依赖已装在项目内的虚拟环境：

```powershell
D:\global_immigration_data_analytics\.venv\Scripts\python.exe -m streamlit run app.py
```

换一台电脑时：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

处理后的表在 `data/processed/`。需要重新下载官方源时运行 `python load_data.py`，已缓存的原始文件可加 `--refresh`。

## 数据边界

GTCI 没有可下载的官方分数表，吸引力得分和回归都没有这一项。OECD 没有系统公布的签证拒签率或积分门槛批量文件，难度指数未做校准。2024 年净流入是 WPP 中方案预测。来源、字段和缺口记在 `data/processed/manifest.json`。
