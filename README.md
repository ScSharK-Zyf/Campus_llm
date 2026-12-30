# 校园社群大模型推荐与内容审核平台

《人工智能》课程综合项目：在课程给定基线工程上完成缺陷修复、算法超参数实验、推荐算法改进、大模型审核改造、系统性能优化与可解释性闭环。全部数据由 `scripts/gen_data.py` 使用固定种子合成，默认离线 mock 大模型，无 GPU、无网络即可完整运行。

- 仓库：https://github.com/ScSharK-Zyf/Campus_llm
- 完成方式：单人独立完成（只做必做部分，未做选做加分项）
- 实验报告 PDF、答辩 PPT、演示视频随作业平台单独提交，不在本仓库内

## 快速开始

```bash
cd campus_llm_app
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-lock.txt

# 重新生成数据（默认种子 20260101，结果与 data/ 逐文件一致）
.venv/Scripts/python.exe scripts/gen_data.py --out data

# 运行全部自动化测试（36 项）
.venv/Scripts/python.exe -m unittest discover -s tests -v

# 启动 Web 服务 -> 浏览器打开 http://127.0.0.1:8000
.venv/Scripts/python.exe app/main.py
```

演示建议：登录默认用户 **u0150**（10 条历史交互、50 条未读候选）→ 查看推荐流每条理由与依据 → 在“发布审核”发布正常内容（如“图书馆三楼自习，今晚七点有人一起吗”）观察审核通过并进入推荐池 → 发布广告（如“资料免费领，加微信”）观察拦截与原文证据 → 在“审核记录”查看持久化记录。另可用 `u0001`（已看完全部 60 条，静态推荐为空、不推已读）与 `u0320`（0 交互，按全站热门冷启动）验证边界。

## 一键复现实验

```bash
.venv/Scripts/python.exe experiments/profile_data.py       # 数据画像与标注一致性 -> reports/data_profile.*
.venv/Scripts/python.exe experiments/exp_supervised.py     # 逻辑回归 16 组网格 + 5 折 CV -> reports/exp_supervised_search.*
.venv/Scripts/python.exe experiments/exp_cluster.py        # KMeans 9 个 k × 5 次重启 -> reports/exp_cluster_search.*
.venv/Scripts/python.exe experiments/plot_stage3.py        # 损失曲线 / CV 热力图 / 轮廓系数与收敛图
.venv/Scripts/python.exe experiments/exp_recommend.py      # 推荐对比 + SocialMF 修复 / 冷启动融合 -> reports/exp_recommend.*
.venv/Scripts/python.exe experiments/plot_stage4.py        # 推荐对比与邻居距离诊断图
.venv/Scripts/python.exe experiments/exp_llm.py            # 大模型审核评测（200/900 条） -> reports/exp_llm.*
.venv/Scripts/python.exe experiments/bench_api.py --out reports/perf/optimized.json --tag optimized
.venv/Scripts/python.exe experiments/perf_breakdown.py     # 优化前后服务层 P95 耗时分解 -> reports/perf/breakdown.*
```

## 主要结果（均可复现）

| 模块 | 结果 |
|---|---|
| 数据与标注一致性 | 5290 交互 / 900 文本 / 971 社交边；groupA 与内容线索一致率 1.000，groupB（76 条）0.000、kappa -0.3327，证实约 8% 标注噪声 |
| 逻辑回归网格搜索 | 最终 lr=0.1、l2=0.1；CV Macro-F1 0.9115±0.0326；测试 Acc 0.9111 / F1 0.8999；16 组全在 1-SE 区间，选简单强正则配置 |
| K-Means 搜索 | 轮廓系数最高 k=2（0.1433），最终按 inertia 拐点 + 簇语义 / 均衡性选 k=4（0.0836），4 群规模 86/83/68/83 |
| SocialMF 修复 | 社交正则符号修正 + 度归一化 + 冷启动邻域融合（验证 alpha=2.0, beta=0.5）；整体 P@10 0.1422→0.1966，冷启动 0.01→0.05（5 倍，超过 ItemKNN 0.045） |
| 大模型审核改造 | 前 200 条 Acc 0.825→0.92、Macro-F1 0.8091→0.9147；新口径证据合法 200/200（100%）；解析失败重试 2 次 / 网络异常降级并标记 degraded |
| 性能优化 | 预计算得分矩阵 + LRU/TTL 缓存 + 批量接口；服务端冷请求 P95 0.8196→0.0887 ms（−89.2%），热请求 0.0268→0.0077 ms（−71.3%） |
| 系统闭环 | 四页签：登录 / 发布审核 / 推荐流 / 审核记录；正常发布内容持久化并进入推荐池；重启后保留 |
| 质量保障 | `tests/` 6 个文件 36 项测试全部通过；15 处注释 / 实现不一致逐条定位（13 修复 + 2 说明） |

## 目录结构

```
app/main.py              FastAPI 接口层（create_app 工厂，便于隔离测试）
app/service.py           推荐服务：启动预计算、LRU/TTL 缓存、批处理、可核验理由
app/store.py             审核记录与发布内容持久化（runtime/）
app/static/index.html    四页签前端（登录 / 发布审核 / 推荐流 / 审核记录）
ml/data.py               数据读取、矩阵 / 特征构建、留出切分
ml/supervised.py         逻辑回归(含损失曲线) / KNN / 高斯 NB / CART
ml/cluster.py            KMeans(多次重启 / 收敛历史)与轮廓系数
ml/recommend.py          ItemKNN / MF / SocialMF（修正正则 + 冷启动融合 + 诊断）
ml/llm_client.py         大模型审核统一层（结构化输出 / 证据 / 重试 / 降级）
ml/lexicon.py            审核触发词表（独立于生成模板）
ml/train.py              基线实验入口（保留）
scripts/gen_data.py      数据合成（D1–D4，固定种子）
experiments/             可复现实验 / 基准脚本
docs/                    01 系统设计 ~ 08 性能报告、实验任务书
reports/                 JSON / Markdown 输出、curves/、figures/、perf/
data/                    合成数据（固定种子可复现）
tests/                   36 项 unittest 自动化测试
```

## 文档索引

| 文档 | 内容 |
|---|---|
| `docs/01_系统设计.md` | 模块图、接口约定、数据表、设计决策 |
| `docs/02_数据说明书.md` | 字段字典、分布、标注一致性、特征工程 |
| `docs/03_复现说明.md` | 环境、命令、基线与任务书数字差异 |
| `docs/04_不一致项清单.md` | 15 项不一致逐条定位、影响、修正与依据 |
| `docs/05_超参数实验报告.md` | 逻辑回归与 K-Means 搜索日志、收敛曲线、选参依据 |
| `docs/06_推荐算法实验报告.md` | 推荐对比、SocialMF 修复、冷启动机理与改进 |
| `docs/07_大模型审核改造报告.md` | 证据回溯、重试降级、mock 修正与评测 |
| `docs/08_性能与系统实现报告.md` | P95 分解、批处理、四页面闭环、测试与限制 |

## 说明

- 大模型默认后端为 `mock`（离线规则替身）；接入国内开源模型只需改 `LLM_BACKEND` / `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`，业务代码无需改动（见 `ml/llm_client.py`）。
- 所有实验数字均可在仓库中找到对应脚本、固定随机种子与输出文件（详见 `docs/03_复现说明.md`）。
- 任务书原要求两人一组；本人按实际情况选择单人独立完成，Git 历史按开发日保留 8 个功能分支（`feat/day1`–`feat/day8`）与 42 次有效提交（2026-12-23 至 2026-12-30），已在报告中如实说明。
