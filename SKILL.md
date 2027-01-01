---
name: lottery-predict
description: 复现并检验 KittenCN/predict_Lottery_ticket v2.0 的 LSTM 彩票序列模型（双色球/大乐透）。当用户提到「深度学习预测彩票」「LSTM 预测双色球」「LSTM 预测大乐透」「predict_Lottery_ticket」「AI 彩票号码预测」，或要把某个彩票历史数据跑一遍神经网络基线、看它到底有没有预测力时使用。不做号码推荐，只做可复现训练与统计检验。
---

# 彩票 LSTM 基线实验台（KittenCN v2.0）

把开源项目 [KittenCN/predict_Lottery_ticket](https://github.com/KittenCN/predict_Lottery_ticket)（v2.0，GPL-3.0）变成可复现的实验：一条命令建环境，一条命令抓全量数据、训练、预测，再用 `check` 做**滚动时间外**的诚实打分。

## 使用前必须知道的三件事

1. **这不是预测器。** 上游 README 自己写着「仅供学习和研究使用」。本 skill 的价值是「把这条神经网络链路跑通并诚实打分」，不是给号码。
2. **默认轻量配置**：`window=5`、`batch=32`、红球/前区 `10` 轮、蓝球/后区 `10` 轮，固定随机种子 `42`（都可用命令行覆盖）。这是轻量试跑配置，不是调优过的强模型。
3. **上游是 GPL-3.0**。本 skill 仍然**不复制、不打包上游源码**，而是在运行时 `git clone` 到本地工作目录，并在本机副本上打补丁。上游副本及其本机修改受 GPL-3.0 约束，详见 [NOTICE](NOTICE)。

## 环境要求

- `uv`（已验证可用），需要 `git`
- 首次安装下载约 600 MB–1 GB（TensorFlow 2.15 + 科学计算依赖）
- 磁盘：约 2 GB（含 venv 与模型检查点）
- 上游钉死 **Python 3.11**，本 skill 用 `uv` 自动拉 3.11，不需要装 Anaconda

## 一条命令跑通

工作目录默认 `./work`（可用环境变量 `LOTTERY_LSTM_HOME` 覆盖），里面放 `repo/`（克隆的上游代码）、`.venv/`、`logs/`、`data/`、`model/`。

```bash
# 1. 建环境：克隆上游锁定提交 → 打补丁 → 建 py3.11 venv → 装依赖
python scripts/lottery.py setup

# 2. 抓全量历史数据（500.com 全量 + 17500.cn 最新期双源核验）
python scripts/lottery.py data --name ssq

# 3. 训练（默认 window=5 batch=32 red/blue epochs=10 seed=42）
python scripts/lottery.py train --name ssq
python scripts/lottery.py train --name ssq --window 5 --batch 32 --red-epochs 10 --blue-epochs 10 --seed 42

# 4. 预测下一期并输出兼容 JSON（默认写到 <home>/pred_ssq_latest.json）
python scripts/lottery.py predict --name ssq --json-out ../pred_ssq_latest.json

# 5. 诚实打分：滚动时间外检验（集合命中 + 超几何随机基线 + z/p + 多种子）
python scripts/lottery.py check --name ssq
```

彩种参数：`ssq` 双色球 / `dlt` 大乐透。其他彩种本 skill 不提供支持。

## 数据抓取与补丁

`setup` 在运行时克隆 `KittenCN/predict_Lottery_ticket` 的锁定提交（见 `upstream.lock.json`），并自动打以下补丁：

| 缺陷 | 现象 | 修复 |
| --- | --- | --- |
| 上游 `history.shtml` 只返回 30 期 | 双色球/大乐透历史数据严重不全 | 改为 `newinc/history.php` 全量抓取（双色球约 3547 期、大乐透约 2968 期） |
| 只有 500.com 单一来源 | 最新期号/号码无法交叉核验 | 抓取后与 `data.17500.cn` 的 `ssq_asc.txt` / `dlt_asc.txt` 最新一行比对期号和 7 个号码，不一致直接报错 |
| 大乐透后区 2 个号码各自 argmax | 可能重复 | 改为逐位贪心去重，并校验红球/后区个数、范围与唯一性 |
| 训练随机性 | 每次结果不同 | 通过 `LOTTERY_SEED` 固定 Python/NumPy/TensorFlow 随机种子与 shuffle 种子（默认 42） |

## 输出怎么读

`predict` 输出兼容原 local-adapter 的 JSON 结构：

```json
{
  "name": "ssq",
  "current_issue": "26150",
  "predict_issue": "26151",
  "single_prediction": { "红球_1": 5, "红球_2": 7, "...": 0, "蓝球": 3 },
  "groups": [
    { "group": 1, "source": "lstm_softmax_argmax", "red": ["05", "07", "..."], "blue": ["03"], "has_duplicate": false }
  ],
  "red_ranking": ["..."],
  "red_scores": { "01": 0.1, "...": 0.1 },
  "blue_ranking": ["..."],
  "blue_scores": { "01": 0.1, "...": 0.1 }
}
```

- `groups` 固定只输出 **1 组**，含 `source/red/blue`；不生成次优组，不做五段切分。
- `red_ranking/red_scores/blue_ranking/blue_scores` 可选，来自各球位 softmax 概率的均值（只描述模型内部倾斜，不是中奖概率）。
- 附带 `engine` 与 `window_size` 便于溯源；下游归档/复盘/飞书写入脚本可继续读取 `predict_issue`、`groups[].red/blue`、`single_prediction`。

`check` 是**滚动时间外**打分，不是样本内评估：

- 按时间顺序取最近 `--draws` 期（默认 5）做检验；
- 每个随机种子先用检验段之前的全部历史训练，再逐期滚动：预测第 t 期时只用 t 之前的数据，打分后才用第 t 期真实开奖更新模型；
- 命中用**集合交集**，随机基线用**超几何分布**的均值/方差，输出每期命中、均值、`z`、双侧 `p`；
- 分前区/后区（红球/蓝球）报告，并给出多个种子（默认 `42,43,44`）的均值和 z 分布；
- 判断规则：`|z| < 1.96`（p > 0.05）→ 与随机不可区分，**无信号**；`1.96 ≤ |z| < 2.58` → 接近但不足以排除巧合；`|z| ≥ 2.58` 也必须在互不重叠的时间窗口独立复验，多重比较会抬高假阳性。

单次训练波动大，结论要看 `check` 的多种子分布，不要挑最好看的那一次。

## 已知限制

- 上游 v2.0 还包含排列三、七星彩、快乐8、福彩3D，本 skill 只封装 `ssq` / `dlt`。
- 数据源依赖第三方网站（500.com / 17500.cn），改版或风控会导致抓取失败；失败时脚本会明确报错，不编造数据。
- 模型是轻量 LSTM，不代表有预测力；`check` 只负责如实给出统计结论。
- 预测期号按最新一期开奖日期与开奖周历推算下一开奖日：`26151`（2026-12-31）→ `27001`（2027001），跨年首期 `27001` → `27002`；日期缺失时按北京时间年份兜底，不会再直接 `int + 1` 产生 `26152` 之类的跨年错位。`check_upstream.py --json` 的 `cross_year_fix` 是回归守卫。

## 排错

| 症状 | 原因与处理 |
| --- | --- |
| `上游代码不在` | 先跑 `python scripts/lottery.py setup` |
| `最新期双源核验失败` | 500.com 与 17500.cn 最新期不一致，稍后重试并检查两站数据 |
| `还没有数据` | 先跑 `python scripts/lottery.py data --name ssq` |
| `补丁目标未找到` | 上游可能已改代码，运行 `python scripts/check_upstream.py` 核对补丁锚点 |
| `模型加载失败` / 找不到 `window_*` | 先跑 `train`；确认训练日志无报错 |
| 装依赖卡住或 wheel 不兼容 | 确认走的是 `work/.venv` 的 Python 3.11，不是系统 Python |
| `Could not load dynamic library 'cudart64*'` | 无害，CPU 环境常见提示 |
