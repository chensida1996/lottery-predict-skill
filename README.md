# lottery-predict-skill

把开源项目 **[KittenCN/predict_Lottery_ticket](https://github.com/KittenCN/predict_Lottery_ticket)**（v2.0）的 LSTM 彩票序列模型，变成一条可复现、可诚实打分的实验流程。

> **这不是预测器，也不是选号工具。** 上游 README 自己写着「仅供学习和研究使用」。本项目的价值是：把这条神经网络链路跑通，然后用正确的统计口径算出它**到底有没有超出随机水平**。

---

## 这是什么

一个技能（Skill）包 + 命令行驱动，把「建环境 → 抓全量历史数据 → 训练 → 预测 → 滚动时间外打分」串成五条命令：

```bash
python scripts/lottery.py setup                        # 克隆上游 + 打补丁 + 建 Python 3.11 环境
python scripts/lottery.py data    --name ssq           # 全量抓数 + 500.com/17500.cn 双源核验最新期
python scripts/lottery.py train   --name ssq           # 默认 window=5 batch=32 red/blue epochs=10 seed=42
python scripts/lottery.py predict --name ssq --json-out ../pred_ssq_latest.json
python scripts/lottery.py check   --name ssq           # 滚动时间外诚实打分
```

彩种参数：`ssq` 双色球 / `dlt` 大乐透。

---

## 与上游的关系（重要）

**本项目不是上游的官方版本，与上游作者无关，也未获得其背书。**

| 项目 | 说明 |
| --- | --- |
| 上游仓库 | https://github.com/KittenCN/predict_Lottery_ticket |
| 上游作者 | KittenCN |
| 上游版本 | v2.0（锁定提交 `6cf60bb730e78e5e77ab0fdcd151fced9f19385a`） |
| 上游许可证 | **GPL-3.0** |
| 本项目性质 | 独立的外层编排、补丁与统计评估工具，**不包含上游代码** |

### 本仓库不复制上游代码

本项目**不复制、不打包、不再分发**上游的任何源码或数据。`setup` 命令在你本机**运行时**用 `git clone` 从上游地址拉一份副本到 `./work/repo`，并切换到锁定提交，那份副本只存在于你的机器上。

上游代码按 GPL-3.0 授权；本机对上游副本的修改（`setup` 自动打补丁）仍受 GPL-3.0 约束。上游的版权归原作者 KittenCN 所有。本项目原创部分以 MIT 许可证发布，但不覆盖上游代码。详见 [NOTICE](NOTICE)。

---

## 与上游的差异（运行时补丁）

**1. 全量抓取历史数据**
上游 `data_fetcher` 对双色球/大乐透请求 `history.shtml`，只返回最近 30 期。`setup` 改为请求 `newinc/history.php` 全量接口（双色球约 3547 期、大乐透约 2968 期）。

**2. 最新期双源核验**
抓取完成后，脚本把 500.com 最新一行与 `data.17500.cn/ssq_asc.txt`（或 `dlt_asc.txt`）最后一行比对期号和 7 个号码；不一致直接报错，不静默使用。

**3. 大乐透后区贪心去重与范围校验**
上游对后区 2 个号码各自 argmax，可能重复。补丁改为逐位贪心去重，并校验红球/前区与蓝球/后区的个数、范围和唯一性。

**4. 固定随机种子**
`train` 通过环境变量 `LOTTERY_SEED`（默认 42，可用 `--seed` 覆盖）固定 Python、NumPy、TensorFlow 随机种子与 shuffle 种子，保证同一环境下可复现。

**5. 重写诚实打分**
`check` 不再看上游的逐位置准确率，而是做**滚动时间外检验**：按时间顺序取最近 N 期，每期只用该期之前的数据训练/更新并预测下一期；用集合交集命中、超几何随机基线、`z` / 双侧 `p` 分前区/后区分开报告，并跑多个随机种子看分布。

**6. 跨年期号推算**
`predict` 的 `predict_issue` 由 `_issue_utils.next_issue` 计算：读取最新一期开奖日期（数据日期列、核验元数据或 500.com 最新页）并按开奖周历（双色球周二/四/日，大乐透周一/三/六）找到下一开奖日，跨年时年度序号重置为 `001`。5 位期号 `26151`（2026-12-31）→ `27001`，7 位期号 `2026151` → `2027001`；跨年首期 `27001` → `27002`。`scripts/check_upstream.py --json` 的 `cross_year_fix` 会校验 8 个用例并防止旧的 `int + 1` 逻辑回退。

---

## 环境要求

- Python 3.11（由 `uv` 自动拉取）
- [`uv`](https://docs.astral.sh/uv/) 与 `git`
- 首次安装需要下载约 600 MB – 1 GB
- 磁盘约 2 GB（含虚拟环境与模型检查点）
- 抓数据需要能访问 `datachart.500.com` 与 `data.17500.cn`

工作目录默认 `./work`，可用环境变量 `LOTTERY_LSTM_HOME` 覆盖，里面放 `repo/`、`.venv/`、`logs/`、`data/`、`model/`。

---

## 安装与使用

```bash
git clone <本仓库地址>
cd lottery-predict-skill

# 1. 建环境
python scripts/lottery.py setup

# 2. 抓全量历史数据
python scripts/lottery.py data --name ssq

# 3. 训练（默认轻量配置）
python scripts/lottery.py train --name ssq
# 可覆盖：--window 5 --batch 32 --red-epochs 10 --blue-epochs 10 --seed 42

# 4. 预测下一期并输出兼容 JSON
python scripts/lottery.py predict --name ssq --json-out ../pred_ssq_latest.json

# 5. 滚动时间外诚实打分
python scripts/lottery.py check --name ssq
# 可覆盖：--draws 5 --seeds 42,43,44 --window 5 --batch 32 --red-epochs 10 --blue-epochs 10
```

`predict` 输出兼容原 local-adapter 的 JSON：`predict_issue`、`single_prediction`、`groups`（固定 1 组，含 `source/red/blue`）、可选 `red_ranking/red_scores/blue_ranking/blue_scores`，并附带 `engine` 与 `window_size`。下游归档/复盘/飞书写入脚本无需改动。

`check` 的结论规则：`|z| < 1.96`（p > 0.05）→ 与随机不可区分，**无信号**；`1.96 ≤ |z| < 2.58` → 接近但不足以排除巧合；`|z| ≥ 2.58` 也必须在互不重叠的时间窗口独立复验，多重比较会抬高假阳性。

---

## 目录结构

```
lottery-predict-skill/
├── SKILL.md              # 技能定义：触发条件、用法、排错、已知缺陷
├── scripts/
│   ├── lottery.py        # 驱动：setup / data / train / predict / check
│   ├── _predict_export.py# 导出兼容 JSON（1 组 + 排序/分数）
│   ├── _check_eval.py    # 滚动时间外诚实打分
│   ├── _issue_utils.py   # 跨年期号推算（next_issue）
│   ├── check_upstream.py # 巡检：上游有没有更新、补丁会不会失效、跨年守卫
│   └── schedule-checks/
│       └── lottery-predict-skill.mjs   # 定时任务的前置闸门
├── upstream.lock.json    # 锁定的 KittenCN 上游提交
├── README.md
├── README.en.md
├── LICENSE               # MIT，仅覆盖本仓库原创代码
├── NOTICE                # 上游归属、GPL-3.0 与版权说明
└── .gitignore
```

运行时产生的 `work/` 全部被 `.gitignore` 排除，不会进入版本库。

---

## 跟踪上游更新

```bash
python scripts/check_upstream.py           # 检查：无变化退出 0，有变化退出 10
python scripts/check_upstream.py --json    # 机器可读
python scripts/check_upstream.py --update  # 确认兼容后把新 HEAD 写回锁文件
```

它用 `git ls-remote` 取上游 `main` 最新提交，和 `upstream.lock.json` 比对；有变化时列出新增提交、改动文件，并在新版文件上核对补丁锚点是否仍在。发现上游更新后先评估补丁与依赖栈，改代码、跑 `py_compile` 与测试，再更新锁文件。

---

## 许可证与归属

- **本项目原创部分**（`SKILL.md`、`scripts/`、文档）：[MIT License](LICENSE)，`Copyright (c) 2026 chensida1996`。
- **上游** `KittenCN/predict_Lottery_ticket`：**GPL-3.0**，版权归原作者 KittenCN 所有。其代码**不在本仓库内**，本项目的 MIT 许可**不覆盖、也不授予对上游代码的任何权利**。

---

## 免责声明

本项目仅用于**技术研究与娱乐**，用于学习神经网络序列建模、复现开源实现、以及练习统计检验。

- 彩票开奖是独立随机事件，历史数据不包含可用于预测未来的信息。
- 本项目**不提供号码推荐**，也不构成任何投注建议。
- 请勿将任何输出用于实际投注决策。购买彩票请量力而行。
