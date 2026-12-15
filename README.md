# lottery-predict-skill

把开源项目 **[zepen/predict_Lottery_ticket](https://github.com/zepen/predict_Lottery_ticket)** 的 LSTM + CRF 彩票序列模型，变成一条可复现、可诚实打分的实验流程。

> **这不是预测器，也不是选号工具。** 上游 README 自己写着「仅供娱乐」。本项目的价值是：把这条神经网络链路跑通，然后用正确的统计口径算出它**到底有没有超出随机水平**。

---

## 这是什么

一个技能（Skill）包 + 命令行驱动，把「建环境 → 抓历史数据 → 训练 → 预测 → 打分」串成五条命令：

```bash
python scripts/lottery.py setup                        # 克隆上游 + 打补丁 + 建 Python 3.11 环境
python scripts/lottery.py data    --name ssq           # 抓取历史开奖数据
python scripts/lottery.py train   --name ssq --split 0.7
python scripts/lottery.py predict --name ssq
python scripts/lottery.py check   --name ssq --split 0.7  # 诚实打分：是否超出随机水平
```

彩种参数：`ssq` 双色球 / `dlt` 大乐透 / `qlc` 七乐彩。

---

## 与上游的关系（重要）

**本项目不是上游的官方版本，与上游作者无关，也未获得其背书。**

| 项目 | 说明 |
| --- | --- |
| 上游仓库 | https://github.com/zepen/predict_Lottery_ticket |
| 上游作者 | zepen |
| 上游许可证 | **无**（仓库没有 LICENSE 文件，GitHub 未识别到许可证 → 默认「保留所有权利」） |
| 本项目性质 | 独立的外层编排与统计评估工具，**不包含上游代码** |

### 本仓库不复制上游代码

正因为上游没有许可证，本项目**不复制、不打包、不再分发**上游的任何源码或数据。`setup` 命令在你本机**运行时**用 `git clone` 从上游地址拉一份副本到 `./work/repo`，那份副本只存在于你的机器上。

本仓库里自己的代码只有 `SKILL.md` 和 `scripts/` 下的两个 Python 文件，它们做的是「调用上游」和「评估上游」，不含上游实现。

上游的版权归原作者 zepen 所有，本项目不主张任何权利。详见 [NOTICE](NOTICE)。

---

## 与上游的差异

本项目的几个文件都不是上游的下游分支，而是独立的外层，主要差异：

**1. 修补了上游一个会导致预测直接失败的问题**
`run_predict.py` 的双色球分支取 `m_args["sequence_len"]`，但 `config.py` 里双色球只有 `red_sequence_len`，于是抛 `KeyError`，还被 `except` 吞成误导性的「模型加载失败，检查模型是否训练」。`setup` 会自动把它改成 `red_sequence_len`。

**2. Windows 上换了一套可用的依赖栈**
上游钉的 `tensorflow-addons==0.23.0` 没有 Windows 轮子；降到 `0.20.0` 又会和 `keras 2.15` 冲突。`setup` 在 Windows 上自动落到 `tensorflow-cpu==2.12.0 / keras==2.12.0 / tensorflow-addons==0.20.0 / numpy==1.23.5`；Linux 和 macOS 保持上游原版本。

**3. 用正确的口径重新打分（本项目最有价值的部分）**
上游自带的评估比的是「同一位置」上预测值与开奖值是否相等，但号码是无序集合，位置没有意义，所以它打印的命中率（红球 7.89%、蓝球 0.0%）是假象。`check` 改用**集合交集**，并给出**超几何随机基线**与 `z / p` 值：

| 指标 | 含义 |
| --- | --- |
| `red_set_mean` | 每期红球集合命中个数的均值 |
| `red_baseline` | 完全随机时的理论期望（双色球 6×6/33 ≈ 1.091） |
| `blue_rate` / `blue_baseline` | 蓝球命中率 / 随机水平（1/16 = 6.25%） |
| `z` / `p` | 与随机水平的标准化差距，双侧 p 值 |

判断规则：`|z| < 1.96`（p > 0.05）→ 与随机不可区分，**无信号**；`|z| < 2.58` → 只能说接近但不足以排除巧合；只有 `|z| ≥ 2.58` 且在多个互不重叠的时间窗口重复出现，才值得进一步查（注意多重比较会抬高假阳性）。

还有一点容易误读：500.com 的历史数据是**倒序**的，所以上游所谓「测试集」（数据尾部）其实是最老的期号，**这不是时间外检验**。`check` 会明确打印评估区间。

---

## 环境要求

- Python 3.11（由 `uv` 自动拉取，不需要手动装 Anaconda）
- [`uv`](https://docs.astral.sh/uv/)（已在 0.12.7 上验证）与 `git`
- 首次安装需要下载约 600 MB – 1 GB（TensorFlow 2.x + addons）
- 磁盘约 2 GB（含虚拟环境与模型检查点）
- 抓数据需要能访问 `datachart.500.com`

工作目录默认 `./work`，可用环境变量 `LOTTERY_LSTM_HOME` 覆盖，里面会放 `repo/`（上游克隆）、`.venv/`、`logs/`。

---

## 安装与使用

```bash
git clone <本仓库地址>
cd lottery-predict-skill

# 1. 建环境：克隆上游 → 打补丁 → 建 py3.11 venv → 装依赖
python scripts/lottery.py setup

# 2. 抓历史数据
python scripts/lottery.py data --name ssq

# 3. 训练（上游自带的评估会一起打印，但别信它的命中率）
python scripts/lottery.py train --name ssq --split 0.7

# 4. 预测下一期（会重新访问 500.com 取最新期号）
python scripts/lottery.py predict --name ssq

# 5. 诚实打分
python scripts/lottery.py check --name ssq --split 0.7
```

`--split` 必须大于 0.5（上游限制），默认 0.7。

如果你用的是支持 Skill 的客户端，也可以把整个目录当作一个 Skill 装入，由模型按 `SKILL.md` 的描述自动触发。

### 实测参考（2026-11-27，Windows，双色球全量数据）

- 数据 3533 期，测试集 1056 期（位于历史最老一段）
- 训练约 2 分钟（`epochs=1`、`batch_size=1`、`hidden_size=32`，上游是演示级配置）
- 打分结果：红球每期集合命中均值 **1.055**（随机 1.091，z = −1.35，p = 0.18）；蓝球命中率 **5.68%**（随机 6.25%，z = −0.76，p = 0.45）
- 结论：**与随机不可区分，无信号** —— 这正是这条基线应有的样子

单次训练波动很大（`epochs=1` 且初始化随机），想下结论请至少跑 5 次看 z 值分布，而不是挑最好看的那一次。

---

## 目录结构

```
lottery-predict-skill/
├── SKILL.md              # 技能定义：触发条件、用法、排错、已知缺陷
├── scripts/
│   ├── lottery.py        # 驱动：setup / data / train / predict / check
│   ├── _check_eval.py    # 诚实打分：集合命中 + 随机基线 + z/p
│   ├── check_upstream.py # 巡检：上游有没有更新、补丁会不会失效
│   └── schedule-checks/
│       └── lottery-predict-skill.mjs   # 定时任务的前置闸门（无变化就直接跳过）
├── upstream.lock.json    # 锁定的上游提交（本项目验证过的那一版）
├── README.md
├── README.en.md
├── LICENSE               # MIT，仅覆盖本仓库原创代码
├── NOTICE                # 上游归属与版权说明
└── .gitignore
```

运行时产生的 `work/`（上游克隆、虚拟环境、日志、数据、模型）全部被 `.gitignore` 排除，不会进入版本库。

---

## 跟踪上游更新

上游是别人在维护的项目，会变；本项目又靠字符串匹配给上游打补丁，所以上游一改就可能失效。为此仓库里带了一个巡检脚本：

```bash
python scripts/check_upstream.py           # 检查：无变化退出 0，有变化退出 10
python scripts/check_upstream.py --json    # 机器可读
python scripts/check_upstream.py --update  # 确认兼容后把新 HEAD 写回锁文件
```

它做三件事：

1. 用 `git ls-remote` 取上游 `master` 最新提交，和 [`upstream.lock.json`](upstream.lock.json) 里锁定的提交比对；
2. 有变化时，列出新增提交、改动文件，并标出其中**影响本项目**的（`run_predict.py` / `requirements.txt` / `config.py` / `modeling.py` / `get_data.py`）；
3. 在**新版文件**上逐个核对补丁锚点还在不在 —— `✓ 可打` / `= 上游已自行修复` / `✗ 锚点消失，需重写补丁`。

发现上游更新后的处理顺序：先看补丁锚点，再看依赖钉版本（上游若把 TensorFlow 挪到 2.16+，Windows 那套 `WIN_STACK` 要重新验证），然后改代码、跑 `py_compile`、更新 `upstream.lock.json`，最后**开分支提 PR**（见下节）。

当前锁定：`f500eb1`（2026-12-11）。这一版相对上次验证的 `20ad8d2` 有 2 个提交（`47fdd27`、`f500eb1`，2026-12-05 / 12-11），只动了上游 `README.md` 与 `img/logo.png`（去掉 README 顶部 logo 引用、把在线预测地址改成 `https://ai-spinach.xyz/`、更新日志加空行）；`run_predict.py` / `requirements.txt` / `config.py` / `modeling.py` / `get_data.py` 全部未变，补丁锚点仍在，不受影响。

> 注意：`upstream.lock.json` 记录的是「本仓库验证过的上游版本」，不是「上游最新版本」。`--update` 应该在上游改动**确认兼容之后**再执行，否则巡检会假装没变化。

### 自动巡检

`scripts/schedule-checks/lottery-predict-skill.mjs` 是一个前置闸门：它跑上面的检查脚本，**上游没变化就以退出码 2 让本轮空转**（不启动模型、不消耗额度），只有真有更新才放行给 agent 去判断要不要适配；检查本身出错（网络失败等）以退出码 1 阻止本轮并记一次失败，避免静默漏检。配合每周定时任务使用，平时完全安静。

### 适配流程：一律走分支 + PR

巡检发现上游有更新时，**不会直接改 `main`**，哪怕只是 README 里改了一行群号。固定流程：

```bash
git switch main && git pull --ff-only
git switch -c upstream-sync/2026-12-07          # 日期取当天

# 按影响范围改：补丁锚点 / 锁文件 / README 缺陷表
python scripts/check_upstream.py --update       # 无影响时只需这一步
python -m py_compile scripts/lottery.py scripts/_check_eval.py scripts/check_upstream.py

git commit -am "chore: sync upstream <old> -> <new>"
git push -u origin upstream-sync/2026-12-07
gh pr create --base main --head upstream-sync/2026-12-07 \
  --title "chore: sync upstream <old> -> <new>" --body-file <(…)
```

PR 正文必须写清四件事，缺一不可：

1. **上游旧 / 新 commit**（含提交信息与日期）；
2. **受影响文件**，并标出其中影响本项目的（`run_predict.py` / `requirements.txt` / `config.py` / `modeling.py` / `get_data.py`）；
3. **补丁锚点检查结果**，逐条列出 `✓ 可打` / `= 上游已修复` / `✗ 需重写`；
4. **跑过的检查、未验证项、风险**。

PR 只创建、不合并：**不会自动 merge、不会打 tag、不会发 Release**，等人工审。上游没有变化时不会产生任何分支或 PR。

> 之所以连「只改了一行 README」也要走 PR：这类改动最容易让人以为「反正没影响」，但恰恰是唯一能验证补丁锚点是否还健在的机会，留一条 PR 记录比事后猜便宜。

## 已知限制

- **七星彩（`qxc`）不可用**：上游 `config.py` 的 `model_args` 只有 `ssq / dlt / qlc`，README 虽宣称支持，但训练和预测都会 `KeyError`。
- **数据源脆弱**：`get_data.py` 用 `curl_cffi` 伪装浏览器爬 `datachart.500.com`，站点改版或加风控就会失效。
- **依赖老化**：`tensorflow-addons` 已停止维护，`tf.compat.v1` 图模式已被上游弃用。Python 不要升到 3.13。
- 本项目**不修复**上游的评估指标错位问题（保持可对照），只在打分时绕开。

---

## 许可证与归属

- **本项目原创部分**（`SKILL.md`、`scripts/`、文档）：[MIT License](LICENSE)，`Copyright (c) 2026 chensida1996`。
- **上游** `zepen/predict_Lottery_ticket`：**未提供开源许可证**，版权归原作者 zepen 所有。其代码**不在本仓库内**，本项目的 MIT 许可**不覆盖、也不授予对上游代码的任何权利**。本项目不复制、不分发其代码，因此不涉及对上游代码的再分发。

换句话说：MIT 只覆盖本仓库自己写的那一层（编排、补丁、打分、文档）。不要据此认为上游代码也可以自由使用 —— 上游没有许可证，用它需要直接联系原作者。

**本项目不是上游官方版本，与上游作者无隶属、合作或背书关系。**

---

## 免责声明

本项目仅用于**技术研究与娱乐**，用于学习神经网络序列建模、复现论文/开源实现、以及练习统计检验。

- 彩票开奖是独立随机事件，历史数据不包含可用于预测未来的信息。
- 本项目**不提供号码推荐**，也不构成任何投注建议。
- 请勿将任何输出用于实际投注决策。购买彩票请量力而行。
