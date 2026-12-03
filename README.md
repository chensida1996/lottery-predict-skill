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
│   └── _check_eval.py    # 诚实打分：集合命中 + 随机基线 + z/p
├── README.md
├── README.en.md
├── LICENSE               # MIT，仅覆盖本仓库原创代码
├── NOTICE                # 上游归属与版权说明
└── .gitignore
```

运行时产生的 `work/`（上游克隆、虚拟环境、日志、数据、模型）全部被 `.gitignore` 排除，不会进入版本库。

---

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
