---
name: lottery-predict
description: 复现并检验 zepen/predict_Lottery_ticket 的 LSTM+CRF 彩票序列模型（双色球/大乐透/七乐彩）。当用户提到「深度学习预测彩票」「LSTM 预测双色球」「CRF 号码序列」「predict_Lottery_ticket」「AI 彩票号码预测」，或要把某个彩票历史数据跑一遍神经网络基线、看它到底有没有预测力时使用。不做号码推荐，只做可复现训练与统计检验。
---

# 彩票 LSTM+CRF 基线实验台

把开源项目 [zepen/predict_Lottery_ticket](https://github.com/zepen/predict_Lottery_ticket) 变成可复现的实验：一条命令建环境，一条命令抓数据、训练、预测，再用 `check` 把结果换算成**有没有超出随机水平的统计判断**。

## 使用前必须知道的三件事

1. **这不是预测器。** 上游 README 自己写着「仅供娱乐」。本 skill 的价值是「把这条神经网络链路跑通并诚实打分」，不是给号码。
2. **训练参数极轻**：`epochs=1`、`batch_size=1`、`hidden_size=32`。几分钟就训完 —— 说明它是演示级模型，不是调优过的强模型。
3. **上游没有 LICENSE**。所以本 skill **不复制它的代码**，而是在运行时 `git clone` 到本地工作目录。不要把它打包进任何分发物。

## 环境要求

- `uv`（已验证 0.12.7 可用），需要 `git`
- 首次安装下载约 600 MB–1 GB（TensorFlow 2.15 + addons）
- 磁盘：约 2 GB（含 venv 与模型检查点）
- 上游钉死 **Python 3.11**（`tensorflow-cpu==2.15.0`、`tensorflow-addons==0.23.0`），本 skill 用 `uv` 自动拉 3.11，不需要装 Anaconda

## 一条命令跑通

工作目录默认 `./work`（可用环境变量 `LOTTERY_LSTM_HOME` 覆盖），里面放 `repo/`（克隆的上游代码）、`.venv/`、`logs/`。

```bash
# 1. 建环境：克隆上游 → 打补丁 → 建 py3.11 venv → 装依赖
python scripts/lottery.py setup

# 2. 抓历史数据（需要能访问 datachart.500.com）
python scripts/lottery.py data --name ssq

# 3. 训练并评估（上游自带的测试集评估会一起打印）
python scripts/lottery.py train --name ssq --split 0.7

# 4. 预测下一期（会重新访问 500.com 取最新期号）
python scripts/lottery.py predict --name ssq

# 5. 诚实打分：把模型在测试集上的表现换算成「是否超出随机水平」
python scripts/lottery.py check --name ssq --split 0.7
```

彩种参数：`ssq` 双色球 / `dlt` 大乐透 / `qlc` 七乐彩。**`qxc` 七星彩不要用**（上游配置缺失，见下）。

## 输出怎么读

`train` 会打印上游自带的评估，形如「命中 1 个球，42 期，占比 12.3%」。**这个指标不能直接用**，原因有三：

- 它比的是**同一位置**上预测值与开奖值是否相等，而号码是无序集合，位置无意义；
- 它的「测试集」是数据尾部 —— 因为 500.com 的历史是倒序，**尾部其实是最老的期号**，所以这不是时间外检验；
- 它没给随机基线，看不出「命中 1 个」到底是好是坏。

所以要看 `check` 的输出，它做了正确的事：

| 指标 | 含义 |
| --- | --- |
| `red_set_mean` | 每期红球集合命中个数的均值 |
| `red_baseline` | 完全随机时的理论期望（双色球 6×6/33 ≈ 1.091）|
| `blue_rate` | 蓝球命中率 |
| `blue_baseline` | 随机水平（1/16 = 6.25%）|
| `z` / `p` | 与随机水平的标准化差距，双侧 p 值 |

判断规则（与 `ssq-formula-lab` / `dlt-formula-lab` 的纪律一致）：

- **|z| < 1.96**（p > 0.05）→ 与随机不可区分，**无信号**，不要拿它选号；
- **|z| < 2.58** → 只能说「接近但不足以排除巧合」，需要更多期数或多次重复训练；
- 只有当 |z| ≥ 2.58 且在**多个互不重叠的时间窗口**重复出现，才值得进一步查（注意：多重比较会抬高假阳性，跑 20 次总会有一次显著）。

单次训练的结果波动很大（`epochs=1`，初始化随机）。想下结论就至少跑 5 次，看 `check` 的 z 值分布，而不是看最好看的那一次。

## 实测记录（2026-11-27，本机 Windows + 双色球全量数据）

已验证跑通：`setup → data → train → check → predict`。参考数值：

- 数据：3533 期，最新 26136 期；测试集 1056 期（位于历史最老一段）；
- 训练：红球 + 蓝球共约 2 分钟（`epochs=1`），磁盘占用约 1.7 GB（主要在 venv）；
- **正确打分结果**：红球每期集合命中均值 **1.055**，随机基线 **1.091**，z = **-1.35**，p = 0.18；
  蓝球命中率 **5.68%**，随机基线 **6.25%**，z = **-0.76**，p = 0.45；
- 结论：**与随机不可区分（无信号）**，甚至略低于随机 —— 这是这条基线该有的样子。

## 上游另一个隐蔽 bug：评估指标错位（重要）

上游 `run_train_model.py` 的评估段把 **0 基的预测值 `pred + 1` 去和 0 基的真值 `true` 比**：

```python
count = np.sum(true == pred + 1)   # true 是 0 基，pred 也是 0 基 → 系统性地错位一位
```

后果：红球「整体准确率」印出来 7.89%、蓝球印出 **0.0%**（100% 的期数「命中 0 个」），全是假象。
用正确的集合命中率重算，红球是 1.055（随机 1.091），蓝球 5.68%（随机 6.25%）。

所以**不要相信上游打印的任何命中率**，一律用 `check` 的结果。这个 bug 本 skill 不修上游代码（保持可对照），只在打分时绕开。

## 上游已知缺陷与修复

`setup` 会自动打一处补丁：

| 缺陷 | 现象 | 修复 |
| --- | --- | --- |
| `run_predict.py` 的 ssq 分支取 `m_args["sequence_len"]`，但 `config.py` 里 ssq 只有 `red_sequence_len` | 双色球预测抛 `KeyError: 'sequence_len'`，还被 `except` 吞成误导性的「模型加载失败，检查模型是否训练」| 改成 `red_sequence_len`（已实测：补后成功输出 26137 期预测）|

另外 **Windows 上必须换依赖栈**（`setup` 自动处理，仅 win32）：

| 问题 | 处理 |
| --- | --- |
| 上游钉的 `tensorflow-addons==0.23.0` **没有 Windows 轮子**（只有 manylinux/macos）| 降到 `0.20.0` |
| 但 `0.20.0` + `keras 2.15` 会报 `cannot import name 'tf_utils'` | 整栈落到 `tensorflow-cpu==2.12.0` + `keras==2.12.0` + `numpy==1.23.5`（tfa 官方支持 TF <2.13）|

Linux / macOS 仍用上游原版本，不需要改动。

不修的已知限制：

- **七星彩（`qxc`）不可用**：`config.py` 的 `model_args` 只有 `ssq / dlt / qlc`，README 宣称支持但训练/预测都会 KeyError。要用得自己补配置（红球每位 0–9 → `red_n_class: 10`，蓝球 0–14 → `blue_n_class: 15`），本 skill 不代劳。
- **数据源脆弱**：`get_data.py` 用 `curl_cffi` 伪装 Chrome 爬 `datachart.500.com`，站点改版或加风控就会失效，报错先看网页能不能打开。
- **依赖老化**：`tensorflow-addons` 已停止维护，`tf.compat.v1` 图模式已被上游弃用。Python 别升到 3.13，否则装不上。

## 和已有 skill 的关系

这台机器上已有 `ssq-formula-lab`、`dlt-formula-lab`、`kl8-formula-lab`，它们靠多条独立链路（频率/卡方/遗漏/马尔可夫/蒙特卡洛）互相裁判，纪律是「单一通道不出结论」。

本 skill 是**补充的第四条通道：深度学习基线**。用法应该是：

1. 先用对应 formula-lab 做统计刻画；
2. 再用本 skill 跑神经网络基线；
3. 两边都指向「无信号」时，结论就是「没有可用规律」—— 这就是最有价值的结果，别去找能「看起来准」的参数。

## 排错

| 症状 | 原因与处理 |
| --- | --- |
| `请执行 get_data.py 进行数据下载` | 没跑 `data`，或 `data/<彩种>/data.csv` 不存在 |
| `模型加载失败，检查模型是否训练` + 底层是 `KeyError: 'sequence_len'` | 补丁没打上，重跑 `setup`（注意：`setup` 会先 `git pull`，本地改动会阻止拉取但不影响补丁）|
| 抓最新期号时 `curl: (28) Connection timed out` | 500.com 偶发超时，重试一次通常就好；连续失败说明网络或风控 |
| 爬虫返回空/解析失败 | 500.com 风控或改版；换个网络、稍后再试 |
| `Could not load dynamic library 'cudart64*'` | 无害，用的是 CPU 版 |
| 装依赖卡住或报 wheel 不兼容 | 确认走的是 `work/.venv` 的 py3.11，不是系统的 3.13 |