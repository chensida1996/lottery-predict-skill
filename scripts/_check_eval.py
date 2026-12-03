#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诚实打分：用训练好的检查点在上游「测试集」上做集合命中统计，并对照随机基线。

与上游 run_train_model.py 的差异（也是存在的理由）：
  * 上游按「同一位置」比预测值和开奖值；号码是无序集合，位置无意义 → 这里用集合交集；
  * 上游只报占比，没有随机基线 → 这里给出超几何期望、标准差与 z / p 值；
  * 上游的「测试集」是数据尾部，而 500.com 历史是倒序 → 尾部其实是最老期号，
    所以这不是时间外检验。这里明确标注评估区间，别把它当成「未来预测能力」。

必须以 cwd = 上游仓库根目录运行（需要 from config import ...）。
用法：python _check_eval.py ssq 0.7
"""
import json
import math
import os
import sys

# 以脚本绝对路径启动时 sys.path[0] 是脚本目录，需要把上游仓库根（cwd）放进来才能 import config
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import tensorflow as tf

from config import name_path, model_args, model_path, data_file_name, pred_key_name

CUT = {"ssq": 6, "dlt": 5, "qlc": 7}
BALL_COUNT = {"ssq": 1, "dlt": 2, "qlc": 1}


def build_windows(values, windows):
    x, y = [], []
    for i in range(len(values) - windows - 1):
        sub = values[i:i + windows + 1]
        x.append(sub[1:])
        y.append(sub[0])
    return np.array(x), np.array(y)


def hyper_mean_var(n_pick, n_draw, n_class):
    p = n_draw / n_class
    mean = n_pick * p
    var = n_pick * p * (1 - p) * (n_class - n_pick) / (n_class - 1)
    return mean, var


def z_and_p(obs_mean, base_mean, base_var, periods):
    if periods <= 1 or base_var <= 0:
        return 0.0, 1.0
    se = math.sqrt(base_var / periods)
    z = (obs_mean - base_mean) / se
    p = math.erfc(abs(z) / math.sqrt(2))
    return z, p


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "ssq"
    split = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
    if name not in CUT:
        raise SystemExit(f"不支持的彩种：{name}")

    tf.compat.v1.disable_eager_execution()
    m = model_args[name]["model_args"]
    windows = m["windows_size"]
    cut = CUT[name]
    red_n = m["red_n_class"]
    blue_n = m["blue_n_class"]
    blue_pick = BALL_COUNT[name]

    df = pd.read_csv(f"{name_path[name]['path']}{data_file_name}")
    total = len(df)
    start_idx = int(total * split)
    test_df = df.iloc[start_idx:]
    arr = test_df.iloc[:, 2:].values.astype(int)
    x, y = build_windows(arr, windows)
    if len(x) == 0:
        raise SystemExit("测试集太小，换一个更小的 --split 或补更多历史数据")

    first_period = str(test_df.iloc[-1, 1]) if len(test_df) else "?"
    last_period = str(test_df.iloc[0, 1]) if len(test_df) else "?"
    print(f"数据总期数 {total}，测试集 {len(test_df)} 期（期号 {first_period} → {last_period}，位于历史最老一段）")
    print(f"评估窗口数 {len(x)}，windows_size={windows}")

    # 输入要转成 0 基（模型内部 0 基）；标签保持开奖号的 1 基，用于集合比对
    xr, yr = x[:, :, :cut] - 1, y[:, :cut]
    xb, yb = x[:, :, cut:] - 1, y[:, cut:]

    key = json.load(open(f"{model_path}/{name}/{pred_key_name}", encoding="utf-8"))
    red_meta = f"{model_args[name]['path']['red']}red_ball_model.ckpt.meta"
    blue_meta = f"{model_args[name]['path']['blue']}blue_ball_model.ckpt.meta"

    red_graph = tf.Graph()
    with red_graph.as_default():
        red_saver = tf.compat.v1.train.import_meta_graph(red_meta)
    red_sess = tf.compat.v1.Session(graph=red_graph)
    red_saver.restore(red_sess, f"{model_args[name]['path']['red']}red_ball_model.ckpt")
    red_node = red_graph.get_tensor_by_name(key["红球"])

    blue_graph = tf.Graph()
    with blue_graph.as_default():
        blue_saver = tf.compat.v1.train.import_meta_graph(blue_meta)
    blue_sess = tf.compat.v1.Session(graph=blue_graph)
    blue_saver.restore(blue_sess, f"{model_args[name]['path']['blue']}blue_ball_model.ckpt")
    blue_node = blue_graph.get_tensor_by_name(key["蓝球"])

    red_hits, blue_hits = [], []
    for i in range(len(xr)):
        pred_r = np.asarray(red_sess.run(red_node, feed_dict={
            "inputs:0": xr[i:i + 1],
            "sequence_length:0": np.array([cut]),
        }))[0] + 1
        pred_r = np.clip(pred_r, 1, red_n)
        true_r = yr[i]
        red_hits.append(len(set(pred_r.tolist()) & set(true_r.tolist())))

        if name in ("ssq", "qlc"):
            pred_b = int(np.asarray(blue_sess.run(blue_node, feed_dict={
                "inputs:0": xb[i:i + 1, :, 0],
            }))[0]) + 1
            pred_b = int(np.clip(pred_b, 1, blue_n))
            blue_hits.append(1 if pred_b == int(yb[i][0]) else 0)
        else:
            pred_b = np.asarray(blue_sess.run(blue_node, feed_dict={
                "inputs:0": xb[i:i + 1],
                "sequence_length:0": np.array([blue_pick]),
            }))[0] + 1
            pred_b = np.clip(pred_b, 1, blue_n)
            blue_hits.append(len(set(pred_b.tolist()) & set(yb[i].tolist())))

    red_sess.close()
    blue_sess.close()

    periods = len(red_hits)
    red_mean = float(np.mean(red_hits))
    blue_mean = float(np.mean(blue_hits))
    red_base, red_var = hyper_mean_var(cut, cut, red_n)
    blue_base, blue_var = hyper_mean_var(blue_pick, blue_pick, blue_n)
    rz, rp = z_and_p(red_mean, red_base, red_var, periods)
    bz, bp = z_and_p(blue_mean, blue_base, blue_var, periods)

    dist = {k: int(v) for k, v in sorted(pd.Series(red_hits).value_counts().items())}

    print()
    print("┌─ 红球（集合命中）")
    print(f"│ 每期命中均值   {red_mean:.3f}   随机基线 {red_base:.3f}")
    print(f"│ z = {rz:+.2f}   p = {rp:.3f}")
    print(f"│ 命中分布       {dist}")
    print("├─ 蓝球")
    print(f"│ 每期命中均值   {blue_mean:.3f}   随机基线 {blue_base:.3f}")
    print(f"│ z = {bz:+.2f}   p = {bp:.3f}")
    print("└─")
    print()

    if max(abs(rz), abs(bz)) < 1.96:
        verdict = "无信号：红蓝都落在随机波动范围内，不要用它选号。"
    elif max(abs(rz), abs(bz)) < 2.58:
        verdict = "接近但不足以排除巧合（0.05 边缘）；单次训练波动很大，需多次重复再判断。"
    else:
        verdict = ("出现超过 2.58 的偏离。先检查是否是评估区间/数据问题，"
                   "再在互不重叠的时间窗口重复验证；多重比较会抬高假阳性。")
    print(f"结论：{verdict}")
    print(json.dumps({
        "play": name, "split": split, "periods": periods,
        "red": {"mean": red_mean, "baseline": red_base, "z": rz, "p": rp, "dist": dist},
        "blue": {"mean": blue_mean, "baseline": blue_base, "z": bz, "p": bp},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()