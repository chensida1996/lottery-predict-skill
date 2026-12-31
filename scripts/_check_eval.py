#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""滚动时间外诚实打分（KittenCN v2.0）。

口径：
  * 按时间顺序取最近 N 期做检验；
  * 对每个随机种子，先用检验段之前的所有历史训练红/蓝球模型；
  * 对检验段逐期滚动：只用该期之前的数据预测该期，打分后才把该期真实开奖纳入并更新模型；
  * 命中用集合交集，随机基线用超几何分布均值/方差，报告 z 与双侧 p；
  * 分前区/后区（红球/蓝球）报告，并给出多个随机种子的分布与结论。

必须以 cwd = 上游仓库根目录运行（需要 from src... import）。
用法：python _check_eval.py --name ssq --draws 5 --seeds 42,43,44
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
try:
    import src.bootstrap  # noqa: F401
except Exception:
    pass

import numpy as np
import tensorflow as tf

from src.config import get_lottery_config
from src.data_fetcher import load_history
from src.modeling import build_models_for_lottery


def hyper_mean_var(n_pick: int, n_draw: int, n_class: int) -> tuple[float, float]:
    p = n_draw / n_class
    mean = n_pick * p
    var = n_pick * p * (1.0 - p) * (n_class - n_pick) / (n_class - 1)
    return float(mean), float(var)


def z_and_p(obs_mean: float, base_mean: float, base_var: float, periods: int) -> tuple[float, float]:
    if periods <= 1 or base_var <= 0:
        return 0.0, 1.0
    se = math.sqrt(base_var / periods)
    z = (obs_mean - base_mean) / se
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return float(z), float(p)


def build_array(frame, prefix: str, count: int, num_classes: int):
    cols = [f"{prefix}_{i}" for i in range(1, count + 1)]
    vals = frame[cols].to_numpy(dtype=np.int32)
    needs_offset = bool(vals.size and vals.min() >= 1 and vals.max() <= num_classes)
    arr = vals - 1 if needs_offset else vals
    return arr, needs_offset


def make_windows(arr: np.ndarray, upto: int, window: int):
    # 目标下标 j ∈ [window, upto-1]，输入只用 j 之前 window 期
    xs, ys = [], []
    for j in range(window, upto):
        xs.append(arr[j - window:j])
        ys.append(arr[j])
    return np.asarray(xs, dtype=np.int32), np.asarray(ys, dtype=np.int32)


def greedy_distinct(probs: np.ndarray, count: int) -> list[int]:
    probs = np.asarray(probs, dtype=float)
    if probs.ndim == 1:
        probs = probs.reshape(1, -1)
    chosen: set[int] = set()
    result: list[int] = []
    for i in range(count):
        p = probs[i].copy()
        for idx in chosen:
            if 0 <= idx < len(p):
                p[idx] = -1.0
        pick = int(np.argmax(p))
        chosen.add(pick)
        result.append(pick)
    return result


def validate(pred: list[int], count: int, high: int, label: str) -> None:
    if len(pred) != count or len(set(pred)) != len(pred) or any(v < 1 or v > high for v in pred):
        raise ValueError(f"{label} 预测结果非法: {pred}")


def run_seed(
    seed: int,
    cfg,
    window: int,
    batch_size: int,
    red_epochs: int,
    blue_epochs: int,
    red_arr: np.ndarray,
    red_offset: bool,
    blue_arr: np.ndarray,
    blue_offset: bool,
    test_start: int,
) -> dict:
    tf.keras.backend.clear_session()
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    models = build_models_for_lottery(cfg, window)
    x_red, y_red = make_windows(red_arr, test_start, window)
    x_blue, y_blue = make_windows(blue_arr, test_start, window)
    if x_red.shape[0] == 0:
        raise SystemExit("训练数据不足：请减少 --draws 或 --window")
    models["red"].fit(x_red, y_red, batch_size=batch_size, epochs=red_epochs, shuffle=True, verbose=0)
    models["blue"].fit(x_blue, y_blue, batch_size=batch_size, epochs=blue_epochs, shuffle=True, verbose=0)

    n = len(red_arr)
    red_hits: list[int] = []
    blue_hits: list[int] = []

    for t in range(test_start, n):
        # 预测第 t 期：输入只含 t 之前 window 期
        xr = red_arr[t - window:t].reshape(1, window, cfg.red.sequence_len).astype(np.int32)
        rp = models["red"].predict(xr, verbose=0)
        rp = np.asarray(rp, dtype=float).reshape(cfg.red.sequence_len, cfg.red.num_classes)
        r_choice = greedy_distinct(rp, cfg.red.sequence_len)
        r_pred = [int(v) + (1 if red_offset else 0) for v in r_choice]
        validate(r_pred, cfg.red.sequence_len, cfg.red.num_classes, "红球/前区")
        r_true = [int(v) + (1 if red_offset else 0) for v in red_arr[t].tolist()]
        red_hits.append(len(set(r_pred) & set(r_true)))

        xb = blue_arr[t - window:t].reshape(1, window, cfg.blue.sequence_len).astype(np.int32)
        bp = models["blue"].predict(xb, verbose=0)
        bp = np.asarray(bp, dtype=float).reshape(cfg.blue.sequence_len, cfg.blue.num_classes)
        b_choice = greedy_distinct(bp, cfg.blue.sequence_len)
        b_pred = [int(v) + (1 if blue_offset else 0) for v in b_choice]
        validate(b_pred, cfg.blue.sequence_len, cfg.blue.num_classes, "蓝球/后区")
        b_true = [int(v) + (1 if blue_offset else 0) for v in blue_arr[t].tolist()]
        blue_hits.append(len(set(b_pred) & set(b_true)))

        # 打分结束后，才把第 t 期真实开奖用于更新模型，供下一期预测
        models["red"].fit(
            red_arr[t - window:t].reshape(1, window, cfg.red.sequence_len),
            red_arr[t].reshape(1, cfg.red.sequence_len),
            batch_size=1, epochs=1, shuffle=False, verbose=0,
        )
        models["blue"].fit(
            blue_arr[t - window:t].reshape(1, window, cfg.blue.sequence_len),
            blue_arr[t].reshape(1, cfg.blue.sequence_len),
            batch_size=1, epochs=1, shuffle=False, verbose=0,
        )

    periods = len(red_hits)
    red_base, red_var = hyper_mean_var(cfg.red.sequence_len, cfg.red.sequence_len, cfg.red.num_classes)
    blue_base, blue_var = hyper_mean_var(cfg.blue.sequence_len, cfg.blue.sequence_len, cfg.blue.num_classes)
    red_mean = float(np.mean(red_hits))
    blue_mean = float(np.mean(blue_hits))
    rz, rp = z_and_p(red_mean, red_base, red_var, periods)
    bz, bp = z_and_p(blue_mean, blue_base, blue_var, periods)
    del models
    return {
        "seed": seed,
        "red": {"mean": red_mean, "baseline": red_base, "z": rz, "p": rp, "hits": red_hits},
        "blue": {"mean": blue_mean, "baseline": blue_base, "z": bz, "p": bp, "hits": blue_hits},
    }


def summarize(component: str, seed_results: list[dict], base: float, var: float) -> dict:
    means = [r[component]["mean"] for r in seed_results]
    zs = [r[component]["z"] for r in seed_results]
    ps = [r[component]["p"] for r in seed_results]
    return {
        "baseline": base,
        "baseline_var": var,
        "per_seed": [
            {
                "seed": r["seed"],
                "mean": r[component]["mean"],
                "z": r[component]["z"],
                "p": r[component]["p"],
                "hits": r[component]["hits"],
            }
            for r in seed_results
        ],
        "summary": {
            "mean_of_seeds": float(np.mean(means)),
            "sd_of_seeds": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
            "min_seed_mean": float(np.min(means)),
            "max_seed_mean": float(np.max(means)),
            "z_min": float(np.min(zs)),
            "z_max": float(np.max(zs)),
            "p_min": float(np.min(ps)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="KittenCN 滚动时间外诚实打分")
    ap.add_argument("name_pos", nargs="?", default=None, help="旧位置参数：ssq / dlt")
    ap.add_argument("split_pos", nargs="?", default=None, help="旧位置参数：已忽略")
    ap.add_argument("--name", default=None)
    ap.add_argument("--draws", type=int, default=5, help="最近多少期做滚动检验，默认 5")
    ap.add_argument("--seeds", default="42,43,44", help="逗号分隔随机种子，默认 42,43,44")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--red-epochs", type=int, default=10)
    ap.add_argument("--blue-epochs", type=int, default=10)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    name = (args.name or args.name_pos or "ssq").lower().strip()
    cfg = get_lottery_config(name)
    if cfg.code not in {"ssq", "dlt"}:
        raise SystemExit(f"不支持的彩种：{name}（仅支持 ssq / dlt）")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("--seeds 不能为空")
    if args.draws < 1:
        raise SystemExit("--draws 必须 >= 1")

    df = load_history(name)
    df = df.copy()
    df["_issue_num"] = df["期数"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    df = df.sort_values("_issue_num").reset_index(drop=True)
    n = len(df)
    if n <= args.window + args.draws + 5:
        raise SystemExit(f"历史数据太少：{n} 期，无法留出 {args.draws} 期做滚动检验")
    test_start = n - args.draws
    test_issues = [f"{int(v):05d}" for v in df.loc[test_start:, "_issue_num"].tolist()]

    red_arr, red_offset = build_array(df, "红球", cfg.red.sequence_len, cfg.red.num_classes)
    blue_arr, blue_offset = build_array(df, "蓝球", cfg.blue.sequence_len, cfg.blue.num_classes)

    seed_results = []
    for seed in seeds:
        print(f"[check] seed={seed}：初始训练至第 {test_issues[0]} 期之前，滚动检验 {args.draws} 期…", flush=True)
        seed_results.append(run_seed(
            seed=seed, cfg=cfg, window=args.window, batch_size=args.batch_size,
            red_epochs=args.red_epochs, blue_epochs=args.blue_epochs,
            red_arr=red_arr, red_offset=red_offset,
            blue_arr=blue_arr, blue_offset=blue_offset,
            test_start=test_start,
        ))

    red_base, red_var = hyper_mean_var(cfg.red.sequence_len, cfg.red.sequence_len, cfg.red.num_classes)
    blue_base, blue_var = hyper_mean_var(cfg.blue.sequence_len, cfg.blue.sequence_len, cfg.blue.num_classes)
    red_summary = summarize("red", seed_results, red_base, red_var)
    blue_summary = summarize("blue", seed_results, blue_base, blue_var)

    max_abs_z = max(
        max(abs(x) for x in [r["red"]["z"] for r in seed_results]),
        max(abs(x) for x in [r["blue"]["z"] for r in seed_results]),
    )
    if max_abs_z < 1.96:
        verdict = "no_signal"
        verdict_text = "无信号：红蓝/前后区都落在随机波动范围内，不要用它选号。"
    elif max_abs_z < 2.58:
        verdict = "borderline"
        verdict_text = "接近但不足以排除巧合（0.05 边缘）；多随机种子与多次比较会抬高假阳性，需独立复验。"
    else:
        verdict = "deviated"
        verdict_text = (
            "出现超过 2.58 的偏离；先检查数据与口径，再在互不重叠的时间窗口独立复验，"
            "多重比较会抬高假阳性，不能直接当预测力。"
        )

    red_label = "前区" if name == "dlt" else "红球"
    blue_label = "后区" if name == "dlt" else "蓝球"
    print()
    print(f"彩种 {name} | 协议 walk_forward_online（每期只用此前数据，预测后才更新）")
    print(f"检验期 {test_issues[0]} → {test_issues[-1]}（{args.draws} 期）| 种子 {seeds}")
    print(f"训练配置 window={args.window} batch={args.batch_size} red_epochs={args.red_epochs} blue_epochs={args.blue_epochs}")
    print()
    print(f"┌─ {red_label}（集合命中）")
    print(f"│ 随机基线 {red_base:.4f}（每期命中个数期望）")
    for item in red_summary["per_seed"]:
        print(f"│ seed={item['seed']}  均值={item['mean']:.4f}  z={item['z']:+.2f}  p={item['p']:.3f}  hits={item['hits']}")
    rs = red_summary["summary"]
    print(f"│ 种子分布：均值 {rs['mean_of_seeds']:.4f}  标准差 {rs['sd_of_seeds']:.4f}  范围 [{rs['min_seed_mean']:.4f}, {rs['max_seed_mean']:.4f}]  z范围 [{rs['z_min']:+.2f}, {rs['z_max']:+.2f}]")
    print(f"├─ {blue_label}（集合命中）")
    print(f"│ 随机基线 {blue_base:.4f}")
    for item in blue_summary["per_seed"]:
        print(f"│ seed={item['seed']}  均值={item['mean']:.4f}  z={item['z']:+.2f}  p={item['p']:.3f}  hits={item['hits']}")
    bs = blue_summary["summary"]
    print(f"│ 种子分布：均值 {bs['mean_of_seeds']:.4f}  标准差 {bs['sd_of_seeds']:.4f}  范围 [{bs['min_seed_mean']:.4f}, {bs['max_seed_mean']:.4f}]  z范围 [{bs['z_min']:+.2f}, {bs['z_max']:+.2f}]")
    print("└─")
    print()
    print(f"结论：{verdict_text}")

    payload = {
        "name": name,
        "protocol": "walk_forward_online",
        "window": args.window,
        "batch_size": args.batch_size,
        "draws": args.draws,
        "test_issues": test_issues,
        "seeds": seeds,
        "red_epochs": args.red_epochs,
        "blue_epochs": args.blue_epochs,
        "red": red_summary,
        "blue": blue_summary,
        "verdict": verdict,
        "verdict_text": verdict_text,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.json_out:
        out = Path(args.json_out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
