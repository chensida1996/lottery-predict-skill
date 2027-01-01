#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 KittenCN 已训练模型导出下一期预测 JSON（兼容原 local-adapter 结构）。

必须以 cwd = 上游仓库根目录运行（需要 from src... import）。
输出字段：
  name, current_issue, predict_issue, single_prediction,
  groups（恰好 1 组，含 source/red/blue）, red_ranking/red_scores,
  blue_ranking/blue_scores
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, os.getcwd())
try:
    import src.bootstrap  # noqa: F401
except Exception:
    pass

import numpy as np

from src.config import PATHS, ensure_runtime_directories, get_lottery_config
from src.data_fetcher import load_history
from src.pipeline import load_trained_models
from src.preprocessing import prepare_training_arrays
from _issue_utils import next_issue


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


def pick_window(code: str, requested: int | None, default_window: int) -> int:
    if requested is not None:
        return int(requested)
    model_root = PATHS["model"] / code
    if model_root.exists():
        windows = []
        for p in model_root.iterdir():
            if p.is_dir() and p.name.startswith("window_"):
                tail = p.name.split("_")[-1]
                if tail.isdigit():
                    windows.append(int(tail))
        if windows:
            return max(windows)
    return int(default_window)


def scores_and_ranking(probs: np.ndarray, num_classes: int) -> tuple[list[str], dict[str, float]]:
    # 与现有 local-adapter 一致：各球位 softmax 概率的均值（描述模型内部倾斜，不是中奖概率）
    per_class = np.mean(np.asarray(probs, dtype=float), axis=0)
    numbers = list(range(1, num_classes + 1))
    ranking = sorted(numbers, key=lambda n: (-per_class[n - 1], n))
    scores = {f"{n:02d}": round(float(per_class[n - 1]), 6) for n in ranking}
    return [f"{n:02d}" for n in ranking], scores


def validate_numbers(values: list[int], count: int, high: int, label: str) -> None:
    if len(values) != count:
        raise ValueError(f"{label} 数量错误：期望 {count}，实际 {len(values)}")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} 存在重复：{values}")
    if any(v < 1 or v > high for v in values):
        raise ValueError(f"{label} 超出范围 1..{high}：{values}")


def _norm_issue5(value) -> str:
    digits = re.sub(r"\D", "", str(value or ""))
    if len(digits) == 7:
        digits = digits[-5:]
    return digits.zfill(5) if digits.isdigit() else digits


def _norm_date(value) -> str | None:
    m = re.search(r"\d{4}-\d{2}-\d{2}", str(value or ""))
    if not m:
        return None
    try:
        from datetime import datetime

        datetime.strptime(m.group(0), "%Y-%m-%d")
        return m.group(0)
    except ValueError:
        return None


def _date_from_df(df, current_issue: str) -> str | None:
    if df is None or getattr(df, "empty", True) or "期数" not in df.columns:
        return None
    for col in ("开奖日期", "日期", "date"):
        if col in df.columns:
            try:
                rows = df[df["期数"].map(_norm_issue5) == _norm_issue5(current_issue)]
            except Exception:
                continue
            if not rows.empty:
                value = _norm_date(rows.iloc[-1][col])
                if value:
                    return value
    return None


def _date_from_sidecar(code: str, current_issue: str) -> str | None:
    data_root = Path(PATHS["data"])
    candidates: list[Path] = []
    for base in (data_root / code, data_root):
        if not base.exists():
            continue
        meta = base / "sync_meta.json"
        if meta.exists():
            candidates.append(meta)
        candidates.extend(sorted(base.glob(f"sync_verify_{code}_*.json"), reverse=True))
    target = _norm_issue5(current_issue)
    for path in candidates:
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        latest_draw = meta.get("latest_draw") if isinstance(meta, dict) else None
        issue = meta.get("latest_issue") if isinstance(meta, dict) else None
        if not issue and isinstance(latest_draw, dict):
            issue = latest_draw.get("issue")
        if issue and _norm_issue5(issue) != target:
            continue
        for raw in (
            meta.get("latest_date") if isinstance(meta, dict) else None,
            latest_draw.get("date") if isinstance(latest_draw, dict) else None,
        ):
            value = _norm_date(raw)
            if value:
                return value
    return None


def _date_from_500(code: str, current_issue: str) -> str | None:
    url = (
        f"https://datachart.500.com/{code}/history/newinc/history.php"
        f"?start={current_issue}&end={current_issue}&limit=10"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
            "Referer": f"https://datachart.500.com/{code}/history/history.shtml",
        },
    )
    with urllib.request.urlopen(req, timeout=8) as resp:
        html = resp.read().decode("utf-8", "replace")
    target = _norm_issue5(current_issue)
    for tr in re.findall(r"<tr[^>]*>.*?</tr>", html, re.S | re.I):
        cells = [
            re.sub(r"<[^>]+>", "", cell).replace("&nbsp;", " ").strip()
            for cell in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)
        ]
        if not cells or _norm_issue5(cells[0]) != target:
            continue
        for cell in cells:
            value = _norm_date(cell)
            if value:
                return value
    return None


def resolve_latest_date(df, code: str, current_issue: str, explicit: str | None = None) -> str | None:
    """解析最新一期开奖日期：显式参数 → 数据日期列 → 本地核验元数据 → 500.com 最新页。"""
    if explicit:
        value = _norm_date(explicit)
        if not value:
            raise SystemExit(f"--latest-date 格式异常：{explicit}（应为 YYYY-MM-DD）")
        return value
    value = _date_from_df(df, current_issue)
    if value:
        return value
    value = _date_from_sidecar(code, current_issue)
    if value:
        return value
    try:
        return _date_from_500(code, current_issue)
    except Exception as exc:  # noqa: BLE001
        print(
            f"[predict_export] 提示：取不到最新开奖日期（{exc}），将按当前年份/期号兜底推算下一期",
            file=sys.stderr,
            flush=True,
        )
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="导出 KittenCN 下一期预测 JSON")
    ap.add_argument("--name", required=True, help="ssq / dlt")
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--out", default=None, help="JSON 输出路径")
    ap.add_argument("--latest-date", default=None, help="最新一期开奖日期 YYYY-MM-DD（默认自动解析）")
    args = ap.parse_args()

    code = args.name.lower().strip()
    cfg = get_lottery_config(code)
    if cfg.code not in {"ssq", "dlt"}:
        raise SystemExit(f"不支持的彩种：{args.name}（仅支持 ssq / dlt）")
    ensure_runtime_directories()

    df = load_history(code)
    window = pick_window(code, args.window, cfg.default_window)
    arrays = prepare_training_arrays(df, cfg, window)
    models = load_trained_models(code, window_size=window)

    red_ds = arrays["red"]
    red_x = red_ds.features[-1:].astype(np.int32)
    red_raw = models["red"].predict(red_x, verbose=0)
    red_probs = np.asarray(red_raw, dtype=float).reshape(cfg.red.sequence_len, cfg.red.num_classes)
    red_choice = greedy_distinct(red_probs, cfg.red.sequence_len)
    red_vals = [int(v) + (1 if red_ds.needs_offset else 0) for v in red_choice]
    validate_numbers(red_vals, cfg.red.sequence_len, cfg.red.num_classes, "红球/前区")

    blue_ds = arrays["blue"]
    blue_x = blue_ds.features[-1:].astype(np.int32)
    blue_raw = models["blue"].predict(blue_x, verbose=0)
    blue_probs = np.asarray(blue_raw, dtype=float).reshape(cfg.blue.sequence_len, cfg.blue.num_classes)
    blue_choice = greedy_distinct(blue_probs, cfg.blue.sequence_len)
    blue_vals = [int(v) + (1 if blue_ds.needs_offset else 0) for v in blue_choice]
    validate_numbers(blue_vals, cfg.blue.sequence_len, cfg.blue.num_classes, "蓝球/后区")

    issues = [int(x) for x in df["期数"].astype(str).str.strip().tolist() if str(x).strip().isdigit()]
    if not issues:
        raise SystemExit("历史数据中没有有效期号")
    current_issue = f"{max(issues):05d}"
    latest_date = resolve_latest_date(df, code, current_issue, args.latest_date)
    predict_issue = next_issue(current_issue, latest_date, code)

    single_prediction: dict[str, int] = {}
    for i, v in enumerate(red_vals, start=1):
        single_prediction[f"红球_{i}"] = v
    if cfg.blue.sequence_len == 1:
        single_prediction["蓝球"] = blue_vals[0]
    else:
        for i, v in enumerate(blue_vals, start=1):
            single_prediction[f"蓝球_{i}"] = v

    red_ranking, red_scores = scores_and_ranking(red_probs, cfg.red.num_classes)
    blue_ranking, blue_scores = scores_and_ranking(blue_probs, cfg.blue.num_classes)

    payload = {
        "name": code,
        "current_issue": current_issue,
        "predict_issue": predict_issue,
        "single_prediction": single_prediction,
        "groups": [
            {
                "group": 1,
                "source": "lstm_softmax_argmax",
                "red": [f"{v:02d}" for v in red_vals],
                "blue": [f"{v:02d}" for v in blue_vals],
                "has_duplicate": False,
            }
        ],
        "red_ranking": red_ranking,
        "red_scores": red_scores,
        "blue_ranking": blue_ranking,
        "blue_scores": blue_scores,
        "engine": "KittenCN/predict_Lottery_ticket@6cf60bb",
        "window_size": window,
    }

    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        out = Path(args.out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
