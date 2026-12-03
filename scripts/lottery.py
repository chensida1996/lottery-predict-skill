#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lottery-predict 驱动：克隆上游 → 打补丁 → 建 py3.11 环境 → 抓数/训练/预测/打分。

用法：
    python lottery.py setup
    python lottery.py data    --name ssq
    python lottery.py train   --name ssq --split 0.7
    python lottery.py predict --name ssq
    python lottery.py check   --name ssq --split 0.7
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/zepen/predict_Lottery_ticket.git"
SKILL_DIR = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("LOTTERY_LSTM_HOME") or (SKILL_DIR / "work")).expanduser().resolve()
REPO = HOME / "repo"
VENV = HOME / ".venv"
LOGS = HOME / "logs"
CHECKS = SKILL_DIR / "scripts" / "_check_eval.py"

PLAYS = {"ssq": "双色球", "dlt": "大乐透", "qlc": "七乐彩"}

# 上游 requirements.txt 钉的 tensorflow-addons==0.23.0 没有 Windows wheel（仅 manylinux/macos）；
# 而降到 0.20.0 又会在 keras 2.15 上报 `cannot import name tf_utils`。
# tensorflow-addons 官方支持的组合是 TF >= 2.10 且 < 2.13，所以 Windows 上整体落到 2.12 栈；
# Linux / macOS 保持上游原版本不变。
WIN_STACK = [
    "tensorflow-cpu==2.12.0",
    "keras==2.12.0",
    "tensorflow-addons==0.20.0",
    "numpy==1.23.5",   # TF 2.12 要求 numpy<1.24
]
WIN_REPLACED_PREFIXES = (
    "tensorflow-cpu",
    "tensorflow-addons",
    "keras",
    "numpy",
)

# 上游缺陷修复：(文件, 旧片段, 新片段, 说明)
PATCHES = [
    (
        "run_predict.py",
        'predict_features, m_args["sequence_len"], m_args["windows_size"]',
        'predict_features, m_args["red_sequence_len"], m_args["windows_size"]',
        "ssq 预测 KeyError（sequence_len → red_sequence_len）",
    ),
]


def say(msg: str) -> None:
    print(f"[lottery] {msg}", flush=True)


def die(msg: str) -> "None":
    print(f"[lottery] ✗ {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def run(cmd, cwd=None, log=None) -> int:
    say("$ " + " ".join(str(c) for c in cmd))
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
            fh.flush()
            return subprocess.call([str(c) for c in cmd], cwd=str(cwd) if cwd else None,
                                   stdout=fh, stderr=subprocess.STDOUT)
    return subprocess.call([str(c) for c in cmd], cwd=str(cwd) if cwd else None)


def uv() -> str:
    exe = shutil.which("uv")
    if not exe:
        die("找不到 uv。先安装：https://docs.astral.sh/uv/")
    return exe


def venv_python_path_exists() -> bool:
    return (VENV / "Scripts" / "python.exe").exists() or (VENV / "bin" / "python").exists()


def venv_python() -> Path:
    for p in (VENV / "Scripts" / "python.exe", VENV / "bin" / "python"):
        if p.exists():
            return p
    die("环境还没建好，先跑：python lottery.py setup")
    raise SystemExit(1)


def require_repo() -> None:
    if not (REPO / "run_train_model.py").exists():
        die("上游代码不在，先跑：python lottery.py setup")


def apply_patches() -> None:
    for fname, old, new, label in PATCHES:
        f = REPO / fname
        text = f.read_text(encoding="utf-8")
        # 先看旧片段：它在才是没打；不在而新片段在场说明已经打过。
        # （不能先查新片段——上游 dlt 分支本来就有同样的新片段，会误判成“已生效”）
        if old in text:
            f.write_text(text.replace(old, new, 1), encoding="utf-8")
            say(f"已修复：{label}")
        elif new in text:
            say(f"补丁已在该处生效，跳过：{label}")
        else:
            say(f"⚠ 补丁目标未找到（上游可能已改），请人工确认：{label}")


def build_requirements() -> Path:
    """生成实际要安装的 requirements：Windows 上换成有轮子且互相兼容的 TF 2.12 栈。"""
    src = REPO / "requirements.txt"
    lines = [ln.strip() for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if sys.platform != "win32":
        return src
    kept = [ln for ln in lines if not ln.lower().startswith(WIN_REPLACED_PREFIXES)]
    out = HOME / "requirements.win.txt"
    out.write_text("\n".join(kept + WIN_STACK) + "\n", encoding="utf-8")
    say("Windows：上游 tfa 0.23 无 win 轮子，改用兼容栈 " + " / ".join(WIN_STACK))
    return out


def cmd_setup(args: argparse.Namespace) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    if REPO.exists():
        say("上游已存在，尝试更新…")
        if run(["git", "-C", REPO, "pull", "--ff-only"]) != 0:
            say("⚠ 更新失败（本地改动或网络），继续用现有代码")
    else:
        if run(["git", "clone", "--depth", "1", REPO_URL, REPO]) != 0:
            die("克隆失败，检查网络或 git 是否可用")

    apply_patches()

    if not venv_python_path_exists():
        if run([uv(), "venv", "--python", "3.11", VENV]) != 0:
            die("创建 py3.11 虚拟环境失败（uv 需要能下载 Python 3.11）")
    py = venv_python()
    say(f"venv: {py}")
    req = build_requirements()
    if run([uv(), "pip", "install", "--python", py, "-r", req]) != 0:
        die("依赖安装失败，详见上面的输出")

    say("环境就绪。下一步：python lottery.py data --name ssq")


def check_play(name: str) -> None:
    if name not in PLAYS:
        die(f"未知彩种 {name}，可选：{', '.join(PLAYS)}（七星彩 qxc 上游配置缺失，不支持）")


def cmd_data(args: argparse.Namespace) -> None:
    check_play(args.name)
    require_repo()
    py = venv_python()
    if run([py, "get_data.py", "--name", args.name], cwd=REPO, log=LOGS / f"data-{args.name}.log") != 0:
        die("抓数据失败：500.com 可能有风控或改版")


def cmd_train(args: argparse.Namespace) -> None:
    check_play(args.name)
    require_repo()
    if not (REPO / "data" / args.name / "data.csv").exists():
        die("还没有数据，先跑：python lottery.py data --name " + args.name)
    if args.split < 0.5:
        die("--split 必须 > 0.5（上游限制）")
    py = venv_python()
    rc = run([py, "run_train_model.py", "--name", args.name, "--train_test_split", args.split],
             cwd=REPO, log=LOGS / f"train-{args.name}.log")
    say(f"日志：{LOGS / ('train-' + args.name + '.log')}")
    say("注意：上游打印的「整体准确率」比的是同一位置，号码是无序集合，别当成绩看。用 check 打分。")
    if rc != 0:
        die("训练失败，看日志最后几十行")


def cmd_predict(args: argparse.Namespace) -> None:
    check_play(args.name)
    require_repo()
    py = venv_python()
    if run([py, "run_predict.py", "--name", args.name], cwd=REPO, log=LOGS / f"predict-{args.name}.log") != 0:
        die("预测失败，看日志")
    say(f"日志：{LOGS / ('predict-' + args.name + '.log')}")
    say("提醒：这是娱乐性质的输出，不是选号建议。")


def cmd_check(args: argparse.Namespace) -> None:
    check_play(args.name)
    require_repo()
    if not CHECKS.exists():
        die(f"缺少打分脚本：{CHECKS}")
    py = venv_python()
    if run([py, CHECKS, args.name, str(args.split)], cwd=REPO) != 0:
        die("打分失败，先确认训练跑过（model/ 下有检查点）")


def main() -> None:
    ap = argparse.ArgumentParser(description="彩票 LSTM+CRF 基线实验台")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("setup", help="克隆上游、打补丁、建 py3.11 环境并装依赖").set_defaults(func=cmd_setup)

    p = sub.add_parser("data", help="抓取历史开奖数据")
    p.add_argument("--name", default="ssq", help="ssq / dlt / qlc")
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("train", help="训练并评估（上游自带评估）")
    p.add_argument("--name", default="ssq")
    p.add_argument("--split", type=float, default=0.7, help="训练集占比，必须 > 0.5")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="预测下一期")
    p.add_argument("--name", default="ssq")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("check", help="把模型表现换算成是否超出随机水平")
    p.add_argument("--name", default="ssq")
    p.add_argument("--split", type=float, default=0.7)
    p.set_defaults(func=cmd_check)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()