#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lottery-predict 驱动：克隆 KittenCN 上游 → 打补丁 → 建 py3.11 环境 → 抓数/训练/预测/打分。

用法：
    python lottery.py setup
    python lottery.py data    --name ssq
    python lottery.py train   --name ssq
    python lottery.py predict --name ssq --json-out ../pred_ssq_latest.json
    python lottery.py check   --name ssq
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/KittenCN/predict_Lottery_ticket.git"
UPSTREAM_BRANCH = "main"
PINNED_SHA = "6cf60bb730e78e5e77ab0fdcd151fced9f19385a"

SKILL_DIR = Path(__file__).resolve().parent.parent
LOCK_FILE = SKILL_DIR / "upstream.lock.json"
HOME = Path(os.environ.get("LOTTERY_LSTM_HOME") or (SKILL_DIR / "work")).expanduser().resolve()
REPO = HOME / "repo"
VENV = HOME / ".venv"
LOGS = HOME / "logs"
CHECKS = SKILL_DIR / "scripts" / "_check_eval.py"
PREDICT = SKILL_DIR / "scripts" / "_predict_export.py"

PLAYS = {"ssq": "双色球", "dlt": "大乐透"}

# 默认轻量训练配置（命令行可覆盖）
DEFAULT_WINDOW = 5
DEFAULT_BATCH = 32
DEFAULT_RED_EPOCHS = 10
DEFAULT_BLUE_EPOCHS = 10
DEFAULT_SEED = 42

# ---------------------------------------------------------------------------
# 上游缺陷修复：(文件, 旧片段, 新片段, 说明)
# 所有补丁都在运行时 clone 下来的本机副本上应用，不把上游源码放进技能仓库。
# ---------------------------------------------------------------------------
PATCHES = [
    (
        "src/config.py",
        'ALLOWED_DOMAINS = {"datachart.500.com", "data.917500.cn", "datachart.500.com"}',
        'ALLOWED_DOMAINS = {"datachart.500.com", "data.917500.cn", "data.17500.cn"}',
        "允许访问 17500.cn 做最新期双源核验",
    ),
    (
        "src/data_fetcher.py",
        '''def _build_history_url(config: LotteryModelConfig, start: Optional[int], end: Optional[int]) -> str:
    base = f"https://datachart.500.com/{config.code}/history/"
    if config.code in {"qxc", "pls", "sd"}:
        path = "inc/history.php"
    elif config.code == "kl8":
        path = "newinc/jbzs_redblue.php"
    else:
        path = "history.shtml"

    if path.endswith(".shtml"):
        return f"{base}{path}"

    start_issue = start or 1
    end_issue = end or 999999
    limit = end_issue - start_issue + 1
    query = f"{path}?start={start_issue}&end={end_issue}&limit={limit}"
    return f"{base}{query}"''',
        '''def _normalize_issue_arg(value) -> int:
    s = str(value).strip()
    if len(s) == 7 and s.isdigit():
        s = s[2:]
    return int(s)


def _build_history_url(config: LotteryModelConfig, start: Optional[int], end: Optional[int]) -> str:
    base = f"https://datachart.500.com/{config.code}/history/"
    if config.code in {"qxc", "pls", "sd"}:
        path = "inc/history.php"
    elif config.code == "kl8":
        path = "newinc/jbzs_redblue.php"
    elif config.code in {"ssq", "dlt"}:
        path = "newinc/history.php"
    else:
        path = "history.shtml"

    if path.endswith(".shtml"):
        return f"{base}{path}"

    if config.code in {"ssq", "dlt"}:
        default_start = 3001 if config.code == "ssq" else 7001
        start_issue = _normalize_issue_arg(start) if start is not None else default_start
        end_issue = _normalize_issue_arg(end) if end is not None else 99999
        return f"{base}{path}?start={start_issue:05d}&end={end_issue}&limit=99999"

    start_issue = start or 1
    end_issue = end or 999999
    limit = end_issue - start_issue + 1
    query = f"{path}?start={start_issue}&end={end_issue}&limit={limit}"
    return f"{base}{query}"''',
        "双色球/大乐透全量抓取（500.com newinc/history.php，不再只取 history.shtml 的 30 期）",
    ),
    (
        "src/data_fetcher.py",
        '''        record = {"期数": issue}
        if config.code == "ssq":''',
        '''        record = {"期数": issue}
        if config.code in {"ssq", "dlt"} and len(tds) >= 9:
            draw_date = tds[-1].get_text(strip=True)
            if len(draw_date) >= 10 and draw_date[4] == "-" and draw_date[7] == "-":
                record["开奖日期"] = draw_date[:10]
        if config.code == "ssq":''',
        "解析并保存开奖日期列（供跨年期号推算）",
    ),
    (
        "src/data_fetcher.py",
        "def get_current_issue(code: str, client: Optional[LotteryHttpClient] = None) -> str:",
        '''def _normalize_issue_value(value) -> str:
    s = str(value).strip()
    if len(s) == 7 and s.isdigit():
        s = s[2:]
    return f"{int(s):05d}" if s.isdigit() else s


def _fetch_17500_latest(cfg: LotteryModelConfig, client: "LotteryHttpClient"):
    suffix = "ssq" if cfg.code == "ssq" else "dlt" if cfg.code == "dlt" else None
    if suffix is None:
        raise ValueError(f"17500 不支持的彩种: {cfg.code}")
    text = client.get_text(f"https://data.17500.cn/{suffix}_asc.txt")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("17500.cn 返回空数据")
    parts = lines[-1].split()
    if len(parts) < 9:
        raise RuntimeError(f"17500.cn 数据行格式异常: {lines[-1][:80]}")
    issue = _normalize_issue_value(parts[0])
    numbers = [f"{int(x):02d}" for x in parts[2:9]]
    return issue, numbers


def _verify_latest_dual_source(cfg: LotteryModelConfig, df: pd.DataFrame, client: "LotteryHttpClient") -> None:
    if cfg.code not in {"ssq", "dlt"} or df.empty:
        return
    row = df.iloc[0]
    issue_500 = _normalize_issue_value(row["期数"])
    if cfg.code == "ssq":
        nums_500 = [f"{int(row[f'红球_{i}']):02d}" for i in range(1, 7)] + [f"{int(row['蓝球_1']):02d}"]
    else:
        nums_500 = [f"{int(row[f'红球_{i}']):02d}" for i in range(1, 6)] + [
            f"{int(row[f'蓝球_{i}']):02d}" for i in range(1, 3)
        ]
    issue_17500, nums_17500 = _fetch_17500_latest(cfg, client)
    if issue_500 != issue_17500 or nums_500 != nums_17500:
        raise RuntimeError(
            "最新期双源核验失败："
            f"500.com={issue_500} {' '.join(nums_500)} / "
            f"17500.cn={issue_17500} {' '.join(nums_17500)}"
        )
    logger.success("最新期双源核验通过：{} {}（500.com + 17500.cn）", issue_500, " ".join(nums_500))


def get_current_issue(code: str, client: Optional[LotteryHttpClient] = None) -> str:''',
        "增加 17500.cn 最新期核验辅助函数",
    ),
    (
        "src/data_fetcher.py",
        '''    else:
        value = soup.find("div", class_="wrap_datachart").find("input", {"id": "end"})["value"]
    logger.info("【{}】最新期号: {}", cfg.name, value)
    return value''',
        '''    else:
        value = soup.find("div", class_="wrap_datachart").find("input", {"id": "end"})["value"]
    if cfg.code in {"ssq", "dlt"}:
        issue_17500, _ = _fetch_17500_latest(cfg, client)
        if _normalize_issue_value(value) != issue_17500:
            raise RuntimeError(
                f"最新期号双源不一致：500.com={value} / 17500.cn={issue_17500}"
            )
        logger.info("最新期号双源核验通过：500.com 与 17500.cn 均为 {}", issue_17500)
    logger.info("【{}】最新期号: {}", cfg.name, value)
    return value''',
        "get_current_issue 同时核验 500.com 与 17500.cn 最新期号",
    ),
    (
        "src/data_fetcher.py",
        "        df = _parse_issue_list(cfg, html)",
        "        df = _parse_issue_list(cfg, html)\n        _verify_latest_dual_source(cfg, df, client)",
        "下载全量历史后核验最新期号码与期号（500.com + 17500.cn）",
    ),
    (
        "src/pipeline.py",
        "import json\nfrom dataclasses import asdict, dataclass",
        "import json\nimport os\nimport random\nfrom dataclasses import asdict, dataclass",
        "pipeline 增加随机种子所需导入",
    ),
    (
        "src/pipeline.py",
        '''def _build_tf_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((features, labels))
    if shuffle:
        buffer = min(len(features), max(batch_size * 4, 256))
        ds = ds.shuffle(buffer)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)''',
        '''def _seed_everything() -> Optional[int]:
    raw = os.environ.get("LOTTERY_SEED")
    if not raw:
        return None
    seed = int(raw)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    return seed


def _build_tf_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((features, labels))
    if shuffle:
        buffer = min(len(features), max(batch_size * 4, 256))
        raw = os.environ.get("LOTTERY_SEED")
        if raw:
            ds = ds.shuffle(buffer, seed=int(raw), reshuffle_each_iteration=False)
        else:
            ds = ds.shuffle(buffer)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)''',
        "按 LOTTERY_SEED 固定随机种子与 shuffle 种子（未设置环境变量时保留外部种子）",
    ),
    (
        "src/pipeline.py",
        '''    ensure_runtime_directories()
    cfg: LotteryModelConfig = get_lottery_config(code)
    df = load_history(cfg.code)''',
        '''    ensure_runtime_directories()
    seed = _seed_everything()
    if seed is not None:
        logger.info("随机种子: {}", seed)
    cfg: LotteryModelConfig = get_lottery_config(code)
    df = load_history(cfg.code)''',
        "训练入口在设置 LOTTERY_SEED 时固定随机种子",
    ),
    (
        "src/pipeline.py",
        '''    if cfg.blue and "blue" in models:
        blue_dataset = arrays["blue"]
        latest_blue = _get_latest_window(blue_dataset.features, 1).reshape(1, window, cfg.blue.sequence_len)
        blue_pred_raw = models["blue"].predict(latest_blue, verbose=0)
        predictions["blue"] = np.argmax(blue_pred_raw, axis=-1).squeeze(axis=0).astype(int)

    # 将预测结果转换回原始编号（0-based -> 1-based）
    if red_dataset.needs_offset:
        predictions["red"] = _denormalize(predictions["red"], cfg.red.num_classes)
    if "blue" in predictions:
        blue_dataset = arrays["blue"]
        if blue_dataset.needs_offset:
            predictions["blue"] = _denormalize(predictions["blue"], cfg.blue.num_classes)
    return predictions''',
        '''    if cfg.blue and "blue" in models:
        blue_dataset = arrays["blue"]
        latest_blue = _get_latest_window(blue_dataset.features, 1).reshape(1, window, cfg.blue.sequence_len)
        blue_pred_raw = models["blue"].predict(latest_blue, verbose=0)
        probs = np.asarray(blue_pred_raw, dtype=float).reshape(cfg.blue.sequence_len, cfg.blue.num_classes)
        chosen_blue = set()
        blue_result = []
        for i in range(cfg.blue.sequence_len):
            p = probs[i].copy()
            for idx in chosen_blue:
                p[idx] = -1.0
            pick = int(np.argmax(p))
            chosen_blue.add(pick)
            blue_result.append(pick)
        predictions["blue"] = np.array(blue_result, dtype=int)

    # 将预测结果转换回原始编号（0-based -> 1-based）
    if red_dataset.needs_offset:
        predictions["red"] = _denormalize(predictions["red"], cfg.red.num_classes)
    if "blue" in predictions:
        blue_dataset = arrays["blue"]
        if blue_dataset.needs_offset:
            predictions["blue"] = _denormalize(predictions["blue"], cfg.blue.num_classes)

    red = [int(v) for v in np.asarray(predictions["red"]).tolist()]
    if len(red) != cfg.red.sequence_len or len(set(red)) != len(red) or any(v < 1 or v > cfg.red.num_classes for v in red):
        raise ValueError(f"红球预测结果非法: {red}")
    if "blue" in predictions:
        blue = [int(v) for v in np.asarray(predictions["blue"]).tolist()]
        if len(blue) != cfg.blue.sequence_len or len(set(blue)) != len(blue) or any(v < 1 or v > cfg.blue.num_classes for v in blue):
            raise ValueError(f"蓝球/后区预测结果非法: {blue}")
    return predictions''',
        "大乐透后区 2 个号码贪心去重，并校验红球/后区个数与范围",
    ),
]


def say(msg: str) -> None:
    print(f"[lottery] {msg}", flush=True)


def die(msg: str) -> "None":
    print(f"[lottery] ✗ {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def run(cmd, cwd=None, log=None, env=None) -> int:
    say("$ " + " ".join(str(c) for c in cmd))
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
            fh.flush()
            return subprocess.call([str(c) for c in cmd], cwd=str(cwd) if cwd else None,
                                   stdout=fh, stderr=subprocess.STDOUT, env=full_env)
    return subprocess.call([str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=full_env)


def run_tee(cmd, cwd=None, log=None, env=None) -> int:
    say("$ " + " ".join(str(c) for c in cmd))
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    proc = subprocess.run(
        [str(c) for c in cmd], cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=full_env,
    )
    out = proc.stdout or ""
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(out, encoding="utf-8")
    sys.stdout.write(out)
    sys.stdout.flush()
    return proc.returncode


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


def pinned_sha() -> str:
    try:
        data = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
        sha = str(data.get("sha", "")).strip()
        if len(sha) == 40:
            return sha
    except Exception:
        pass
    return PINNED_SHA


def require_repo() -> None:
    if not (REPO / "src" / "pipeline.py").exists():
        die("上游代码不在，先跑：python lottery.py setup")


def apply_patches() -> None:
    for fname, old, new, label in PATCHES:
        f = REPO / fname
        if not f.exists():
            say(f"⚠ 补丁目标文件不存在（上游可能已改），请人工确认：{fname} / {label}")
            continue
        text = f.read_text(encoding="utf-8")
        if old in text:
            f.write_text(text.replace(old, new, 1), encoding="utf-8")
            say(f"已修复：{label}")
        elif new in text:
            say(f"补丁已在该处生效，跳过：{label}")
        else:
            say(f"⚠ 补丁目标未找到（上游可能已改），请人工确认：{label}")


def sync_repo() -> None:
    sha = pinned_sha()
    if (REPO / ".git").exists():
        say(f"上游已存在，切换到锁定提交 {sha[:7]}…")
        run(["git", "-C", REPO, "remote", "set-url", "origin", REPO_URL])
        if run(["git", "-C", REPO, "fetch", "--depth", "1", "origin", sha]) != 0:
            if run(["git", "-C", REPO, "fetch", "origin"]) != 0:
                die("拉取上游失败，检查网络或 git 是否可用")
        if run(["git", "-C", REPO, "checkout", "-f", sha]) != 0:
            die("切换上游锁定提交失败")
    elif REPO.exists():
        die(f"{REPO} 已存在但不是 git 仓库，请先人工确认后移走")
    else:
        if run(["git", "clone", REPO_URL, REPO]) != 0:
            die("克隆失败，检查网络或 git 是否可用")
        if run(["git", "-C", REPO, "checkout", "-f", sha]) != 0:
            if run(["git", "-C", REPO, "fetch", "origin", sha]) != 0:
                die("拉取上游锁定提交失败")
            if run(["git", "-C", REPO, "checkout", "-f", sha]) != 0:
                die("切换上游锁定提交失败")
    actual = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if actual != sha:
        die(f"上游提交不一致：期望 {sha}，实际 {actual}")
    say(f"上游已就绪：{REPO_URL} @ {actual[:7]}")


def build_requirements() -> Path:
    """生成实际要安装的 requirements：去掉开发工具，保留运行时依赖。"""
    src = REPO / "requirements.txt"
    lines = [ln.strip() for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    runtime = []
    skip_prefixes = ("black", "ruff", "mypy", "pytest", "responses")
    for ln in lines:
        if ln.startswith("#"):
            continue
        low = ln.lower()
        if any(low.startswith(p) for p in skip_prefixes):
            continue
        runtime.append(ln)
    out = HOME / "requirements.runtime.txt"
    out.write_text("\n".join(runtime) + "\n", encoding="utf-8")
    return out


def cmd_setup(args: argparse.Namespace) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    sync_repo()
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
        die(f"未知彩种 {name}，可选：{', '.join(PLAYS)}")


def seed_env(args) -> dict:
    seed = getattr(args, "seed", DEFAULT_SEED)
    return {"LOTTERY_SEED": str(seed), "PYTHONHASHSEED": str(seed)}


def cmd_data(args: argparse.Namespace) -> None:
    check_play(args.name)
    require_repo()
    py = venv_python()
    cmd = [py, "scripts/get_data.py", "--name", args.name]
    if getattr(args, "start", None) is not None:
        cmd += ["--start", str(args.start)]
    if getattr(args, "end", None) is not None:
        cmd += ["--end", str(args.end)]
    if run(cmd, cwd=REPO, log=LOGS / f"data-{args.name}.log") != 0:
        die("抓数据失败：查看日志（500.com / 17500.cn 可能风控或改版）")
    say(f"日志：{LOGS / ('data-' + args.name + '.log')}")


def cmd_train(args: argparse.Namespace) -> None:
    check_play(args.name)
    require_repo()
    data_path = REPO / "data" / args.name / "data.csv"
    if not data_path.exists():
        # 兼容 data/model 软链到 lottery-work 的本机布局
        alt = HOME / "data" / args.name / "data.csv"
        if not alt.exists():
            die("还没有数据，先跑：python lottery.py data --name " + args.name)
    if getattr(args, "split", None) is not None:
        say("提示：新版训练不再使用 --split，已忽略；check 改用滚动时间外检验")
    py = venv_python()
    cmd = [
        py, "scripts/train.py", "--name", args.name,
        "--window-size", str(args.window),
        "--batch-size", str(args.batch),
        "--red-epochs", str(args.red_epochs),
        "--blue-epochs", str(args.blue_epochs),
    ]
    rc = run(cmd, cwd=REPO, log=LOGS / f"train-{args.name}.log", env=seed_env(args))
    say(f"日志：{LOGS / ('train-' + args.name + '.log')}")
    if rc != 0:
        die("训练失败，看日志最后几十行")
    say(f"训练完成：window={args.window} batch={args.batch} red_epochs={args.red_epochs} blue_epochs={args.blue_epochs} seed={args.seed}")


def cmd_predict(args: argparse.Namespace) -> None:
    check_play(args.name)
    require_repo()
    if not PREDICT.exists():
        die(f"缺少预测导出脚本：{PREDICT}")
    py = venv_python()
    out = Path(args.json_out).expanduser().resolve() if args.json_out else HOME / f"pred_{args.name}_latest.json"
    cmd = [py, str(PREDICT), "--name", args.name, "--out", str(out)]
    if getattr(args, "window", None) is not None:
        cmd += ["--window", str(args.window)]
    if run(cmd, cwd=REPO, log=LOGS / f"predict-{args.name}.log") != 0:
        die("预测失败，看日志")
    say(f"日志：{LOGS / ('predict-' + args.name + '.log')}")
    say(f"JSON：{out}")
    say("提醒：这是娱乐性质的输出，不是选号建议。")


def cmd_check(args: argparse.Namespace) -> None:
    check_play(args.name)
    require_repo()
    if not CHECKS.exists():
        die(f"缺少打分脚本：{CHECKS}")
    py = venv_python()
    cmd = [
        py, str(CHECKS), "--name", args.name,
        "--draws", str(args.draws),
        "--seeds", args.seeds,
        "--window", str(args.window),
        "--batch-size", str(args.batch),
        "--red-epochs", str(args.red_epochs),
        "--blue-epochs", str(args.blue_epochs),
    ]
    if getattr(args, "json_out", None):
        cmd += ["--json-out", args.json_out]
    if run_tee(cmd, cwd=REPO, log=LOGS / f"check-{args.name}.log", env=seed_env(args)) != 0:
        die("打分失败，看日志")
    say(f"日志：{LOGS / ('check-' + args.name + '.log')}")


def main() -> None:
    ap = argparse.ArgumentParser(description="彩票 LSTM 基线实验台（KittenCN v2.0）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("setup", help="克隆上游、打补丁、建 py3.11 环境并装依赖").set_defaults(func=cmd_setup)

    p = sub.add_parser("data", help="抓取全量历史开奖数据并双源核验最新期")
    p.add_argument("--name", default="ssq", help="ssq / dlt")
    p.add_argument("--start", type=int, default=None, help="可选起始期号（5 位或 7 位）")
    p.add_argument("--end", type=int, default=None, help="可选结束期号")
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("train", help="训练红/蓝球模型（默认 window=5 batch=32 epochs=10）")
    p.add_argument("--name", default="ssq")
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="时间窗口，默认 5")
    p.add_argument("--batch", type=int, default=DEFAULT_BATCH, help="批大小，默认 32")
    p.add_argument("--red-epochs", type=int, default=DEFAULT_RED_EPOCHS, help="红球/前区轮数，默认 10")
    p.add_argument("--blue-epochs", type=int, default=DEFAULT_BLUE_EPOCHS, help="蓝球/后区轮数，默认 10")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子，默认 42")
    p.add_argument("--split", type=float, default=None, help="旧参数，仅为兼容保留（忽略）")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="预测下一期并输出兼容 JSON")
    p.add_argument("--name", default="ssq")
    p.add_argument("--window", type=int, default=None, help="指定窗口模型，默认自动取最新 window_*")
    p.add_argument("--json-out", default=None, help="JSON 输出路径，默认 <home>/pred_<name>_latest.json")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("check", help="滚动时间外诚实打分（集合命中 + 超几何基线 + 多种子）")
    p.add_argument("--name", default="ssq")
    p.add_argument("--draws", type=int, default=5, help="最近多少期做滚动时间外检验，默认 5")
    p.add_argument("--seeds", default="42,43,44", help="逗号分隔的随机种子，默认 42,43,44")
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    p.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    p.add_argument("--red-epochs", type=int, default=DEFAULT_RED_EPOCHS, help="打分用红球轮数，默认 10")
    p.add_argument("--blue-epochs", type=int, default=DEFAULT_BLUE_EPOCHS, help="打分用蓝球轮数，默认 10")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="基础种子（--seeds 优先）")
    p.add_argument("--split", type=float, default=None, help="旧参数，仅为兼容保留（忽略）")
    p.add_argument("--json-out", default=None)
    p.set_defaults(func=cmd_check)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
