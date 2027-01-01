#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上游变更检查：对比 upstream.lock.json 与本项目依赖的 KittenCN 上游 HEAD。

用途：定时巡检。没变化就安静退出；有变化就列出「变了什么、会不会打断我们的补丁」，
交给上层决定是否优化。零第三方依赖，只用标准库 + git。

退出码：
    0   上游无变化
    10  上游有新提交（需要人工/Agent 判断是否适配）
    1   检查失败（网络、git、锁文件损坏等）

用法：
    python scripts/check_upstream.py            # 只检查
    python scripts/check_upstream.py --json     # 机器可读输出
    python scripts/check_upstream.py --update   # 检查通过后把新 HEAD 写回锁文件
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lottery import PATCHES, REPO_URL, UPSTREAM_BRANCH  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        pass

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "upstream.lock.json"
BRANCH = UPSTREAM_BRANCH
API = "https://api.github.com/repos/KittenCN/predict_Lottery_ticket"
RAW = "https://raw.githubusercontent.com/KittenCN/predict_Lottery_ticket"

# 这些文件一变，我们就要重新评估：补丁目标、依赖栈、彩种配置
WATCHED = (
    "src/config.py",
    "src/data_fetcher.py",
    "src/pipeline.py",
    "src/modeling.py",
    "src/preprocessing.py",
    "src/common.py",
    "requirements.txt",
    "scripts/get_data.py",
    "scripts/train.py",
    "scripts/predict.py",
)

EXIT_OK, EXIT_ERROR, EXIT_CHANGED = 0, 1, 10

CROSS_YEAR_CASES = (
    # (最新期号, 开奖日期, 彩种, 期望下一期)
    ("2026151", "2026-12-31", "ssq", "2027001"),
    ("2026150", "2026-12-29", "ssq", "2026151"),
    ("2027001", "2027-01-03", "ssq", "2027002"),
    ("26151", "2026-12-31", "ssq", "27001"),
    ("26150", "2026-12-29", "ssq", "26151"),
    ("27001", "2027-01-03", "ssq", "27002"),
    ("26150", "2026-12-30", "dlt", "27001"),
    ("26151", "2026-12-31", "dlt", "27001"),
)


def check_cross_year_fix() -> dict:
    """回归守卫：跨年 next_issue 修复与导出脚本调用必须存在且通过用例，防止上游/脚本改动回退。"""
    try:
        from _issue_utils import next_issue

        for latest_issue, latest_date, code, expected in CROSS_YEAR_CASES:
            got = next_issue(latest_issue, latest_date, code)
            if got != expected:
                return {
                    "ok": False,
                    "error": f"next_issue({latest_issue}, {latest_date}, {code}) = {got}，应为 {expected}",
                }
        script = Path(__file__).with_name("_predict_export.py").read_text(encoding="utf-8")
        if "predict_issue = next_issue(current_issue, latest_date, code)" not in script:
            return {
                "ok": False,
                "error": "_predict_export.py 未调用 next_issue(current_issue, latest_date, code)",
            }
        if re.search(r"max\(issues\)\s*\+\s*1", script) or re.search(
            r"int\([^)\n]*issue[^)\n]*\)\s*\+\s*1", script, re.I
        ):
            return {
                "ok": False,
                "error": "_predict_export.py 仍存在期号 int(...)+1 的跨年旧逻辑",
            }
        return {"ok": True, "cases": len(CROSS_YEAR_CASES)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def log(msg: str) -> None:
    print(msg, flush=True)


def remote_head() -> str:
    """先用 git ls-remote（不需鉴权、不吃 API 配额），失败再退回 GitHub API。"""
    try:
        out = subprocess.run(
            ["git", "ls-remote", "--heads", REPO_URL, BRANCH],
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout.strip()
        if out:
            return out.split()[0]
    except (subprocess.SubprocessError, OSError):
        pass

    req = urllib.request.Request(f"{API}/commits/{BRANCH}", headers={"User-Agent": "lottery-predict-skill"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["sha"]


def fetch(url: str, attempts: int = 3) -> bytes:
    """GitHub 在国内网络下偶发连接重置，重试几次再放弃。"""
    import time

    last = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "lottery-predict-skill"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if i + 1 < attempts:
                time.sleep(2 * (i + 1))
    raise last  # type: ignore[misc]


def get_json(url: str):
    return json.loads(fetch(url))


def get_text(url: str) -> str:
    return fetch(url).decode("utf-8", "replace")


def compare(old: str, new: str) -> dict:
    data = get_json(f"{API}/compare/{old}...{new}")
    commits = [
        {
            "sha": c["sha"][:7],
            "date": c["commit"]["committer"]["date"],
            "message": (c["commit"]["message"] or "").splitlines()[0],
        }
        for c in data.get("commits", [])
    ]
    files = [f["filename"] for f in data.get("files", [])]
    return {"commits": commits, "files": files}


def check_patches(sha: str) -> list[dict]:
    """在远端新版文件上核对每个补丁的锚点是否还在。"""
    results = []
    for fname, old, new, label in PATCHES:
        try:
            text = get_text(f"{RAW}/{sha}/{fname}")
        except Exception as exc:  # noqa: BLE001
            results.append({"label": label, "file": fname, "state": "unknown", "detail": str(exc)})
            continue
        if old in text:
            state, detail = "appliable", "锚点存在，补丁可直接打"
        elif new in text:
            state, detail = "already-fixed", "上游已自行修复或已被打过"
        else:
            state, detail = "broken", "锚点消失：上游改动了这段代码，补丁会自动跳过（会打印警告），需人工重写"
        results.append({"label": label, "file": fname, "state": state, "detail": detail})
    return results


def requirement_delta(sha: str, local_repo: Path | None) -> list[str]:
    try:
        remote = get_text(f"{RAW}/{sha}/requirements.txt")
    except Exception:  # noqa: BLE001
        return []
    pins = {}
    for line in remote.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)", line)
        if m:
            pins[m.group(1).lower()] = line
    watched = ("tensorflow", "tensorflow-cpu", "keras", "numpy", "pandas", "protobuf")
    return [pins[k] for k in watched if k in pins]


def read_lock(ref: str, lock_path: str | None):
    if lock_path:
        p = Path(lock_path).expanduser()
        return json.loads(p.read_text(encoding="utf-8")), f"file:{p}"

    spec = f"{ref}:upstream.lock.json"
    try:
        out = subprocess.run(
            ["git", "show", spec],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
        if out.returncode == 0 and out.stdout.strip():
            return json.loads(out.stdout), f"git:{spec}"
    except (subprocess.SubprocessError, OSError):
        pass

    return json.loads(LOCK.read_text(encoding="utf-8")), f"file:{LOCK}"


def main() -> int:
    ap = argparse.ArgumentParser(description="检查上游仓库是否有更新")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--update", action="store_true", help="把当前上游 HEAD 写回锁文件")
    ap.add_argument("--ref", default="origin/main", help="锁基准的 git ref（默认 origin/main）")
    ap.add_argument("--lock", default=None, help="锁文件路径（给出时优先于 --ref）")
    args = ap.parse_args()

    guard = check_cross_year_fix()
    if not guard["ok"]:
        log(f"[upstream] ✗ 跨年 next_issue 回归守卫失败：{guard['error']}")
        return EXIT_ERROR

    try:
        lock, lock_source = read_lock(args.ref, args.lock)
    except Exception as exc:  # noqa: BLE001
        log(f"[upstream] ✗ 读不到锁文件（ref={args.ref}）: {exc}")
        return EXIT_ERROR
    log(f"[upstream] 锁基准：{lock_source}（pinned={lock.get('sha', '?')[:7]}）")

    try:
        head = remote_head()
    except Exception as exc:  # noqa: BLE001
        log(f"[upstream] ✗ 取不到上游 HEAD（网络或 git 不可用）：{exc}")
        return EXIT_ERROR

    pinned = lock.get("sha", "")
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    if head == pinned:
        if args.json:
            print(json.dumps({
                "changed": False,
                "sha": head,
                "checked_at": now,
                "lock_source": lock_source,
                "cross_year_fix": guard,
            }, ensure_ascii=False))
        else:
            log(f"[upstream] 无变化，仍停在 {head[:7]}（{lock.get('date', '?')}）")
            log(f"[upstream] 跨年守卫通过：{guard['cases']} 个用例")
        return EXIT_OK

    try:
        diff = compare(pinned, head)
        commits, files = diff["commits"], diff["files"]
    except Exception as exc:  # noqa: BLE001
        log(f"[upstream] ✗ HEAD 变了（{pinned[:7]} → {head[:7]}）但拿不到提交详情：{exc}")
        return EXIT_ERROR

    patches = check_patches(head)
    reqs = requirement_delta(head, None)

    report = {
        "changed": True,
        "pinned": pinned,
        "head": head,
        "commits": commits,
        "files": files,
        "watched_touched": sorted(set(files) & set(WATCHED)),
        "patches": patches,
        "upstream_requirements": reqs,
        "checked_at": now,
        "lock_source": lock_source,
        "cross_year_fix": guard,
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        log(f"[upstream] 有更新：{pinned[:7]} → {head[:7]}，共 {len(commits)} 个提交")
        for c in commits:
            log(f"  · {c['sha']}  {c['date'][:10]}  {c['message']}")
        log(f"[upstream] 改动文件：{', '.join(files) or '（无）'}")
        touched = report["watched_touched"]
        log(f"[upstream] 其中影响本项目的是：{', '.join(touched) if touched else '（无）'}")
        log("[upstream] 补丁锚点核对：")
        for p in patches:
            mark = {"appliable": "✓", "already-fixed": "=", "broken": "✗", "unknown": "?"}[p["state"]]
            log(f"  {mark} {p['file']}: {p['detail']}")
        if reqs:
            log(f"[upstream] 上游依赖钉版本：{', '.join(reqs)}（需对照本项目的运行时依赖是否仍兼容）")
        broken = [p["label"] for p in patches if p["state"] == "broken"]
        if broken:
            log(f"[upstream] ⚠ 需要修复的补丁：{'; '.join(broken)}")
        else:
            log("[upstream] 补丁全部可用，通常只需更新锁文件即可。")

    if args.update:
        lock.update({"sha": head, "date": commits[-1]["date"] if commits else now, "checked_at": now})
        LOCK.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        log(f"[upstream] 锁文件已更新到 {head[:7]}（写入 {LOCK}；判定基准 {lock_source}）")

    return EXIT_CHANGED


if __name__ == "__main__":
    raise SystemExit(main())
