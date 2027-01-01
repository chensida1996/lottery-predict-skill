#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""期号跨年推算工具（纯标准库，供导出脚本与巡检守卫共用）。

规则：
  * 兼容 5 位期号（YYNNN，如 26151）与 7 位期号（YYYYNNN，如 2026151），输出保持同样位数；
  * 年度序号每期 +1；跨年时从新年度的 001 重新开始；
  * 若提供最新一期开奖日期与彩种，则按该彩种开奖周历找到下一开奖日，
    用下一开奖日所在年份判断是否跨年（双色球：周二/周四/周日；大乐透：周一/周三/周六）；
  * 未提供日期时，若北京时间当前年份已晚于期号年份则进入下一年度 001，否则序号 +1。
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Optional, Union

BEIJING = timezone(timedelta(hours=8))

# Python weekday(): Monday=0 .. Sunday=6
DRAW_WEEKDAYS = {
    "ssq": frozenset({1, 3, 6}),  # 周二、周四、周日
    "dlt": frozenset({0, 2, 5}),  # 周一、周三、周六
}


def _parse_date(value: Union[str, date, datetime]) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if len(text) < 10:
        raise ValueError(f"开奖日期格式异常：{value!r}")
    return datetime.strptime(text[:10], "%Y-%m-%d").date()


def parse_issue(issue: str) -> tuple[int, int, int]:
    """返回 (年份, 年度序号, 期号位数)。"""
    text = str(issue).strip()
    if not text.isdigit():
        raise ValueError(f"期号格式异常：{issue!r}")
    if len(text) == 5:
        year = 2000 + int(text[:2])
        seq = int(text[2:])
        width = 5
    elif len(text) == 7:
        year = int(text[:4])
        seq = int(text[4:])
        width = 7
    else:
        raise ValueError(f"期号位数异常（仅支持 5 位或 7 位）：{issue!r}")
    if not 1 <= seq <= 999:
        raise ValueError(f"期号年度序号异常：{issue!r}")
    return year, seq, width


def format_issue(year: int, seq: int, width: int) -> str:
    if width == 5:
        if not 2000 <= year <= 2099:
            raise ValueError(f"5 位期号年份超出范围：{year}")
        return f"{year - 2000:02d}{seq:03d}"
    return f"{year:04d}{seq:03d}"


def _next_draw_year(latest_draw: date, code: Optional[str]) -> int:
    """按开奖周历找到下一开奖日，返回其年份；未知彩种退回最新开奖日 +1 天。"""
    weekdays = DRAW_WEEKDAYS.get((code or "").lower())
    if not weekdays:
        return (latest_draw + timedelta(days=1)).year
    candidate = latest_draw + timedelta(days=1)
    for _ in range(14):
        if candidate.weekday() in weekdays:
            return candidate.year
        candidate += timedelta(days=1)
    return candidate.year


def next_issue(
    latest_issue: str,
    latest_date: Optional[Union[str, date, datetime]] = None,
    code: Optional[str] = None,
    *,
    today: Optional[Union[str, date, datetime]] = None,
) -> str:
    """由最新一期期号与开奖日期推算下一期期号。"""
    year, seq, width = parse_issue(latest_issue)

    if latest_date:
        draw_date = _parse_date(latest_date)
        next_year = _next_draw_year(draw_date, code)
    else:
        now = _parse_date(today) if today else datetime.now(BEIJING).date()
        next_year = now.year if now.year > year else year

    if next_year > year:
        return format_issue(next_year, 1, width)
    if seq >= 999:
        raise ValueError(f"期号年度序号已到上限：{latest_issue}")
    return format_issue(year, seq + 1, width)


__all__ = ["next_issue", "parse_issue", "format_issue", "DRAW_WEEKDAYS"]
