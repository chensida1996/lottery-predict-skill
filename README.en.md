# lottery-predict-skill

A reproducible experiment harness and honest evaluation layer for the LSTM lottery
sequence model from **[KittenCN/predict_Lottery_ticket](https://github.com/KittenCN/predict_Lottery_ticket)**
(v2.0).

> **This is not a predictor and not a number-picking tool.** The upstream README says "for
> study and research only". The value here is running the network end to end and then computing,
> with correct statistics, whether it actually beats random chance.

## What it does

Five commands wrap the whole pipeline:

```bash
python scripts/lottery.py setup                       # clone upstream + patch + create Python 3.11 env
python scripts/lottery.py data    --name ssq          # full history + 500.com/17500.cn dual-source check
python scripts/lottery.py train   --name ssq          # defaults: window=5 batch=32 red/blue epochs=10 seed=42
python scripts/lottery.py predict --name ssq --json-out ../pred_ssq_latest.json
python scripts/lottery.py check   --name ssq          # walk-forward out-of-time scoring
```

Plays: `ssq` (Double Color Ball), `dlt` (Super Lotto).

## Relationship to upstream

**This is not an official version of the upstream project and has no affiliation with or
endorsement from its author.**

- Upstream: https://github.com/KittenCN/predict_Lottery_ticket — author: **KittenCN**
- Upstream version: v2.0, pinned commit `6cf60bb730e78e5e77ab0fdcd151fced9f19385a`
- Upstream license: **GPL-3.0**
- This repository **does not copy, bundle, or redistribute any upstream code**.
  `setup` clones upstream into `./work/repo` **at runtime, on your own machine** and checks out
  the pinned commit. All upstream copyright remains with its author. See [NOTICE](NOTICE).

## Runtime patches vs upstream

1. **Full history fetch**: upstream requests `history.shtml` for ssq/dlt and gets only the latest
   30 draws. The patch uses `newinc/history.php` (about 3547 ssq draws / 2968 dlt draws).
2. **Dual-source latest-draw check**: after downloading, the latest 500.com row is compared with
   the last line of `data.17500.cn/ssq_asc.txt` or `dlt_asc.txt`; a mismatch raises an error.
3. **DLT back-zone dedupe**: upstream argmaxes each of the two back numbers independently and can
   repeat; the patch greedily picks distinct numbers and validates counts/ranges/uniqueness.
4. **Fixed seed**: `LOTTERY_SEED` (default 42, override with `--seed`) fixes Python/NumPy/TensorFlow
   seeds and the shuffle seed.
5. **Honest scoring**: `check` runs walk-forward out-of-time validation: for each recent draw it
   trains/updates only on prior draws and predicts the next one; it reports set-intersection hits,
   hypergeometric random baseline, `z` / two-sided `p`, separately for front/back zones, and
   repeats over multiple seeds.
6. **Cross-year issue numbering**: `predict_issue` comes from `_issue_utils.next_issue`. It reads
   the latest draw date (CSV date column, verification metadata, or 500.com latest page), finds the
   next draw day by the play's weekly schedule (ssq Tue/Thu/Sun, dlt Mon/Wed/Sat), and resets the
   yearly sequence to `001` when crossing into a new year. 5-digit `26151` (2026-12-31) → `27001`,
   7-digit `2026151` → `2027001`; `27001` → `27002`. `scripts/check_upstream.py --json` exposes a
   `cross_year_fix` guard (8 cases) so the old `int + 1` logic cannot regress.

## Requirements

Python 3.11 (pulled automatically by `uv`), [`uv`](https://docs.astral.sh/uv/), and `git`.
First install downloads roughly 600 MB – 1 GB; disk usage about 2 GB. Data download requires
access to `datachart.500.com` and `data.17500.cn`.

## Predict JSON

Compatible with the previous local-adapter structure: `predict_issue`, `single_prediction`,
`groups` (exactly one group with `source/red/blue`), optional `red_ranking/red_scores/blue_ranking/blue_scores`.

## License and attribution

- **Original parts of this repository** (`SKILL.md`, `scripts/`, docs): [MIT License](LICENSE),
  `Copyright (c) 2026 chensida1996`.
- **Upstream** `KittenCN/predict_Lottery_ticket`: **GPL-3.0**, copyright KittenCN. Its code is
  **not in this repository**, and this project's MIT license does **not** cover it or grant any
  rights over it. Local modifications to the cloned upstream copy remain under GPL-3.0.

## Disclaimer

For technical research and entertainment only: studying sequence models, reproducing an
open-source implementation, and practising statistical testing. Lottery draws are independent
random events. **No number recommendations are provided**, nothing here is betting advice, and
nothing here should be used to make wagering decisions.
