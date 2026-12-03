# lottery-predict-skill

A reproducible experiment harness and honest evaluation layer for the LSTM + CRF lottery
sequence model from **[zepen/predict_Lottery_ticket](https://github.com/zepen/predict_Lottery_ticket)**.

> **This is not a predictor and not a number-picking tool.** The upstream README says "for
> entertainment only". The value here is running the network end to end and then computing,
> with correct statistics, whether it actually beats random chance.

## What it does

Five commands wrap the whole pipeline:

```bash
python scripts/lottery.py setup                       # clone upstream + patch + create Python 3.11 env
python scripts/lottery.py data    --name ssq          # download historical draws
python scripts/lottery.py train   --name ssq --split 0.7
python scripts/lottery.py predict --name ssq
python scripts/lottery.py check   --name ssq --split 0.7   # honest scoring vs. random baseline
```

Plays: `ssq` (Double Color Ball), `dlt` (Super Lotto), `qlc` (Seven Happy Numbers).

## Relationship to upstream

**This is not an official version of the upstream project and has no affiliation with or
endorsement from its author.**

- Upstream: https://github.com/zepen/predict_Lottery_ticket — author: **zepen**
- Upstream license: **none** (no LICENSE file; GitHub reports no detected license, i.e. all
  rights reserved)
- This repository therefore **does not copy, bundle, or redistribute any upstream code**.
  `setup` clones upstream into `./work/repo` **at runtime, on your own machine**. All upstream
  copyright remains with its author. See [NOTICE](NOTICE).

## Differences from upstream

1. **Fixes a crash**: the `ssq` branch of `run_predict.py` reads `m_args["sequence_len"]`, but
   `config.py` only defines `red_sequence_len` for `ssq`, so prediction raises `KeyError` and the
   broad `except` masks it as "model failed to load".
2. **Working dependency stack on Windows**: upstream pins `tensorflow-addons==0.23.0`, which has
   no Windows wheels; `setup` falls back to `tensorflow-cpu==2.12.0 / keras==2.12.0 /
   tensorflow-addons==0.20.0 / numpy==1.23.5` on `win32` only.
3. **Correct evaluation**: upstream compares predictions with ground truth *position by
   position*, but lottery numbers are unordered sets, so its printed hit rates are meaningless
   (red 7.89%, blue 0.0%). `check` uses **set intersection** plus the **hypergeometric random
   baseline** and reports `z` / `p`. `|z| < 1.96` ⇒ indistinguishable from random ⇒ no signal.

Note: 500.com history is in reverse chronological order, so upstream's "test set" (the tail of
the data) is actually the *oldest* draws — it is not an out-of-time evaluation. `check` prints
the evaluation range explicitly.

## Requirements

Python 3.11 (pulled automatically by `uv`), [`uv`](https://docs.astral.sh/uv/), and `git`.
First install downloads roughly 600 MB – 1 GB; disk usage about 2 GB. Data download requires
access to `datachart.500.com`.

## Reference result (2026-11-27, Windows, full SSQ history)

Red-ball set hits per draw **1.055** vs. random baseline **1.091** (z = −1.35, p = 0.18);
blue-ball hit rate **5.68%** vs. **6.25%** (z = −0.76, p = 0.45). Verdict: **no signal**, which
is exactly what this baseline should produce. Single runs vary a lot (`epochs=1`), so repeat
several times before drawing conclusions.

## License and attribution

- **Original parts of this repository** (`SKILL.md`, `scripts/`, docs): [MIT License](LICENSE),
  `Copyright (c) 2026 chensida1996`.
- **Upstream** `zepen/predict_Lottery_ticket`: **no license**, all rights reserved by author
  zepen. Its code is **not in this repository**, and this project's MIT license does **not**
  cover it or grant any rights over it. No upstream code is redistributed here.

## Disclaimer

For technical research and entertainment only: studying sequence models, reproducing an
open-source implementation, and practising statistical testing. Lottery draws are independent
random events. **No number recommendations are provided**, nothing here is betting advice, and
nothing here should be used to make wagering decisions.
