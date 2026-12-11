# Finnhub AP Research collector — starter

Fixed sample: 51 US stocks, 25 Information Technology and 26 other GICS sectors. This is a standalone starter, not a replacement applied to the existing MarketLab repository. Python 3.11+ recommended.

## Setup (Windows PowerShell)

1. Register at https://finnhub.io/register and obtain a key. Do not put the key in source code or share it in your research log.
2. Extract this project and open a terminal inside it.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:FINNHUB_API_KEY = "YOUR_KEY_HERE"
```

Start with a small live test (the exported grid always includes all 51 symbols, so the other 50 remain missing):

```powershell
python collect.py collect --start 2026-12-01 --end 2026-12-09 --symbols AAPL --only news
```

With appropriate premium access for both data sets, collect three years:

```powershell
python collect.py collect --start 2023-12-10 --end 2026-12-09 --full-news-history
```

If your plan provides only the last year of news, omit `--full-news-history`. For prices only, add `--only prices`. The collector never substitutes fabricated data when access is denied. Dates are inclusive and must end before the current Eastern date. For incremental updates, choose the new interval (or overlap several days), then export the entire research period:

```powershell
python collect.py export --start 2023-12-10 --end 2026-12-09
```

Files: `research.sqlite` (prices, news metadata and score, news query status, audit); `research_dataset.csv` (one row per ticker per NYSE session); `research_dataset.csv.manifest.json` (counts and SHA-256). A repeated request updates candle rows; news is deduplicated by symbol and provider ID, or fallback content identifier. Archive immutable copies of the database and manifests for each experiment. Keep raw data private and check your provider terms for storage, derived data and redistribution rights.

## Methods and limitations

- Finnhub `/stock/candle` daily OHLCV is split-adjusted per provider documentation, not necessarily dividend-adjusted. Daily timestamps are interpreted as UTC session date labels; verify against real samples. `/company-news` is requested in seven-day windows. The free tier covers approximately one year of news; candles are premium. A successful news query is not proof of full historical coverage; inspect entitlement and possible truncation. Empty responses are not assumed to be zero sentiment. No social media collection or trading is implemented.
- FinBERT scores headline text as P(positive) minus P(negative). Text is processed in memory and not stored; the news database records publication timestamp, URL, source, text SHA-256, score and model identifier. Set `FINBERT_REVISION` to an immutable Hugging Face commit before final collection, and lock installed package versions (`pip freeze > environment.lock.txt`). Default model revision is `main`, suitable only for prototyping. Use a fresh database when changing scoring revision.
- Decision cutoff is 18:00 America/New_York each trading session. News after the previous cutoff through the current cutoff is aggregated, including weekends and holidays. Coverage flags mean all relevant calendar dates were queried successfully, not that all articles were returned. Historical publication timestamps do not prove actual real-time availability; retrospective revisions and data vendor backfills remain limitations. The `fetched_at` field records actual collection time. Do not claim a point-in-time historical backtest without verifying data vintages.
- Features: daily close-to-close return, trailing 20-session sample standard deviation of daily returns annualized using sqrt(252), trailing 20-session SMA, news article count and mean sentiment. Missing or warm-up values remain blank. The label is next session open-to-close return, not a feature. Train with chronological splits and fit preprocessing only on training observations. The last row's label is missing. Drop any labels that cross train/validation/test boundaries.
- Selection is a fixed current sample, not historical index membership: survivorship/selection bias remains. The default three-year dates are a proposed fixed range; change them if your research protocol uses other dates. News sentiment measures headline tone, not actual investor opinions. No trading transaction cost, model evaluation, cloud scheduling or dashboard is implemented in this starter.

## Offline validation

```powershell
python -m unittest -v test_collect.py
```

Tests use synthetic fixtures only; no fabricated observations are included in a real collection. Live API calls and FinBERT inference require your API key, appropriate subscription, and downloaded model weights.

Sources: https://finnhub.io/docs/api ; https://huggingface.co/ProsusAI/finbert ; https://pypi.org/project/exchange-calendars/
