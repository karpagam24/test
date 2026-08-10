# Gold + Silver AI Predictor V3.2 (bugfix release)

This version uses **TradingView TVC:GOLD** as the displayed international gold reference. TradingView identifies `GOLD` as `TVC:GOLD`, its Charts/CFD gold symbol.

- International Gold display: TradingView `TVC:GOLD`
- International Silver: existing silver market feed
- Indian Gold 24K / 22K: IBJA reference/proxy, forecast by its **own** model (see Changelog)
- Indian Silver 999: IBJA reference/proxy, forecast by its **own** model (see Changelog)
- Telegram: `/report`, `/today`, `/tomorrow`, `/help`

## Important data-source note
The code first requests the exact TradingView symbol `TVC:GOLD` from TradingView's public scanner endpoint. It then tries the TradingView GOLD page as a fallback. It does **not silently substitute GC=F or XAUUSD** for the displayed TradingView Gold value. If TradingView cannot provide the exact quote, the latest report records the error instead of pretending another price is the TradingView price.

TradingView states that `TVC:` symbols are calculated by TradingView from multiple sources and are different instruments from exchange/other-provider counterparts.

## Run

```cmd
python -m app.train
python -m app.predict
python -m app.predict --telegram
python -m app.telegram_bot
```

Telegram commands:

- `/report` — full report
- `/today` — current international + Indian market report
- `/tomorrow` — tomorrow outlook
- `/help` — commands

Never upload `.env` or your Telegram bot token to GitHub.

## Changelog: V3.1 → V3.2

Fixes from a full code audit:

1. **Indian support/resistance levels were computed with the wrong instrument's ATR** (USD/oz gold ATR applied to an INR/10g price), making S1/S2/R1/R2 nearly equal to the current price. `levels()` now always uses the ATR of the exact column it's leveling, and `features.py` computes a proper close-only ATR for `india_gold24` / `india_silver999`.
2. **`download_prices()` called Yahoo Finance 3x per ticker** due to a leftover, never-deleted first loop. Removed; each ticker is now downloaded once per refresh.
3. **A regex in the IBJA scraper was silently broken by f-string interpolation** — `rf'...{0,500}?...'` was evaluated as an f-string expression (`(0, 500)` as a tuple) instead of a regex quantifier. Rebuilt with plain string concatenation.
4. **USD/INR direction was inverted** in the Indian "reasons" score — a weakening rupee (which *raises* the INR gold/silver price) was previously subtracting from the score instead of adding to it. Fixed, and an explicit FX reason line is now included in the Indian reasoning text.
5. **"Indian" predictions were not actually India-specific** — they called the exact same model/features as the international forecast, just displayed against a different current price. There are now two additional models (`igold`, `isilver`) trained directly on `india_gold24` / `india_silver999` returns, so USD/INR moves genuinely affect the Indian forecast instead of only affecting the narrative text next to it. `build_tomorrow_report` now takes and displays the international and Indian predictions separately instead of conflating them.
6. **`levels()`'s NaN check inspected the whole column instead of the latest row**, which could leak a `nan` into a displayed price. Fixed to check the latest value directly.
7. **News sentiment used naive substring matching** (`'up' in title`), which false-positived on words like "update", "upside", "again" (contains "gain"), "shortfall" (contains "fall"). Switched to word-boundary regex matching.
8. **Telegram messages could exceed the ~4096-character `sendMessage` limit** and fail outright. `send_message()` now chunks long reports across multiple messages.
9. **The Telegram bot answered any user who messaged it**, not just the configured owner, letting anyone trigger a full data refresh + retrain on demand. It now only responds to `TELEGRAM_CHAT_ID`.
10. **Every `/report` command triggered a full 5-year re-download and model retrain.** `load_prices(refresh=None)` (used by the bot) now only refreshes if the cached data is more than `REFRESH_STALE_HOURS` (default 6h) old, and the GitHub Actions workflow now caches `models/` between scheduled runs.
11. Added a walk-forward (multi-fold, forward-chaining) backtest alongside the original 80/20 holdout, compared against a majority-class baseline, and surfaced a short accuracy summary in the full report footer — so the report doesn't imply more model confidence than has actually been demonstrated out-of-sample.
12. Pinned `requirements.txt` to upper-bound version ranges instead of open-ended `>=`, to avoid a future major-version bump silently breaking the pipeline.

### Known limitations (not fixed, by design/scope)
- IBJA page scraping and the TradingView scanner/page endpoints are both unofficial and can break if either site changes its markup. Check `data/ibja_latest.json` and `data/tradingview_gold_latest.json` for an `"error"` key to detect degraded fallback mode.
- The historical `india_gold24`/`india_silver999` series applies **today's** calibrated premium/duty factor retroactively across all 5 years of history. This is fine for display purposes but means those columns shouldn't be treated as a precise historical record if you extend the feature set further.
- This is a probability-based statistical tool, not financial advice. Indian benchmark/proxy prices will differ from your local dealer's rate, and don't include GST or making charges.

## Telegram command bot (interactive)

The project already includes a long-polling Telegram command listener in `app/telegram_bot.py`.
It supports:

- `/start` or `/help` — show commands
- `/today` — current market report
- `/report` — full current report
- `/tomorrow` — tomorrow outlook

### Windows test

1. Create `.env` from `.env.example` and set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
2. Install dependencies: `pip install -r requirements.txt`
3. Run `run_telegram_bot.bat` or `python -m app.telegram_bot`.
4. Keep that window running. Send `/today`, `/report`, or `/tomorrow` to the bot.

The command listener uses Telegram long polling, so GitHub Actions is **not** used for the listener. GitHub Actions can continue to run scheduled reports, while a continuously running host (or your Windows PC) runs `app.telegram_bot`.

Only the configured `TELEGRAM_CHAT_ID` is authorized to trigger commands.
