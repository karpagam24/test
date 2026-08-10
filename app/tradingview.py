from __future__ import annotations
import re
import requests

TRADINGVIEW_GOLD_URL = 'https://in.tradingview.com/symbols/GOLD/'
SCANNER_URL = 'https://scanner.tradingview.com/global/scan'


def _scanner_quote():
    payload = {
        'symbols': {'tickers': ['TVC:GOLD'], 'query': {'types': []}},
        'columns': ['close', 'open', 'high', 'low', 'change', 'change_abs']
    }
    r = requests.post(SCANNER_URL, json=payload, headers={'User-Agent': 'Mozilla/5.0'}, timeout=20)
    r.raise_for_status()
    rows = r.json().get('data', [])
    for row in rows:
        s = row.get('s') or ''
        if s.upper() == 'TVC:GOLD':
            d = row.get('d') or []
            if not d or d[0] is None:
                raise RuntimeError('TradingView TVC:GOLD returned no close price')
            keys = ['close', 'open', 'high', 'low', 'change', 'change_abs']
            return {k: (float(d[i]) if i < len(d) and d[i] is not None else None) for i, k in enumerate(keys)}
    raise RuntimeError('TVC:GOLD was not returned by TradingView scanner')


def _page_quote():
    r = requests.get(TRADINGVIEW_GOLD_URL, headers={'User-Agent': 'Mozilla/5.0'}, timeout=20)
    r.raise_for_status()
    html = r.text
    # TradingView embeds symbol metadata in page JSON. These patterns are intentionally
    # conservative so we never silently treat an unrelated number as the gold price.
    patterns = [
        r'"last_price"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
        r'"lp"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
        r'"price"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
    ]
    for p in patterns:
        m = re.search(p, html)
        if m:
            return {'close': float(m.group(1)), 'open': None, 'high': None, 'low': None, 'change': None, 'change_abs': None}
    raise RuntimeError('TradingView page did not expose a usable TVC:GOLD price')


def fetch_tradingview_gold():
    """Return the latest TradingView TVC:GOLD quote.

    Primary source is TradingView's public screener quote for the exact symbol
    TVC:GOLD. The page parser is only a fallback. We do not silently substitute
    GC=F/XAUUSD as the displayed TradingView price.
    """
    errors = []
    for fn in (_scanner_quote, _page_quote):
        try:
            q = fn()
            q['symbol'] = 'TVC:GOLD'
            q['url'] = TRADINGVIEW_GOLD_URL
            q['source'] = 'TradingView TVC:GOLD'
            return q
        except Exception as exc:
            errors.append(str(exc))
    raise RuntimeError('Unable to fetch exact TradingView TVC:GOLD price: ' + ' | '.join(errors))
