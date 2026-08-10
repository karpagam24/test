from __future__ import annotations
import json, re
from datetime import datetime, timedelta, timezone
from io import StringIO
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from .config import DATA_DIR, IBJA_URL, LOOKBACK_YEARS, OUNCE_GRAMS, TICKERS, GOLD_PREMIUM, SILVER_PREMIUM
from .tradingview import fetch_tradingview_gold

REFRESH_STALE_HOURS = 6  # how old data/market_daily.csv can be before we force a re-download


def _download(ticker, start):
    d = yf.download(ticker, start=start.strftime('%Y-%m-%d'), end=(datetime.now(timezone.utc)+timedelta(days=1)).strftime('%Y-%m-%d'), progress=False, auto_adjust=False, threads=False)
    if d is None or d.empty:
        raise RuntimeError(f'No data returned for {ticker}')
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d.index = pd.to_datetime(d.index).tz_localize(None)
    cols = [c for c in ['Open','High','Low','Close','Volume'] if c in d.columns]
    return d[cols]


def _num(s):
    if s is None: return None
    m = re.search(r'-?\d[\d,]*(?:\.\d+)?', str(s))
    return float(m.group(0).replace(',','')) if m else None


def fetch_ibja_latest():
    r = requests.get(IBJA_URL, headers={'User-Agent':'Mozilla/5.0'}, timeout=25)
    r.raise_for_status(); html = r.text
    result = {'date': datetime.now().date().isoformat(), 'source': IBJA_URL}
    # Try labelled HTML first.
    # NOTE: these patterns are built with plain string concatenation, not f-strings.
    # An f-string containing a literal regex quantifier like `{0,500}` gets parsed by
    # Python as an f-string expression (the tuple `(0, 500)`) instead of being passed
    # through to the regex engine, silently producing a pattern that can never match.
    for label, key in [('Gold 999','gold_999'),('Gold 916','gold_916'),('Silver 999','silver_999')]:
        esc = re.escape(label)
        patterns = [
            r'data-label=["\']' + esc + r'["\'][^>]*>\s*([^<]+)',
            esc + r'.{0,500}?₹?\s*([0-9,]+(?:\.\d+)?)',
        ]
        for p in patterns:
            m = re.search(p, html, re.I|re.S)
            if m:
                result[key] = _num(m.group(1)); break
    # Fallback: parse tables from StringIO (never pass raw HTML as a filename).
    if not all(k in result for k in ['gold_999','silver_999']):
        try:
            tables = pd.read_html(StringIO(html))
            for t in tables:
                text = t.to_string(index=False)
                for label, key in [('Gold 999','gold_999'),('Gold 916','gold_916'),('Silver 999','silver_999')]:
                    if key in result: continue
                    m = re.search(re.escape(label) + r'.*?([0-9][0-9,]+(?:\.\d+)?)', text, re.I|re.S)
                    if m: result[key] = _num(m.group(1))
        except Exception:
            pass
    return result


def _proxy_gold(g, fx, premium): return g * fx * 10 / OUNCE_GRAMS * premium

def _proxy_silver(s, fx, premium): return s * fx * 1000 / OUNCE_GRAMS * premium


def download_prices():
    start = datetime.now(timezone.utc) - timedelta(days=365*LOOKBACK_YEARS + 30)
    frames = []
    for name, ticker in TICKERS.items():
        d = _download(ticker, start)
        d = d.rename(columns={c: f'{name}_{c.lower()}' for c in d.columns})
        frames.append(d)
    df=pd.concat(frames,axis=1).sort_index().ffill()
    df=df.dropna(subset=['gold_close','silver_close','usdinr_close'])
    try: ibja=fetch_ibja_latest()
    except Exception as e: ibja={'date':datetime.now().date().isoformat(),'source':IBJA_URL,'error':str(e)}
    last=df.iloc[-1]
    gp=GOLD_PREMIUM; sp=SILVER_PREMIUM
    if ibja.get('gold_999'):
        proxy=_proxy_gold(last.gold_close,last.usdinr_close,gp); gp*=float(ibja['gold_999'])/proxy
    if ibja.get('silver_999'):
        proxy=_proxy_silver(last.silver_close,last.usdinr_close,sp); sp*=float(ibja['silver_999'])/proxy
    df['india_gold24']=_proxy_gold(df.gold_close,df.usdinr_close,gp)
    df['india_gold22']=df['india_gold24']*916/999
    df['india_silver999']=_proxy_silver(df.silver_close,df.usdinr_close,sp)
    if ibja.get('gold_999'): df.loc[df.index[-1],'india_gold24']=float(ibja['gold_999'])
    if ibja.get('gold_916'): df.loc[df.index[-1],'india_gold22']=float(ibja['gold_916'])
    if ibja.get('silver_999'): df.loc[df.index[-1],'india_silver999']=float(ibja['silver_999'])
    df=df.ffill()
    # Exact displayed international gold reference: TradingView TVC:GOLD.
    # Keep the historical GC=F series for the ML model, but store the latest
    # TradingView quote separately so the report never confuses futures with TVC:GOLD.
    try:
        tv = fetch_tradingview_gold()
    except Exception as e:
        tv = {'symbol': 'TVC:GOLD', 'url': 'https://in.tradingview.com/symbols/GOLD/', 'source': 'TradingView TVC:GOLD', 'error': str(e)}
    df['tv_gold_close'] = np.nan
    df['tv_gold_change'] = np.nan
    if tv.get('close') is not None:
        df.loc[df.index[-1], 'tv_gold_close'] = float(tv['close'])
    if tv.get('change') is not None:
        df.loc[df.index[-1], 'tv_gold_change'] = float(tv['change']) / 100.0
    (DATA_DIR/'tradingview_gold_latest.json').write_text(json.dumps(tv,indent=2),encoding='utf-8')
    df.to_csv(DATA_DIR/'market_daily.csv')
    (DATA_DIR/'ibja_latest.json').write_text(json.dumps(ibja,indent=2),encoding='utf-8')
    return df


def _is_stale(path, hours=REFRESH_STALE_HOURS):
    if not path.exists():
        return True
    age = datetime.now(timezone.utc) - datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return age > timedelta(hours=hours)


def load_prices(refresh=True):
    """refresh=True forces a fresh download. refresh=False reuses the CSV if present.
    refresh=None (used by the Telegram bot) only re-downloads when the cached file is
    missing or older than REFRESH_STALE_HOURS, so repeated /report commands from users
    don't each trigger a full re-download + retrain cycle."""
    p = DATA_DIR/'market_daily.csv'
    if refresh is True:
        return download_prices()
    if refresh is None:
        if _is_stale(p):
            return download_prices()
        return pd.read_csv(p, index_col=0, parse_dates=True).ffill()
    if refresh is False and not p.exists():
        return download_prices()
    return pd.read_csv(p, index_col=0, parse_dates=True).ffill()
