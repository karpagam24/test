import numpy as np
import pandas as pd


def rsi(s, period=14):
    delta = s.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    avg_down = down.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = avg_up / avg_down.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(high, low, close, period=14):
    prev = close.shift(1)
    tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean()


def atr_close_only(close, period=14):
    """ATR proxy for series that have no separate High/Low (e.g. the synthetic
    india_gold24 / india_silver999 columns). Uses close-to-close absolute moves
    instead of the usual High-Low true range.

    IMPORTANT: this must be used (not the futures-based gold/silver ATR) whenever
    computing support/resistance bands for the India-priced columns -- gold_atr14 /
    silver_atr14 are in USD/oz units and are far too small to be meaningful against
    an INR-per-10g price level.
    """
    tr = close.diff().abs()
    return tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean()


def add_features(df):
    x = df.copy()
    for asset in ['gold', 'silver']:
        c = x[f'{asset}_close']
        x[f'{asset}_ret1'] = c.pct_change()
        x[f'{asset}_ret5'] = c.pct_change(5)
        x[f'{asset}_ema20'] = c.ewm(span=20, adjust=False).mean()
        x[f'{asset}_ema50'] = c.ewm(span=50, adjust=False).mean()
        x[f'{asset}_ema200'] = c.ewm(span=200, adjust=False).mean()
        x[f'{asset}_rsi14'] = rsi(c)
        fast = c.ewm(span=12, adjust=False).mean()
        slow = c.ewm(span=26, adjust=False).mean()
        x[f'{asset}_macd'] = fast - slow
        x[f'{asset}_atr14'] = atr(x[f'{asset}_high'], x[f'{asset}_low'], c)
        x[f'{asset}_vol20'] = c.pct_change().rolling(20).std()

    x['gold_silver_ratio'] = x['gold_close'] / x['silver_close'].replace(0, np.nan)
    x['usdinr_ret1'] = x['usdinr_close'].pct_change()
    x['usdinr_ret5'] = x['usdinr_close'].pct_change(5)
    x['dxy_ret5'] = x['dxy_close'].pct_change(5)
    x['us10y_change5'] = x['us10y_close'].diff(5)
    x['oil_ret5'] = x['oil_close'].pct_change(5)

    # Close-only ATR for the India-priced (INR) series -- used for support/resistance
    # bands. Must NOT reuse the USD/oz gold_atr14/silver_atr14 values (unit mismatch).
    for col in ['india_gold24', 'india_silver999']:
        if col in x:
            x[f'{col}_atr14'] = atr_close_only(x[col])

    # Direction target: 0 down, 1 sideways, 2 up.
    # Trained on the *international* (USD) close, used for the international report.
    for asset in ['gold', 'silver']:
        for horizon in [1, 7]:
            future = x[f'{asset}_close'].shift(-horizon) / x[f'{asset}_close'] - 1
            x[f'{asset}_ret_future{horizon}'] = future
            x[f'{asset}_y{horizon}'] = np.select(
                [future < -0.003, future > 0.003], [0, 2], default=1
            )

    # India-specific targets, trained on the INR-priced (india_gold24 / india_silver999)
    # series so the Indian forecast genuinely reflects USD/INR moves instead of just
    # reusing the international model's bias under a different label.
    india_target_cols = {'igold': 'india_gold24', 'isilver': 'india_silver999'}
    for key, col in india_target_cols.items():
        if col not in x:
            continue
        for horizon in [1, 7]:
            future = x[col].shift(-horizon) / x[col] - 1
            x[f'{key}_ret_future{horizon}'] = future
            x[f'{key}_y{horizon}'] = np.select(
                [future < -0.003, future > 0.003], [0, 2], default=1
            )

    return x


def feature_columns(df):
    exclude = set()
    for c in df.columns:
        if '_y1' in c or '_y7' in c or '_ret_future1' in c or '_ret_future7' in c:
            exclude.add(c)
    # tv_gold_close / tv_gold_change are display-only: by construction they are
    # NaN for the entire history and only ever populated for the most recent
    # row, so training on them is pure noise (and triggers an
    # "all-NaN column" warning from SimpleImputer on every fit).
    exclude.update({'tv_gold_close', 'tv_gold_change'})
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
