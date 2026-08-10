import pandas as pd


def levels(df, col):
    """Support/resistance bands around the latest value of `col`.

    Always uses the ATR computed on `col` itself (col + '_atr14'), never a
    different asset's ATR. Previously this derived the ATR column from the
    *asset name* (gold_atr14 / silver_atr14, which are in USD/oz units) even
    when `col` was india_gold24 / india_silver999 (INR per 10g / per kg),
    producing support/resistance bands that were off by only a few rupees on
    a ~70,000+ rupee price -- i.e. effectively meaningless.

    Also fixes a latent bug where the old NaN check (`.notna().any()`) looked
    at the whole column instead of the latest row, so a NaN in just the most
    recent ATR value could leak through as `float('nan')` into the report.
    """
    p = float(df[col].iloc[-1])
    atr_col = f'{col}_atr14'
    if atr_col in df.columns and pd.notna(df[atr_col].iloc[-1]):
        a = float(df[atr_col].iloc[-1])
    else:
        a = p * .01
    return {'support1': p - a, 'support2': p - 2 * a, 'resistance1': p + a, 'resistance2': p + 2 * a}
