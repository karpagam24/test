import math


def _arrow(v, positive='🟢', negative='🔴', neutral='🟡', eps=0.0):
    if v > eps:
        return positive
    if v < -eps:
        return negative
    return neutral


def _direction_text(v):
    return 'Bullish' if v > 0 else 'Bearish' if v < 0 else 'Neutral'


def macro_signals(df):
    row = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else row
    out = []

    dxy = float(row['dxy_close']) - float(prev['dxy_close'])
    y10 = float(row['us10y_close']) - float(prev['us10y_close'])
    fx = float(row['usdinr_close']) - float(prev['usdinr_close'])

    out.append(('DXY', dxy, 'weaker' if dxy < 0 else 'stronger' if dxy > 0 else 'flat'))
    out.append(('US 10Y', y10, 'easing' if y10 < 0 else 'rising' if y10 > 0 else 'flat'))
    out.append(('USD/INR', fx, 'easing' if fx < 0 else 'rising' if fx > 0 else 'flat'))
    return out


def asset_reason_data(df, asset):
    row = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else row
    close = float(row[f'{asset}_close'])
    prev_close = float(prev[f'{asset}_close'])
    ret1 = close / prev_close - 1 if prev_close else 0.0
    ret5 = float(row.get(f'{asset}_ret5', 0) or 0)
    ema20 = float(row[f'{asset}_ema20'])
    ema50 = float(row[f'{asset}_ema50'])
    rsi = float(row[f'{asset}_rsi14']) if math.isfinite(float(row[f'{asset}_rsi14'])) else 50.0
    macd = float(row[f'{asset}_macd'])

    score = 0.0
    reasons = []

    if ret1 > 0:
        score += 1
        reasons.append(f'{asset.title()} price gained in the latest session')
    elif ret1 < 0:
        score -= 1
        reasons.append(f'{asset.title()} price fell in the latest session')

    if ret5 > 0:
        score += 1
        reasons.append('5-session momentum is positive')
    elif ret5 < 0:
        score -= 1
        reasons.append('5-session momentum is negative')

    if close > ema20:
        score += 1
        reasons.append('price is above the 20-EMA')
    elif close < ema20:
        score -= 1
        reasons.append('price is below the 20-EMA')

    if ema20 > ema50:
        score += 1
        reasons.append('20-EMA is above 50-EMA')
    elif ema20 < ema50:
        score -= 1
        reasons.append('20-EMA is below 50-EMA')

    if macd > 0:
        score += 0.5
    elif macd < 0:
        score -= 0.5

    if rsi >= 70:
        reasons.append(f'RSI is overbought ({rsi:.0f})')
        score -= 0.5
    elif rsi <= 30:
        reasons.append(f'RSI is oversold ({rsi:.0f})')
        score += 0.5

    return {'score': score, 'reasons': reasons, 'ret1': ret1, 'ret5': ret5, 'rsi': rsi}


def full_reasons(df, news_score):
    macro = macro_signals(df)
    gold = asset_reason_data(df, 'gold')
    silver = asset_reason_data(df, 'silver')

    macro_score = 0
    macro_lines = []
    macro_impact = []
    for name, change, state in macro:
        # DXY and US 10Y are conventionally headwinds for gold/silver when they rise.
        # USD/INR is different: it does not push the *international* (USD) price at
        # all -- it only re-prices the international move into rupees. It is handled
        # separately below via fx_change, not folded into macro_score here.
        if name in ('DXY', 'US 10Y'):
            positive = change < 0
            if change != 0:
                macro_score += 1 if positive else -1
            icon = '🟢' if positive else '🔴' if change != 0 else '🟡'
        else:
            icon = '🟡'
        label = {'DXY': 'Weakening' if change < 0 else 'Strengthening' if change > 0 else 'Flat',
                 'US 10Y': 'Easing' if change < 0 else 'Rising' if change > 0 else 'Flat',
                 'USD/INR': 'Easing' if change < 0 else 'Rising' if change > 0 else 'Flat'}[name]
        macro_lines.append(f'{name}: {icon} {label}')

    if news_score > 0.1:
        macro_score += 1
        macro_lines.append('News sentiment: 🟢 Positive')
    elif news_score < -0.1:
        macro_score -= 1
        macro_lines.append('News sentiment: 🔴 Negative')
    else:
        macro_lines.append('News sentiment: 🟡 Neutral')

    def reason_summary(asset_data, extra_lines=None):
        lines = list(asset_data['reasons'][:4])
        if extra_lines:
            lines = lines[:3] + extra_lines
        if not lines:
            lines = ['Signals are mixed']
        return lines[:4]

    # Indian market direction = international technical score, adjusted for USD/INR.
    # A weaker rupee (USDINR rising, fx_change > 0) means the SAME international gold
    # price converts into MORE rupees -- that is bullish for the INR price, not bearish.
    # (Previously this was inverted: a weaker rupee was subtracting from the score.)
    fx_change = float(df['usdinr_close'].iloc[-1] / df['usdinr_close'].iloc[-2] - 1) if len(df) > 1 else 0.0
    fx_multiplier = 1 if fx_change > 0 else -1 if fx_change < 0 else 0
    indian_gold_score = gold['score'] + fx_multiplier * 0.75
    indian_silver_score = silver['score'] + fx_multiplier * 0.75

    if fx_change > 0:
        fx_reason = 'Rupee weakened vs USD, supportive for INR gold/silver prices'
    elif fx_change < 0:
        fx_reason = 'Rupee strengthened vs USD, a headwind for INR gold/silver prices'
    else:
        fx_reason = None

    return {
        'macro_score': macro_score,
        'macro_lines': macro_lines,
        'gold': gold,
        'silver': silver,
        'indian_gold_score': indian_gold_score,
        'indian_silver_score': indian_silver_score,
        'indian_gold_reasons': reason_summary(gold, [fx_reason] if fx_reason else None),
        'indian_silver_reasons': reason_summary(silver, [fx_reason] if fx_reason else None),
    }
