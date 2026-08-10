from datetime import datetime
from zoneinfo import ZoneInfo
import pathlib
import sys

from .market_data import load_prices
from .features import add_features
from .model import predict_pair, train_one, load_meta
from .levels import levels
from .news import sentiment
from .reasons import full_reasons
from .telegram_bot import send_message

IST = ZoneInfo('Asia/Kolkata')

# Maps the international asset name to the model key trained on the INR-priced
# (India benchmark) series. These are genuinely different models now -- see
# features.py / model.py -- not just the international model relabelled.
INDIA_ASSET = {'gold': 'igold', 'silver': 'isilver'}


def pct(v):
    return f'{v * 100:.0f}%'


def money(v, dec=0):
    return f'₹{v:,.{dec}f}'


def usd(v):
    return f'${v:,.2f}'


def emoji_bias(bias):
    return {'UP': '🟢', 'DOWN': '🔴', 'SIDEWAYS': '🟡'}[bias]


def ensure_models(df):
    root = pathlib.Path(__file__).resolve().parents[1]
    assets = ('gold', 'silver', 'igold', 'isilver')
    for asset in assets:
        for horizon in (1, 7):
            clf = root / 'models' / f'{asset}_clf_{horizon}.joblib'
            reg = root / 'models' / f'{asset}_reg_{horizon}.joblib'
            if not clf.exists() or not reg.exists():
                train_one(df, asset, horizon)


def international_block(asset, df):
    one = predict_pair(df, asset, 1)
    seven = predict_pair(df, asset, 7)
    current = float(df['tv_gold_close'].dropna().iloc[-1]) if asset == 'gold' and 'tv_gold_close' in df and df['tv_gold_close'].notna().any() else float(df[f'{asset}_close'].iloc[-1])
    er = one['expected_return']
    low = current * (1 + min(er, 0) - 0.01)
    high = current * (1 + max(er, 0) + 0.01)
    pr = one['probabilities']
    label = '🪙 GOLD' if asset == 'gold' else '🥈 SILVER'
    source_line = 'Source: TradingView TVC:GOLD\n' if asset == 'gold' and 'tv_gold_close' in df and df['tv_gold_close'].notna().any() else ''
    return (
        f'{label}\n'
        f'Current: {usd(current)}/oz\n'
        f'{source_line}'
        f'Tomorrow: {emoji_bias(one["bias"])} {one["bias"]}\n'
        f'UP {pct(pr["UP"])} | SIDEWAYS {pct(pr["SIDEWAYS"])} | DOWN {pct(pr["DOWN"])}\n'
        f'Expected: {usd(low)} – {usd(high)}\n'
        f'7-Day: {emoji_bias(seven["bias"])} {seven["bias"]} — {pct(max(seven["probabilities"].values()))}',
        one, seven
    )


def indian_block(asset, df):
    india_asset = INDIA_ASSET[asset]
    one = predict_pair(df, india_asset, 1)
    seven = predict_pair(df, india_asset, 7)
    col = 'india_gold24' if asset == 'gold' else 'india_silver999'
    current = float(df[col].iloc[-1])
    lv = levels(df, col)
    # The regressor now predicts the INR-priced series' own return (trained on
    # india_gold24 / india_silver999), so this is a real Indian-market forecast,
    # not the international return relabelled.
    er = one['expected_return']
    low = current * (1 + min(er, 0) - 0.02)
    high = current * (1 + max(er, 0) + 0.02)
    pr = one['probabilities']
    label = '🪙 GOLD 24K' if asset == 'gold' else '🥈 SILVER 999'
    unit = '/ 10g' if asset == 'gold' else '/ kg'
    return (
        f'{label}\n'
        f'Current: {money(current)}{unit}\n'
        f'Tomorrow: {emoji_bias(one["bias"])} {one["bias"]}\n'
        f'UP {pct(pr["UP"])} | SIDEWAYS {pct(pr["SIDEWAYS"])} | DOWN {pct(pr["DOWN"])}\n\n'
        f'Expected:\n{money(low)} – {money(high)}\n\n'
        f'Support:\nS1 {money(lv["support1"])}\nS2 {money(lv["support2"])}\n\n'
        f'Resistance:\nR1 {money(lv["resistance1"])}\nR2 {money(lv["resistance2"])}\n\n'
        f'7-Day: {emoji_bias(seven["bias"])} {seven["bias"]} — {pct(max(seven["probabilities"].values()))}',
        one, seven
    )


def today_block(asset, df, indian=False):
    col = ('india_gold24' if asset == 'gold' else 'india_silver999') if indian else f'{asset}_close'
    if asset == 'gold' and not indian and 'tv_gold_close' in df and df['tv_gold_close'].notna().any():
        current = float(df['tv_gold_close'].dropna().iloc[-1])
        change = float(df['tv_gold_change'].dropna().iloc[-1]) if 'tv_gold_change' in df and df['tv_gold_change'].notna().any() else 0
    else:
        current = float(df[col].iloc[-1])
        previous = float(df[col].iloc[-2]) if len(df) > 1 else current
        change = current / previous - 1 if previous else 0
    if change > 0.0005:
        bias = 'UP'
    elif change < -0.0005:
        bias = 'DOWN'
    else:
        bias = 'SIDEWAYS'
    # Confidence is deliberately modest because this is a current-session signal, not a future guarantee.
    confidence = min(0.95, max(0.50, 0.50 + abs(change) * 20))
    up = confidence if bias == 'UP' else (1 - confidence) / 2
    down = confidence if bias == 'DOWN' else (1 - confidence) / 2
    side = confidence if bias == 'SIDEWAYS' else 1 - up - down
    return bias, {'UP': up, 'SIDEWAYS': side, 'DOWN': down}, change


def _confidence_lines():
    """Short walk-forward backtest summary per model, so the report doesn't
    silently imply more certainty than the model has actually demonstrated."""
    lines = []
    labels = {'gold': 'Intl Gold', 'silver': 'Intl Silver', 'igold': 'India Gold', 'isilver': 'India Silver'}
    for asset, label in labels.items():
        meta = load_meta(asset, 1)
        if not meta or not meta.get('walk_forward'):
            continue
        wf = meta['walk_forward']
        lines.append(f"{label} (1D): {wf['mean_accuracy']*100:.0f}% vs {wf['baseline_accuracy']*100:.0f}% baseline")
    return lines


def build_report(df, mode='full'):
    news = sentiment()
    g = df.iloc[-1]
    reasons = full_reasons(df, news)
    gold_int, g1, g7 = international_block('gold', df)
    silver_int, s1, s7 = international_block('silver', df)
    gold_ind, gi1, gi7 = indian_block('gold', df)
    silver_ind, si1, si7 = indian_block('silver', df)

    gold_today, gp, gc = today_block('gold', df, indian=False)
    silver_today, sp, sc = today_block('silver', df, indian=False)
    gold_ind_today, gip, gic = today_block('gold', df, indian=True)
    silver_ind_today, sip, sic = today_block('silver', df, indian=True)

    tv_gold = float(df['tv_gold_close'].dropna().iloc[-1]) if 'tv_gold_close' in df and df['tv_gold_close'].notna().any() else float(g.gold_close)
    ratio = tv_gold / float(g.silver_close) if float(g.silver_close) else float(g.gold_silver_ratio)
    now = datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')

    if mode == 'today':
        return build_today_report(df, reasons, news, now, gold_ind_today, gip, gic, silver_ind_today, sip, sic, ratio)
    if mode == 'tomorrow':
        return build_tomorrow_report(df, reasons, news, now, g1, g7, s1, s7, gi1, gi7, si1, si7, ratio)

    macro_lines = '\n'.join(reasons['macro_lines'])
    main_gold = '\n'.join(f'• {x}' for x in reasons['gold']['reasons'][:4])
    main_silver = '\n'.join(f'• {x}' for x in reasons['silver']['reasons'][:4])
    indian_gold = '\n'.join(f'• {x}' for x in reasons['indian_gold_reasons'][:4])
    indian_silver = '\n'.join(f'• {x}' for x in reasons['indian_silver_reasons'][:4])
    fx_arrow = '🟢' if gic > 0 else '🔴' if gic < 0 else '🟡'
    confidence_lines = '\n'.join(_confidence_lines())
    backtest_block = ('\n🎯 MODEL BACKTEST (walk-forward, vs majority-class baseline)\n' + confidence_lines) if confidence_lines else ''

    return f'''🪙 GOLD + SILVER AI REPORT
━━━━━━━━━━━━━━━━━━━━
{now}

🌎 INTERNATIONAL MARKET

{gold_int}


{silver_int}


🇮🇳 INDIAN MARKET

{gold_ind}

22K: {money(float(g.india_gold22))} / 10g


{silver_ind}


🌎 MACRO
━━━━━━━━━━━━━━━━━━━━
{macro_lines}
Gold/Silver ratio: {ratio:.2f}
📰 News sentiment: {news:+.2f}

🤖 AI OVERALL VIEW
━━━━━━━━━━━━━━━━━━━━
International Gold: {emoji_bias(g1['bias'])} {g1['bias']}
International Silver: {emoji_bias(s1['bias'])} {s1['bias']}
Indian Gold: {emoji_bias(gi1['bias'])} {gi1['bias']}
Indian Silver: {emoji_bias(si1['bias'])} {si1['bias']}

🧠 WHY IS THE RATE MOVING?
━━━━━━━━━━━━━━━━━━━━
🪙 GOLD
{main_gold or '• Signals are mixed'}

🥈 SILVER
{main_silver or '• Signals are mixed'}

🇮🇳 INDIAN GOLD
{indian_gold or '• Signals are mixed'}

🇮🇳 INDIAN SILVER
{indian_silver or '• Signals are mixed'}

📌 TODAY
Indian Gold: {emoji_bias(gold_ind_today)} {gold_ind_today} ({gic:+.2%})
Indian Silver: {emoji_bias(silver_ind_today)} {silver_ind_today} ({sic:+.2%})
USD/INR impact: {fx_arrow} based on latest session movement
{backtest_block}

⚠️ Probability-based AI analysis; not guaranteed. Indian benchmark/proxy may differ from your shop rate, GST and making charges.'''


def build_today_report(df, reasons, news, now, gold_bias, gold_p, gold_change, silver_bias, silver_p, silver_change, ratio):
    macro = '\n'.join(reasons['macro_lines'])
    tv_gold = float(df['tv_gold_close'].dropna().iloc[-1]) if 'tv_gold_close' in df and df['tv_gold_close'].notna().any() else float(df.gold_close.iloc[-1])
    tv_gold_change = float(df['tv_gold_change'].dropna().iloc[-1]) if 'tv_gold_change' in df and df['tv_gold_change'].notna().any() else gold_change
    silver_current = float(df.silver_close.iloc[-1])
    silver_prev = float(df.silver_close.iloc[-2]) if len(df) > 1 else silver_current
    silver_change = silver_current / silver_prev - 1 if silver_prev else 0
    silver_bias = 'UP' if silver_change > 0.0005 else 'DOWN' if silver_change < -0.0005 else 'SIDEWAYS'
    silver_conf = min(0.95, max(0.50, 0.50 + abs(silver_change) * 20))
    rem = (1 - silver_conf) / 2
    silver_p = {'UP': silver_conf if silver_bias == 'UP' else rem, 'SIDEWAYS': silver_conf if silver_bias == 'SIDEWAYS' else rem, 'DOWN': silver_conf if silver_bias == 'DOWN' else rem}
    ig_change = float(df.india_gold24.iloc[-1]) / float(df.india_gold24.iloc[-2]) - 1 if len(df) > 1 else 0
    is_change = float(df.india_silver999.iloc[-1]) / float(df.india_silver999.iloc[-2]) - 1 if len(df) > 1 else 0
    ig_bias = 'UP' if ig_change > 0.0005 else 'DOWN' if ig_change < -0.0005 else 'SIDEWAYS'
    is_bias = 'UP' if is_change > 0.0005 else 'DOWN' if is_change < -0.0005 else 'SIDEWAYS'
    gold_reasons = '\n'.join('• '+x for x in reasons['gold']['reasons'][:4]) or '• Signals are mixed'
    silver_reasons = '\n'.join('• '+x for x in reasons['silver']['reasons'][:4]) or '• Signals are mixed'
    indian_reasons = '\n'.join('• '+x for x in (reasons['indian_gold_reasons'] + reasons['indian_silver_reasons'])[:5]) or '• Signals are mixed'
    return f'''🪙 GOLD + SILVER AI — TODAY
━━━━━━━━━━━━━━━━━━━━
{now}

🌎 INTERNATIONAL MARKET

🪙 GOLD
Current: {usd(tv_gold)}/oz
Source: TradingView TVC:GOLD
Today: {emoji_bias(gold_bias)} {gold_bias}
UP {pct(gold_p['UP'])} | SIDEWAYS {pct(gold_p['SIDEWAYS'])} | DOWN {pct(gold_p['DOWN'])}
Change: {tv_gold_change:+.2%}

🥈 SILVER
Current: {usd(silver_current)}/oz
Today: {emoji_bias(silver_bias)} {silver_bias}
UP {pct(silver_p['UP'])} | SIDEWAYS {pct(silver_p['SIDEWAYS'])} | DOWN {pct(silver_p['DOWN'])}
Change: {silver_change:+.2%}

🇮🇳 INDIAN MARKET

🪙 GOLD 24K
Current: {money(float(df.india_gold24.iloc[-1]))} / 10g
Today: {emoji_bias(ig_bias)} {ig_bias}
Change: {ig_change:+.2%}

🥈 SILVER 999
Current: {money(float(df.india_silver999.iloc[-1]))} / kg
Today: {emoji_bias(is_bias)} {is_bias}
Change: {is_change:+.2%}

🌎 MACRO
━━━━━━━━━━━━━━━━━━━━
{macro}
Gold/Silver ratio: {ratio:.2f}
📰 News sentiment: {news:+.2f}

🧠 WHY IS THE RATE MOVING?
━━━━━━━━━━━━━━━━━━━━
🪙 Gold:
{gold_reasons}

🥈 Silver:
{silver_reasons}

🇮🇳 Indian market:
{indian_reasons}

⚠️ Today's direction is based on the latest available market session/data.'''


def build_tomorrow_report(df, reasons, news, now, gold, gold7, silver, silver7, india_gold_pred, india_gold_pred7, india_silver_pred, india_silver_pred7, ratio):
    """Build the complete tomorrow report: international + Indian + reasons.

    `gold`/`gold7`/`silver`/`silver7` are the INTERNATIONAL model predictions.
    `india_gold_pred`/`india_gold_pred7`/`india_silver_pred`/`india_silver_pred7`
    are the separate India-specific (igold/isilver) model predictions.
    Previously this function only received one set of predictions (the Indian
    ones) and reused them for the International section too -- harmless while
    both models were literally the same call, but wrong now that they're
    trained on different targets.
    """
    macro = '\n'.join(reasons['macro_lines'])
    tv_gold = float(df['tv_gold_close'].dropna().iloc[-1]) if 'tv_gold_close' in df and df['tv_gold_close'].notna().any() else float(df.gold_close.iloc[-1])
    silver_current = float(df.silver_close.iloc[-1])

    gold_er = gold['expected_return']
    silver_er = silver['expected_return']
    gold_low = tv_gold * (1 + min(gold_er, 0) - 0.01)
    gold_high = tv_gold * (1 + max(gold_er, 0) + 0.01)
    silver_low = silver_current * (1 + min(silver_er, 0) - 0.01)
    silver_high = silver_current * (1 + max(silver_er, 0) + 0.01)

    india_gold = float(df.india_gold24.iloc[-1])
    india_silver = float(df.india_silver999.iloc[-1])
    gold_lv = levels(df, 'india_gold24')
    silver_lv = levels(df, 'india_silver999')
    india_gold_er = india_gold_pred['expected_return']
    india_silver_er = india_silver_pred['expected_return']

    gold_reasons = '\n'.join('• ' + x for x in reasons['gold']['reasons'][:5]) or '• Gold signals are mixed'
    silver_reasons = '\n'.join('• ' + x for x in reasons['silver']['reasons'][:5]) or '• Silver signals are mixed'
    indian_gold_reasons = '\n'.join('• ' + x for x in reasons['indian_gold_reasons'][:5]) or '• Indian Gold signals are mixed'
    indian_silver_reasons = '\n'.join('• ' + x for x in reasons['indian_silver_reasons'][:5]) or '• Indian Silver signals are mixed'
    macro_reason_lines = [f'• {line}' for line in reasons['macro_lines'] if line.startswith(('DXY:', 'US 10Y:', 'USD/INR:', 'News sentiment:'))]
    macro_reason_text = '\n'.join(macro_reason_lines) or '• Macro signals are mixed'

    return f"""📅 GOLD + SILVER — TOMORROW OUTLOOK
━━━━━━━━━━━━━━━━━━━━
{now}

🌎 INTERNATIONAL MARKET
━━━━━━━━━━━━━━━━━━━━

🪙 GOLD
Current: {usd(tv_gold)}/oz
Source: TradingView TVC:GOLD
Tomorrow: {emoji_bias(gold['bias'])} {gold['bias']}
UP {pct(gold['probabilities']['UP'])} | SIDEWAYS {pct(gold['probabilities']['SIDEWAYS'])} | DOWN {pct(gold['probabilities']['DOWN'])}
Expected: {usd(gold_low)} – {usd(gold_high)}
7-Day: {emoji_bias(gold7['bias'])} {gold7['bias']} — {pct(max(gold7['probabilities'].values()))}

🧠 WHY COULD GOLD MOVE?
{gold_reasons}

🥈 SILVER
Current: {usd(silver_current)}/oz
Tomorrow: {emoji_bias(silver['bias'])} {silver['bias']}
UP {pct(silver['probabilities']['UP'])} | SIDEWAYS {pct(silver['probabilities']['SIDEWAYS'])} | DOWN {pct(silver['probabilities']['DOWN'])}
Expected: {usd(silver_low)} – {usd(silver_high)}
7-Day: {emoji_bias(silver7['bias'])} {silver7['bias']} — {pct(max(silver7['probabilities'].values()))}

🧠 WHY COULD SILVER MOVE?
{silver_reasons}

🇮🇳 INDIAN MARKET
━━━━━━━━━━━━━━━━━━━━

🪙 GOLD 24K
Current: {money(india_gold)} / 10g
Tomorrow: {emoji_bias(india_gold_pred['bias'])} {india_gold_pred['bias']}
UP {pct(india_gold_pred['probabilities']['UP'])} | SIDEWAYS {pct(india_gold_pred['probabilities']['SIDEWAYS'])} | DOWN {pct(india_gold_pred['probabilities']['DOWN'])}

Expected:
{money(india_gold * (1 + min(india_gold_er, 0) - 0.02))} – {money(india_gold * (1 + max(india_gold_er, 0) + 0.02))}

Support:
S1 {money(gold_lv['support1'])}
S2 {money(gold_lv['support2'])}

Resistance:
R1 {money(gold_lv['resistance1'])}
R2 {money(gold_lv['resistance2'])}

22K: {money(float(df.india_gold22.iloc[-1]))} / 10g
7-Day: {emoji_bias(india_gold_pred7['bias'])} {india_gold_pred7['bias']} — {pct(max(india_gold_pred7['probabilities'].values()))}

🧠 WHY COULD INDIAN GOLD MOVE?
{indian_gold_reasons}

🥈 SILVER 999
Current: {money(india_silver)} / kg
Tomorrow: {emoji_bias(india_silver_pred['bias'])} {india_silver_pred['bias']}
UP {pct(india_silver_pred['probabilities']['UP'])} | SIDEWAYS {pct(india_silver_pred['probabilities']['SIDEWAYS'])} | DOWN {pct(india_silver_pred['probabilities']['DOWN'])}

Expected:
{money(india_silver * (1 + min(india_silver_er, 0) - 0.02))} – {money(india_silver * (1 + max(india_silver_er, 0) + 0.02))}

Support:
S1 {money(silver_lv['support1'])}
S2 {money(silver_lv['support2'])}

Resistance:
R1 {money(silver_lv['resistance1'])}
R2 {money(silver_lv['resistance2'])}

7-Day: {emoji_bias(india_silver_pred7['bias'])} {india_silver_pred7['bias']} — {pct(max(india_silver_pred7['probabilities'].values()))}

🧠 WHY COULD INDIAN SILVER MOVE?
{indian_silver_reasons}

🌎 MACRO
━━━━━━━━━━━━━━━━━━━━
{macro}
Gold/Silver ratio: {ratio:.2f}
📰 News sentiment: {news:+.2f}

🧠 MAIN FACTORS FOR TOMORROW
━━━━━━━━━━━━━━━━━━━━
{macro_reason_text}
• International price movement and technical momentum
• USD/INR impact on Indian benchmark prices
• Gold/Silver ratio and silver momentum

🤖 AI OVERALL VIEW
━━━━━━━━━━━━━━━━━━━━
International Gold: {emoji_bias(gold['bias'])} {gold['bias']}
International Silver: {emoji_bias(silver['bias'])} {silver['bias']}
Indian Gold: {emoji_bias(india_gold_pred['bias'])} {india_gold_pred['bias']}
Indian Silver: {emoji_bias(india_silver_pred['bias'])} {india_silver_pred['bias']}

⚠️ Probability-based AI analysis; not guaranteed. Indian benchmark/proxy may differ from your shop rate, GST and making charges."""


def main():
    df = add_features(load_prices(refresh=True))
    ensure_models(df)
    mode = 'full'
    if '--today' in sys.argv:
        mode = 'today'
    elif '--tomorrow' in sys.argv:
        mode = 'tomorrow'
    text = build_report(df, mode)
    print(text)
    if '--telegram' in sys.argv:
        send_message(text)


if __name__ == '__main__':
    main()
