import os
import threading
from flask import Flask

app = Flask(__name__)

@app.route("/")
def home():
    return "Telegram bot is running!"

def start_web_server():
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)

import time
import requests
from .config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

TELEGRAM_MAX_LEN = 4000  # Telegram's real cap is 4096; leave headroom for split markers.


def _check():
    if not TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN == 'YOUR_BOT_TOKEN':
        raise RuntimeError('Set TELEGRAM_BOT_TOKEN in .env or GitHub Secrets.')
    if not TELEGRAM_CHAT_ID or TELEGRAM_CHAT_ID == 'YOUR_CHAT_ID':
        raise RuntimeError('Set TELEGRAM_CHAT_ID in .env or GitHub Secrets.')


def _chunk(text, limit=TELEGRAM_MAX_LEN):
    """Split text into <= limit-character chunks on line boundaries where
    possible, so a report never gets silently dropped for exceeding Telegram's
    ~4096-character sendMessage limit."""
    if len(text) <= limit:
        return [text]
    chunks = []
    lines = text.split('\n')
    current = ''
    for line in lines:
        candidate = f'{current}\n{line}' if current else line
        if len(candidate) > limit:
            if current:
                chunks.append(current)
            if len(line) > limit:
                for i in range(0, len(line), limit):
                    chunks.append(line[i:i + limit])
                current = ''
            else:
                current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def send_message(text, chat_id=None):
    _check()
    target = chat_id or TELEGRAM_CHAT_ID
    url = f'https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage'
    results = []
    parts = _chunk(text)
    for i, part in enumerate(parts):
        label = f'({i+1}/{len(parts)})\n' if len(parts) > 1 else ''
        r = requests.post(url, json={'chat_id': target, 'text': label + part}, timeout=60)
        r.raise_for_status()
        results.append(r.json())
    return results


def _get_updates(offset=None):
    _check()
    url = f'https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates'
    params = {'timeout': 25}
    if offset is not None:
        params['offset'] = offset
    r = requests.get(url, params=params, timeout=35)
    r.raise_for_status()
    return r.json().get('result', [])


def _make_report(mode):
    from .market_data import load_prices
    from .features import add_features
    from .predict import build_report, ensure_models
    # refresh=None: only re-download/retrain if the cached data is stale
    # (see market_data.REFRESH_STALE_HOURS), instead of unconditionally
    # re-downloading 5 years of data and retraining 4 models on every
    # /report the user sends.
    df = add_features(load_prices(refresh=None))
    ensure_models(df)
    return build_report(df, mode)


def _authorized(chat_id):
    # Only the configured owner chat may command the bot. Without this check,
    # anyone who finds the bot's username on Telegram could trigger a full
    # data download + model retrain cycle on demand.
    return str(chat_id) == str(TELEGRAM_CHAT_ID)


def run_bot():
    '''Long-running polling bot. Commands: /report, /today, /tomorrow.'''
    _check()
    offset = None
    print('Telegram command bot running')
    while True:
        try:
            for update in _get_updates(offset):
                offset = update['update_id'] + 1
                message = update.get('message') or {}
                chat = message.get('chat') or {}
                chat_id = chat.get('id')
                text = (message.get('text') or '').strip().lower().split()[0] if message.get('text') else ''
                if not chat_id:
                    continue
                if not _authorized(chat_id):
                    print(f'Ignoring message from unauthorized chat_id={chat_id}')
                    continue
                if text in ('/start', '/help'):
                    send_message('Commands:\n/report - full current report\n/today - today market\n/tomorrow - tomorrow outlook', chat_id)
                elif text == '/report':
                    send_message(_make_report('full'), chat_id)
                elif text == '/today':
                    send_message(_make_report('today'), chat_id)
                elif text == '/tomorrow':
                    send_message(_make_report('tomorrow'), chat_id)
            time.sleep(1)
        except Exception as exc:
            print(f'Bot error: {exc}')
            time.sleep(10)


if __name__ == '__main__':
    run_bot()
