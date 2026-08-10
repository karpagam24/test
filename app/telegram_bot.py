import os
import threading
import time

import requests
from flask import Flask

from .config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID


# ---------------------------------------------------------
# Render web server
# ---------------------------------------------------------

app = Flask(__name__)


@app.route("/")
def home():
    return "Telegram bot is running!"


def start_web_server():
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)


# ---------------------------------------------------------
# Telegram settings
# ---------------------------------------------------------

TELEGRAM_MAX_LEN = 4000


# ---------------------------------------------------------
# Check Telegram configuration
# ---------------------------------------------------------

def _check():
    if (
        not TELEGRAM_BOT_TOKEN
        or TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN"
    ):
        raise RuntimeError(
            "Set TELEGRAM_BOT_TOKEN in .env or GitHub Secrets."
        )

    if (
        not TELEGRAM_CHAT_ID
        or TELEGRAM_CHAT_ID == "YOUR_CHAT_ID"
    ):
        raise RuntimeError(
            "Set TELEGRAM_CHAT_ID in .env or GitHub Secrets."
        )


# ---------------------------------------------------------
# Split long Telegram messages
# ---------------------------------------------------------

def _chunk(text, limit=TELEGRAM_MAX_LEN):
    """
    Split text into chunks small enough for Telegram.
    Prefer splitting on line boundaries.
    """

    if len(text) <= limit:
        return [text]

    chunks = []
    lines = text.split("\n")
    current = ""

    for line in lines:
        candidate = f"{current}\n{line}" if current else line

        if len(candidate) > limit:

            if current:
                chunks.append(current)

            if len(line) > limit:
                for i in range(0, len(line), limit):
                    chunks.append(line[i:i + limit])

                current = ""
            else:
                current = line

        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


# ---------------------------------------------------------
# Send Telegram message
# ---------------------------------------------------------

def send_message(text, chat_id=None):
    _check()

    target = chat_id or TELEGRAM_CHAT_ID

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    )

    results = []

    parts = _chunk(text)

    for i, part in enumerate(parts):

        label = (
            f"({i + 1}/{len(parts)})\n"
            if len(parts) > 1
            else ""
        )

        response = requests.post(
            url,
            json={
                "chat_id": target,
                "text": label + part,
            },
            timeout=60,
        )

        response.raise_for_status()

        results.append(response.json())

    return results


# ---------------------------------------------------------
# Get Telegram updates
# ---------------------------------------------------------

def _get_updates(offset=None):
    _check()

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_BOT_TOKEN}/getUpdates"
    )

    params = {
        "timeout": 25
    }

    if offset is not None:
        params["offset"] = offset

    response = requests.get(
        url,
        params=params,
        timeout=35,
    )

    response.raise_for_status()

    return response.json().get("result", [])


# ---------------------------------------------------------
# Generate market report
# ---------------------------------------------------------

def _make_report(mode):
    from .market_data import load_prices
    from .features import add_features
    from .predict import build_report, ensure_models

    # Only refresh/download data when the cached data is stale.
    df = add_features(
        load_prices(refresh=None)
    )

    ensure_models(df)

    return build_report(df, mode)


# ---------------------------------------------------------
# Check authorized Telegram chat
# ---------------------------------------------------------

def _authorized(chat_id):
    return str(chat_id) == str(TELEGRAM_CHAT_ID)


# ---------------------------------------------------------
# Run Telegram bot
# ---------------------------------------------------------

def run_bot():
    """
    Long-running Telegram polling bot.

    Commands:
        /report
        /today
        /tomorrow
    """

    _check()

    offset = None

    print("Telegram command bot running")

    while True:

        try:

            updates = _get_updates(offset)

            for update in updates:

                offset = update["update_id"] + 1

                message = update.get("message") or {}
                chat = message.get("chat") or {}

                chat_id = chat.get("id")

                if not chat_id:
                    continue

                raw_text = message.get("text") or ""
                raw_text = raw_text.strip()

                if not raw_text:
                    continue

                text = raw_text.split()[0].lower()

                # Only allow your configured Telegram chat.
                if not _authorized(chat_id):

                    print(
                        "Ignoring message from unauthorized "
                        f"chat_id={chat_id}"
                    )

                    continue

                # /start or /help
                if text in ("/start", "/help"):

                    send_message(
                        "Commands:\n"
                        "/report - full current report\n"
                        "/today - today market\n"
                        "/tomorrow - tomorrow outlook",
                        chat_id,
                    )

                # /report
                elif text == "/report":

                    print("Generating full report...")

                    report = _make_report("full")

                    send_message(
                        report,
                        chat_id,
                    )

                # /today
                elif text == "/today":

                    print("Generating today's report...")

                    report = _make_report("today")

                    send_message(
                        report,
                        chat_id,
                    )

                # /tomorrow
                elif text == "/tomorrow":

                    print("Generating tomorrow's report...")

                    report = _make_report("tomorrow")

                    send_message(
                        report,
                        chat_id,
                    )

                time.sleep(1)

        except Exception as exc:

            print(
                f"Bot error: {type(exc).__name__}: {exc}"
            )

            time.sleep(10)


# ---------------------------------------------------------
# Start everything
# ---------------------------------------------------------

if __name__ == "__main__":

    # Start Flask in the background so Render detects
    # the open PORT required for a Web Service.
    web_thread = threading.Thread(
        target=start_web_server,
        daemon=True,
    )

    web_thread.start()

    # Start Telegram polling.
    run_bot()
