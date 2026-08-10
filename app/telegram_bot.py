import os
import time
import threading
import requests
from flask import Flask

from .config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID


# ============================================================
# Flask web server - required by Render
# ============================================================

app = Flask(__name__)


@app.route("/")
def home():
    return "Telegram bot is running!"


def start_web_server():
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)


# ============================================================
# Telegram settings
# ============================================================

TELEGRAM_MAX_LEN = 4000


def _check():
    if not TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN":
        raise RuntimeError(
            "Set TELEGRAM_BOT_TOKEN in environment variables."
        )

    if not TELEGRAM_CHAT_ID or TELEGRAM_CHAT_ID == "YOUR_CHAT_ID":
        raise RuntimeError(
            "Set TELEGRAM_CHAT_ID in environment variables."
        )


# ============================================================
# Telegram helpers
# ============================================================

def _telegram_url(method):
    return (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_BOT_TOKEN}/{method}"
    )


def _chunk(text, limit=TELEGRAM_MAX_LEN):
    text = str(text)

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


def send_message(text, chat_id=None):
    _check()

    target = chat_id or TELEGRAM_CHAT_ID

    parts = _chunk(text)

    results = []

    for i, part in enumerate(parts):

        label = ""

        if len(parts) > 1:
            label = f"({i + 1}/{len(parts)})\n"

        response = requests.post(
            _telegram_url("sendMessage"),
            json={
                "chat_id": target,
                "text": label + part
            },
            timeout=60
        )

        print(
            "Telegram sendMessage:",
            response.status_code,
            response.text[:500],
            flush=True
        )

        response.raise_for_status()

        results.append(response.json())

    return results


# ============================================================
# Telegram polling
# ============================================================

def _delete_webhook():
    print("Checking Telegram webhook...", flush=True)

    _check()

    try:
        response = requests.get(
            _telegram_url("deleteWebhook"),
            params={
                "drop_pending_updates": False
            },
            timeout=30
        )

        print(
            "deleteWebhook:",
            response.status_code,
            response.text,
            flush=True
        )

        response.raise_for_status()

    except Exception as exc:
        print(
            "deleteWebhook ERROR:",
            repr(exc),
            flush=True
        )


def _get_updates(offset=None):

    _check()

    params = {
        "timeout": 25,
        "allowed_updates": ["message"]
    }

    if offset is not None:
        params["offset"] = offset

    response = requests.get(
        _telegram_url("getUpdates"),
        params=params,
        timeout=35
    )

    response.raise_for_status()

    data = response.json()

    print(
        "Telegram getUpdates:",
        data,
        flush=True
    )

    return data.get("result", [])


# ============================================================
# Report generation
# ============================================================

def _make_report(mode):

    from .market_data import load_prices
    from .features import add_features
    from .predict import build_report, ensure_models

    print(
        f"Creating {mode} report...",
        flush=True
    )

    df = add_features(
        load_prices(refresh=None)
    )

    ensure_models(df)

    report = build_report(df, mode)

    print(
        f"{mode} report created.",
        flush=True
    )

    return report


# ============================================================
# Authorization
# ============================================================

def _authorized(chat_id):

    return str(chat_id) == str(TELEGRAM_CHAT_ID)


# ============================================================
# Telegram bot
# ============================================================

def run_bot():

    print(
        "======================================",
        flush=True
    )

    print(
        "Telegram command bot starting...",
        flush=True
    )

    print(
        "Configured CHAT ID:",
        TELEGRAM_CHAT_ID,
        flush=True
    )

    print(
        "======================================",
        flush=True
    )

    _check()

    # Remove webhook before polling.
    _delete_webhook()

    offset = None

    print(
        "Telegram command bot running",
        flush=True
    )

    while True:

        try:

            updates = _get_updates(offset)

            for update in updates:

                update_id = update.get("update_id")

                if update_id is not None:
                    offset = update_id + 1

                message = update.get("message") or {}

                chat = message.get("chat") or {}

                chat_id = chat.get("id")

                text = (
                    message.get("text") or ""
                ).strip().lower()

                print(
                    f"Received Telegram message: "
                    f"chat_id={chat_id}, "
                    f"text={text}",
                    flush=True
                )

                if not chat_id:
                    continue

                # Only allow your configured chat.
                if not _authorized(chat_id):

                    print(
                        f"Ignoring unauthorized chat: "
                        f"{chat_id}",
                        flush=True
                    )

                    continue

                # ----------------------------------------
                # START / HELP
                # ----------------------------------------

                if text in ("/start", "/help"):

                    send_message(
                        "Commands:\n"
                        "/report - full current report\n"
                        "/today - today market\n"
                        "/tomorrow - tomorrow outlook",
                        chat_id
                    )

                # ----------------------------------------
                # TODAY
                # ----------------------------------------

                elif text == "/today":

                    try:

                        report = _make_report("today")

                        send_message(
                            report,
                            chat_id
                        )

                    except Exception as exc:

                        print(
                            "TODAY ERROR:",
                            repr(exc),
                            flush=True
                        )

                        send_message(
                            f"Sorry, today's report failed:\n{exc}",
                            chat_id
                        )

                # ----------------------------------------
                # TOMORROW
                # ----------------------------------------

                elif text == "/tomorrow":

                    try:

                        report = _make_report("tomorrow")

                        send_message(
                            report,
                            chat_id
                        )

                    except Exception as exc:

                        print(
                            "TOMORROW ERROR:",
                            repr(exc),
                            flush=True
                        )

                        send_message(
                            f"Sorry, tomorrow's report failed:\n{exc}",
                            chat_id
                        )

                # ----------------------------------------
                # FULL REPORT
                # ----------------------------------------

                elif text == "/report":

                    try:

                        report = _make_report("full")

                        send_message(
                            report,
                            chat_id
                        )

                    except Exception as exc:

                        print(
                            "REPORT ERROR:",
                            repr(exc),
                            flush=True
                        )

                        send_message(
                            f"Sorry, the report failed:\n{exc}",
                            chat_id
                        )

                # ----------------------------------------
                # UNKNOWN COMMAND
                # ----------------------------------------

                else:

                    send_message(
                        "Unknown command.\n\n"
                        "Use /today, /tomorrow, or /report.",
                        chat_id
                    )

            time.sleep(1)

        except Exception as exc:

            print(
                "BOT ERROR:",
                repr(exc),
                flush=True
            )

            time.sleep(10)


# ============================================================
# Start Flask + Telegram bot
# ============================================================

if __name__ == "__main__":

    bot_thread = threading.Thread(
        target=run_bot,
        daemon=True
    )

    bot_thread.start()

    start_web_server()
