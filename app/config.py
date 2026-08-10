from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
MODEL_DIR = ROOT / 'models'
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

load_dotenv(ROOT / '.env')

TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN', '').strip()
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID', '').strip()

LOOKBACK_YEARS = int(os.getenv('LOOKBACK_YEARS', '5'))
IBJA_URL = os.getenv('IBJA_URL', 'https://ibjarates.com/')
GOLD_PREMIUM = float(os.getenv('GOLD_PREMIUM', '1.0'))
SILVER_PREMIUM = float(os.getenv('SILVER_PREMIUM', '1.0'))

TICKERS = {
    'gold': 'GC=F',
    'silver': 'SI=F',
    'usdinr': 'USDINR=X',
    'dxy': 'DX-Y.NYB',
    'us10y': '^TNX',
    'oil': 'CL=F',
}

OUNCE_GRAMS = 31.1034768
