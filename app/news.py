import re
import feedparser
from urllib.parse import quote

# Word-boundary matching. The previous version used plain substring checks
# (`'up' in title`), which false-positived on words like "update", "upside",
# "group", "again" (contains "gain"), "shortfall" (contains "fall"), etc.,
# quietly polluting the sentiment score with unrelated headlines.
_POS = ['bullish', 'rise', 'rises', 'rising', 'surge', 'surges', 'higher', 'gain', 'gains', 'up', 'rally', 'rallies']
_NEG = ['bearish', 'fall', 'falls', 'falling', 'drop', 'drops', 'lower', 'loss', 'down', 'slump', 'slumps']
_POS_RE = re.compile(r'\b(' + '|'.join(_POS) + r')\b')
_NEG_RE = re.compile(r'\b(' + '|'.join(_NEG) + r')\b')


def sentiment():
    # Lightweight news signal. It is deliberately small so price/macro data remain dominant.
    try:
        q = quote('gold silver markets')
        feed = feedparser.parse(f'https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en')
        score = 0
        for e in feed.entries[:20]:
            t = (e.get('title') or '').lower()
            score += len(_POS_RE.findall(t)) - len(_NEG_RE.findall(t))
        return max(-1, min(1, score / 20))
    except Exception:
        return 0.0
