"""Fetch recent Yahoo news; preserve source dates, never manufacture history."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__(); self.parts = []
    def handle_data(self, data): self.parts.append(data)


def clean(value):
    parser = PlainText(); parser.feed(unescape(str(value or '')))
    return ' '.join(' '.join(parser.parts).split())


def normalize(articles, symbol):
    rows, seen, skipped = [], set(), 0
    for article in articles:
        try:
            content = article.get('content') or article
            title = clean(content.get('title'))
            stamp = content.get('pubDate') or article.get('providerPublishTime')
            if isinstance(stamp, (int,float)):
                published = datetime.fromtimestamp(stamp, timezone.utc)
            else:
                published = datetime.fromisoformat(stamp.replace('Z','+00:00'))
                if published.tzinfo is None: raise ValueError('Missing timezone')
                published = published.astimezone(timezone.utc)
            if not title: raise ValueError('Empty headline')
            key = (published.date(),title.casefold())
            if key in seen: continue
            seen.add(key)
            provider = content.get('provider') or {}
            url = content.get('canonicalUrl') or content.get('clickThroughUrl') or {}
            rows.append(dict(date=published.date().isoformat(),symbol=symbol,headline=title,
                             published_at=published.isoformat(),
                             publisher=clean(provider.get('displayName') or article.get('publisher')),
                             url=url.get('url') or article.get('link') or ''))
        except (ValueError, TypeError, AttributeError, OverflowError, OSError):
            skipped += 1
    return rows, skipped


def download_news(tickers, count=20, refresh=False, cache_dir=None):
    symbols = sorted(set(tickers.upper().replace(',',' ').split()))
    if not symbols or not 1 <= int(count) <= 100:
        raise ValueError('Enter tickers and a news count from 1 to 100.')
    folder = Path(cache_dir) if cache_dir else Path(__file__).resolve().parent/'data_cache'/'news'
    key = hashlib.sha256(json.dumps([symbols,int(count),'news-v1']).encode()).hexdigest()[:20]
    path = folder/(key+'.csv')
    if path.exists() and not refresh:
        with path.open(newline='',encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        if rows and all(r.get('date') and r.get('symbol') and r.get('headline') for r in rows):
            return path,rows,True,[]
    import yfinance as yf
    rows, notices = [], []
    for symbol in symbols:
        # Any request exception aborts the refresh, preserving the previous cache.
        articles = yf.Ticker(symbol).get_news(count=int(count),tab='news')
        if not isinstance(articles,list): raise ValueError('Unexpected news response for '+symbol)
        cleaned, skipped = normalize(articles,symbol)
        rows.extend(cleaned)
        if not cleaned: notices.append(symbol+': no valid recent headlines returned.')
        if skipped: notices.append('%s: skipped %d entries missing valid title/publication time.'%(symbol,skipped))
    if not rows:
        raise ValueError('No usable news returned. Previous cache preserved; check tickers or retry later.')
    rows.sort(key=lambda r:(r['date'],r['symbol'],r['published_at'],r['headline']))
    folder.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=['date','symbol','headline','published_at','publisher','url'])
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)
    return path,rows,False,notices
