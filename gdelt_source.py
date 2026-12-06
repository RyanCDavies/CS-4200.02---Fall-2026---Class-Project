"""Import historical GDELT GKG/article-list files into the app's news schema."""
import csv
import html
import io
import json
import re
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import unquote, urlparse

from news_source import clean


TITLE_RE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.IGNORECASE | re.DOTALL)
URL_RE = re.compile(r"^https?://", re.IGNORECASE)


def _date(value):
    value = str(value or "").strip()
    for fmt in ("%Y%m%d%H%M%S", "%Y%m%d", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(value[:len(datetime.now().strftime(fmt))], fmt).date()
        except ValueError:
            pass
    return None


def _title(extras, url):
    match = TITLE_RE.search(str(extras or ""))
    if match:
        value = html.unescape(match.group(1))
        if value.strip():
            return clean(value)
    return ""


def _slug_title(url):
    slug = unquote(urlparse(url).path.rstrip("/").rsplit("/", 1)[-1])
    return clean(re.sub(r"[-_]+", " ", slug))


def _aliases(symbol, aliases):
    values = {symbol.upper()}
    values.update(a.upper() for a in aliases.get(symbol.upper(), []))
    return values


def _matches(symbol, aliases, title, url, organizations, all_names):
    haystack = " %s %s %s %s " % (title, url, organizations, all_names)
    for alias in _aliases(symbol, aliases):
        if re.search(r"(?<![A-Z0-9])%s(?![A-Z0-9])" % re.escape(alias), haystack, re.IGNORECASE):
            return True
    return False


def _normalize(rows, symbols, start=None, end=None, aliases=None):
    aliases = aliases or {}
    symbols = [s.upper() for s in symbols]
    output, seen = [], set()
    for row in rows:
        day = row.get("day")
        if not day or (start and day < start) or (end and day >= end):
            continue
        title = clean(row.get("headline"))
        if not title:
            continue
        matched = [s for s in symbols if _matches(s, aliases, title, row.get("url", ""), row.get("organizations", ""), row.get("all_names", ""))]
        for symbol in matched:
            key = (day, symbol, title.casefold())
            if key in seen:
                continue
            seen.add(key)
            output.append({
                "date": day.isoformat(), "symbol": symbol, "headline": title,
                "published_at": row.get("published_at", day.isoformat()),
                "publisher": clean(row.get("publisher", "GDELT")), "url": row.get("url", ""),
            })
    return output


def _parse_article_list(text):
    rows = []
    sample = text[:4096]
    delimiter = "\t" if "\t" in sample else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    for raw in reader:
        lowered = {str(k).strip().lower(): v for k, v in raw.items() if k is not None}
        day = _date(lowered.get("date") or lowered.get("published") or lowered.get("published_utc") or lowered.get("datetime"))
        title = lowered.get("title") or lowered.get("headline") or lowered.get("page_title") or ""
        url = lowered.get("url") or lowered.get("article_url") or lowered.get("documentidentifier") or ""
        if day and title:
            rows.append({"day": day, "headline": title, "url": url, "publisher": lowered.get("domain") or lowered.get("source") or "GDELT"})
    return rows


def _parse_gkg(text):
    rows = []
    for fields in csv.reader(io.StringIO(text), delimiter="\t"):
        if len(fields) < 25:
            continue
        day = _date(fields[1])
        url, publisher = fields[4], fields[3]
        title = _title(fields[24], url)
        if day and title and url and URL_RE.match(url):
            rows.append({"day": day, "headline": title, "url": url, "publisher": publisher,
                         "organizations": fields[12], "all_names": fields[21],
                         "published_at": fields[1]})
    return rows


def _parse_legacy_gkg(text):
    """Parse the 2023-era 11-column GKG export (DATE ... SOURCEURLS)."""
    rows = []
    reader = csv.reader(io.StringIO(text), delimiter="\t")
    for fields in reader:
        if len(fields) < 11 or fields[0].upper() == "DATE":
            continue
        day = _date(fields[0])
        if not day:
            continue
        organizations = fields[6]
        for url in filter(None, fields[10].split(";")):
            if URL_RE.match(url):
                rows.append({"day": day, "headline": _slug_title(url), "url": url,
                             "publisher": fields[9] or "GDELT", "organizations": organizations,
                             "all_names": "", "legacy": True})
    return rows


def _read_file(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.lower().endswith((".csv", ".tsv", ".txt")):
                    with archive.open(name) as stream:
                        text = io.TextIOWrapper(stream, encoding="utf-8", errors="replace").read()
                    if "gkg" in name.lower():
                        return _parse_legacy_gkg(text) if text.startswith("DATE\tNUMARTS\t") else _parse_gkg(text)
                    return _parse_article_list(text)
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    if "gkg" in path.name.lower():
        return _parse_legacy_gkg(text) if text.startswith("DATE\tNUMARTS\t") else _parse_gkg(text)
    return _parse_article_list(text)


def import_news(path, tickers, start, end, aliases=None, cache_dir=None):
    """Import one GDELT file or a folder of files and cache normalized news."""
    root = Path(path)
    if not root.exists():
        raise ValueError("GDELT archive path does not exist: %s" % root)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in {".zip", ".csv", ".tsv", ".txt"})
    if not files:
        raise ValueError("No GDELT .zip/.csv/.tsv files found in the selected path.")
    symbols = sorted(set(tickers.upper().replace(",", " ").split()))
    if not symbols:
        raise ValueError("Enter at least one ticker.")
    start_day = _date(start)
    end_day = _date(end)
    parsed = []
    for file in files:
        parsed.extend(_read_file(file))
    rows = _normalize(parsed, symbols, start_day, end_day, aliases)
    rows.sort(key=lambda r: (r["date"], r["symbol"], r["headline"]))
    if not rows:
        raise ValueError("No matching GDELT headlines found. Add company-name aliases or select files covering the price dates.")
    folder = Path(cache_dir) if cache_dir else Path(__file__).resolve().parent / "data_cache" / "news"
    folder.mkdir(parents=True, exist_ok=True)
    key = __import__("hashlib").sha256(json.dumps([str(root.resolve()), symbols, str(start_day), str(end_day), "gdelt-v1"]).encode()).hexdigest()[:20]
    output = folder / ("gdelt-" + key + ".csv")
    write_rows(output, rows)
    return output, rows, False, ["Imported %d GDELT files." % len(files)]


def download_news(tickers, start, end, refresh=False, aliases=None, cache_dir=None, sampling="monthly"):
    """Download daily GDELT GKG archives for the requested range and import them."""
    start_day, end_day = _date(start), _date(end)
    if not start_day or not end_day or start_day >= end_day:
        raise ValueError("GDELT start/end dates are invalid.")
    root = Path(cache_dir) if cache_dir else Path(__file__).resolve().parent / "data_cache" / "gdelt"
    root.mkdir(parents=True, exist_ok=True)
    sampling = str(sampling or "monthly").lower()
    files, downloaded, missing = [], 0, 0
    sample_days = _sample_days(start_day, end_day, sampling)
    for day in sample_days:
        name = day.strftime("%Y%m%d") + ".gkg.csv.zip"
        path = root / name
        if refresh or not path.exists() or path.stat().st_size == 0:
            url = "https://data.gdeltproject.org/gkg/" + name
            temporary = path.with_suffix(".tmp")
            try:
                with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as handle:
                    handle.write(response.read())
                temporary.replace(path)
                downloaded += 1
            except (urllib.error.HTTPError, urllib.error.URLError, OSError):
                temporary.unlink(missing_ok=True)
                missing += 1
        if path.exists() and path.stat().st_size > 0:
            files.append(path)
    if not files:
        raise ValueError("GDELT did not return any archive files for the selected dates.")
    parsed = []
    for file in files:
        parsed.extend(_read_file(file))
    symbols = sorted(set(tickers.upper().replace(",", " ").split()))
    rows = _normalize(parsed, symbols, start_day, end_day, aliases)
    rows.sort(key=lambda r: (r["date"], r["symbol"], r["headline"]))
    if not rows:
        raise ValueError("GDELT archives were downloaded, but no headlines matched the selected tickers. Add company aliases if needed.")
    output = root / ("normalized-" + start_day.strftime("%Y%m%d") + "-" + end_day.strftime("%Y%m%d") + ".csv")
    write_rows(output, rows)
    notices = ["GDELT sampling: %s (%d archive date(s)); downloaded %d new archive(s), reused %d cached archive(s)." %
               (sampling, len(sample_days), downloaded, len(files) - downloaded)]
    if missing:
        notices.append("GDELT skipped %d unavailable date archive(s)." % missing)
    return output, rows, downloaded == 0, notices


def _sample_days(start_day, end_day, sampling):
    sampling = str(sampling or "monthly").lower()
    if sampling not in {"daily", "weekly", "monthly"}:
        raise ValueError("GDELT sampling must be daily, weekly, or monthly.")
    if sampling == "daily":
        return [start_day + timedelta(days=i) for i in range((end_day - start_day).days)]
    if sampling == "weekly":
        return [start_day + timedelta(days=i) for i in range(0, (end_day - start_day).days, 7)]
    days = [start_day]
    cursor = (start_day.replace(day=1) + timedelta(days=32)).replace(day=1)
    while cursor < end_day:
        days.append(cursor)
        cursor = (cursor.replace(day=1) + timedelta(days=32)).replace(day=1)
    return sorted(set(day for day in days if start_day <= day < end_day))


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "symbol", "headline", "published_at", "publisher", "url"])
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)
