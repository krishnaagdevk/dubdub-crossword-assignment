"""One day of news from the Guardian Open Platform, cached to disk for reproducibility."""
import json
import os
import re
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

SECTIONS = {
    "sports": "sport|football",
    "entertainment": "film|music|culture|tv-and-radio",
    "current_affairs": "politics|business|technology|world",
}
PER_TOPIC = 10
# Not news of the day, or no fun in a puzzle.
SKIP = re.compile(r"\| letters?$|\bletters?:|quiz|briefing|obituary|corrections and|crossword|horoscope", re.I)
# What a "full article" means here. Creator and player see exactly the same text.
BODY_CHARS = 3000


def fetch_day(date, cache_dir="data/news"):
    cache = Path(cache_dir) / f"{date}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    key = os.getenv("GUARDIAN_API_KEY")
    if not key:
        raise SystemExit("Set GUARDIAN_API_KEY in .env (free: https://open-platform.theguardian.com/access/)")
    articles = []
    for topic, section in SECTIONS.items():
        response = httpx.get("https://content.guardianapis.com/search", timeout=30, params={
            "api-key": key,
            "section": section, "from-date": date, "to-date": date, "type": "article",
            "show-fields": "bodyText", "show-tags": "tone", "page-size": 50, "order-by": "relevance"})
        if response.status_code != 200:  # not raise_for_status: its message contains the key
            raise SystemExit(f"Guardian API returned {response.status_code} for {date}. Check GUARDIAN_API_KEY.")
        found = [r for r in response.json()["response"]["results"]
                 if r["webPublicationDate"][:10] == date
                 and len(r.get("fields", {}).get("bodyText", "")) > 400
                 and not SKIP.search(r["webTitle"])]
        # News reports first; features and comment only fill the gaps on quiet days.
        found.sort(key=lambda r: all(t["id"] != "tone/news" for t in r.get("tags", [])))
        if not found:
            raise SystemExit(f"No {topic} news for {date}. Pick another date.")
        articles += [{"topic": topic, "title": r["webTitle"].split(" | ")[0], "url": r["webUrl"],
                      "published_date": date, "body": r["fields"]["bodyText"][:BODY_CHARS]}
                     for r in found[:PER_TOPIC]]
        time.sleep(1.1)  # free keys allow about one call a second
    for i, article in enumerate(articles):
        article["id"] = i
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(articles, ensure_ascii=False, indent=1), encoding="utf-8")
    return articles
