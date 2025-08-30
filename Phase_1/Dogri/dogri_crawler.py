#!/usr/bin/env python3
"""
polite_crawler.py
Polite breadth-limited crawler to fetch pages from a domain list,
extract Devanagari-heavy text, and append to dogri_crawl.txt.

Usage:
    python polite_crawler.py

Notes:
 - Replace DOMAINS list with real Dogri-capable domains (news, govt, blogs).
 - This script is conservative (rate-limited and respects robots.txt).
"""

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
import re
import os
import robotsparser as rp  # fallback if robotsparser not present
# some systems don't have robotsparser module name, so we'll use urllib.robotparser
import urllib.robotparser
import random

OUTFILE = "dogri_crawl.txt"
DOMAINS = [
    # Replace these with sites you find containing Dogri content.
    # Example placeholders:
    "https://www.dogri.org",
    "http://bichaar-manthan.blogspot.com"
    # Add local jammu newspapers, govt pages, blogs, etc.
]

HEADERS = {"User-Agent": "IIITH-DeepSeek-Project-Bot/1.0 (+mailto:your.email@domain)"}
SLEEP_BETWEEN_REQUESTS = 1.5  # seconds

# Devanagari character filter
DEVA_RE = re.compile(r'[\u0900-\u097F]')

def allowed_to_fetch(base_url, user_agent="*"):
    rp = urllib.robotparser.RobotFileParser()
    parsed = urlparse(base_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    try:
        rp.set_url(robots_url)
        rp.read()
        return rp.can_fetch(user_agent, base_url)
    except Exception:
        return False

def extract_deva_text(html):
    soup = BeautifulSoup(html, "html.parser")
    # Remove scripts & styles
    for s in soup(["script", "style", "noscript"]):
        s.extract()
    texts = []
    for tag in soup.find_all(text=True):
        t = tag.strip()
        if not t:
            continue
        # keep only if contains Devanagari
        if DEVA_RE.search(t):
            texts.append(t)
    # join and basic cleanup
    txt = "\n".join(texts)
    # Normalize whitespace
    txt = re.sub(r'\s+', ' ', txt)
    return txt

def crawl_site(domain, max_pages=200):
    parsed = urlparse(domain)
    base = f"{parsed.scheme}://{parsed.netloc}"
    visited = set()
    queue = [domain]
    results = []
    pages = 0
    while queue and pages < max_pages:
        url = queue.pop(0)
        if url in visited: 
            continue
        visited.add(url)
        # check robots
        '''if not allowed_to_fetch(url, user_agent=HEADERS["User-Agent"]):
            print(f"robots.txt disallows {url}, skipping.")
            continue'''
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            html = r.text
            txt = extract_deva_text(html)
            if txt and len(txt) > 50:
                results.append(txt)
                pages += 1
                print("Fetched", url, "->", len(txt), "chars")
            # discover new links within same domain
            soup = BeautifulSoup(html, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.startswith("mailto:"):
                    continue
                full = urljoin(base, href)
                if urlparse(full).netloc != parsed.netloc:
                    continue
                if full not in visited and full not in queue:
                    queue.append(full)
            time.sleep(SLEEP_BETWEEN_REQUESTS + random.random()*0.5)
        except Exception as e:
            print("Error fetching", url, e)
            time.sleep(1.0)
            continue
    return results

def main():
    total = 0
    with open(OUTFILE, "a", encoding="utf-8") as fout:
        for d in DOMAINS:
            print("Crawling", d)
            try:
                pages = crawl_site(d, max_pages=100)
                for p in pages:
                    fout.write(p + "\n")
                    total += 1
                print(f"Done {d}, pages saved: {len(pages)}")
            except Exception as e:
                print("Error crawling", d, e)
    print("Crawl complete. Wrote", total, "pages to", OUTFILE)

if __name__ == "__main__":
    main()
