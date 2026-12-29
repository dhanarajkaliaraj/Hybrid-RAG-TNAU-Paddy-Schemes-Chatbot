import os
import re
from urllib.parse import urljoin, urlparse
import requests
from bs4 import BeautifulSoup
import html2text

BASE_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Index.html"
ALLOWED_PREFIX = "https://agritech.tnau.ac.in/expert_system/paddy/"
OUTPUT_FILE = "tnau_paddy_schemes.md"

def get_converter():
    h = html2text.HTML2Text()
    h.ignore_links = False
    h.ignore_images = True
    h.body_width = 0  # Prevent awkward line wrapping in Markdown tables
    h.bypass_tables = False
    return h

def clean_html(soup):
    # Remove scripts, styles, headers, footers, and empty elements
    for tag in soup(["script", "style", "noscript", "iframe", "header", "footer", "nav"]):
        tag.decompose()
    return soup

def scrape_tnau(start_url, max_pages=15):
    visited = set()
    # Explicitly seed Schemes.html so it is guaranteed to be scraped
    to_visit = [
        start_url,
        "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
    ]
    converter = get_converter()
    collected_markdown = []

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        visited.add(url)

        try:
            print(f"Scraping: {url}")
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            # Ensure proper encoding
            response.encoding = response.apparent_encoding
        except Exception as e:
            print(f"  [!] Failed to fetch {url}: {e}")
            continue

        soup = BeautifulSoup(response.text, "html.parser")
        title = soup.title.string.strip() if soup.title and soup.title.string else os.path.basename(url)

        # Discover sub-page links within the paddy expert system directory
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"].strip()
            if href.startswith("#") or href.lower().startswith("mailto:") or href.lower().startswith("javascript:"):
                continue
            full_url = urljoin(url, href)
            parsed = urlparse(full_url)
            clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

            if (
                clean_url.startswith(ALLOWED_PREFIX)
                and clean_url.lower().endswith((".html", ".htm"))
                and clean_url not in visited
                and clean_url not in to_visit
            ):
                # Prioritize scheme/service/subsidy-related pages first
                if any(k in clean_url.lower() for k in ["scheme", "subsidy", "policy", "crop", "sri", "seed"]):
                    to_visit.insert(0, clean_url)
                else:
                    to_visit.append(clean_url)

        # Clean and convert to Markdown
        cleaned_soup = clean_html(soup)
        body = cleaned_soup.body if cleaned_soup.body else cleaned_soup
        md_text = converter.handle(str(body))

        # Collapse excessive blank lines
        md_text = re.sub(r"\n{3,}", "\n\n", md_text).strip()

        if md_text:
            section = f"# {title}\n\n**Source URL:** {url}\n\n{md_text}\n\n---\n\n"
            collected_markdown.append(section)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("".join(collected_markdown))

    print(f"\nDone! Scraped {len(visited)} pages and saved cleaned output to '{OUTPUT_FILE}'.")

if __name__ == "__main__":
    scrape_tnau(BASE_URL)