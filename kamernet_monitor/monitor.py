"""
Kamernet room monitor for Maastricht.

Checks the Kamernet search results page for new room listings and, when new
ones appear, emails a notification (link + ready-to-send message) to the
configured recipient. It never contacts landlords automatically - a human
always sends the message.

State (which listings have already been seen) is kept in seen_listings.json,
which this script rewrites on every run. The GitHub Actions workflow commits
that file back to the repo so state survives between runs.

If the search page's HTML structure ever changes, LISTING_HREF_RE below is
the first thing to check/adjust - use the debug_page.html / debug_screenshot.png
artifacts uploaded by the workflow to see what the page actually looked like.
"""

import json
import os
import re
import smtplib
import ssl
import sys
from email.mime.text import MIMEText
from pathlib import Path

from playwright.sync_api import sync_playwright

SEARCH_URL = "https://kamernet.nl/en/for-rent/properties-maastricht?radius=5&minSize=2&maxRent=33"

HERE = Path(__file__).parent
STATE_FILE = HERE / "seen_listings.json"
MESSAGE_FILE = HERE / "message_template.txt"
DEBUG_HTML_FILE = HERE / "debug_page.html"
DEBUG_SCREENSHOT_FILE = HERE / "debug_screenshot.png"

# Matches listing detail pages like /en/for-rent/room-maastricht-somestreet,
# but not the search results page itself (/en/for-rent/properties-maastricht).
LISTING_HREF_RE = re.compile(r"/en/for-rent/(?!properties-)[^/?#]+/?$")


def load_seen() -> set[str]:
    if STATE_FILE.exists():
        return set(json.loads(STATE_FILE.read_text()))
    return set()


def save_seen(seen: set[str]) -> None:
    STATE_FILE.write_text(json.dumps(sorted(seen), indent=2) + "\n")


def fetch_listings() -> dict[str, str]:
    """Returns {listing_url: title_text} for every listing found on the search page."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="en-US",
            viewport={"width": 1366, "height": 900},
        )
        page = context.new_page()
        try:
            page.goto(SEARCH_URL, wait_until="networkidle", timeout=60000)
            page.wait_for_timeout(3000)  # let client-side rendering settle

            anchors = page.eval_on_selector_all(
                "a[href*='/en/for-rent/']",
                "els => els.map(e => ({href: e.href, text: e.innerText}))",
            )

            listings: dict[str, str] = {}
            for a in anchors:
                href = a["href"]
                if LISTING_HREF_RE.search(href):
                    title = " ".join(a["text"].split()) or href
                    listings[href] = title

            if not listings:
                DEBUG_HTML_FILE.write_text(page.content())
                page.screenshot(path=str(DEBUG_SCREENSHOT_FILE), full_page=True)

            return listings
        finally:
            browser.close()


def send_email(subject: str, body: str) -> None:
    gmail_user = os.environ["GMAIL_ADDRESS"]
    gmail_pass = os.environ["GMAIL_APP_PASSWORD"]
    to_addr = os.environ["NOTIFY_EMAIL"]

    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = gmail_user
    msg["To"] = to_addr

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
        server.login(gmail_user, gmail_pass)
        server.sendmail(gmail_user, [to_addr], msg.as_string())


def notify_new_listings(new_listings: dict[str, str]) -> None:
    message_text = MESSAGE_FILE.read_text()

    lines = [
        f"Found {len(new_listings)} new room listing(s) on Kamernet (Maastricht):",
        "",
    ]
    for url, title in new_listings.items():
        lines.append(f"- {title}")
        lines.append(f"  {url}")
        lines.append("")

    lines.append("---")
    lines.append("Message to send (copy/paste on each listing's contact page):")
    lines.append("")
    lines.append(message_text)

    subject = f"Kamernet: {len(new_listings)} new room(s) in Maastricht"
    send_email(subject, "\n".join(lines))


def notify_error(error: Exception) -> None:
    try:
        send_email(
            "Kamernet monitor: check failed",
            f"The Kamernet monitor run failed with an error:\n\n{error}\n\n"
            "Check the GitHub Actions run logs/artifacts for details.",
        )
    except Exception as email_err:  # best-effort only
        print(f"Could not send failure alert email either: {email_err}", file=sys.stderr)


def main() -> None:
    first_run = not STATE_FILE.exists() or not STATE_FILE.read_text().strip()
    seen = load_seen()

    try:
        listings = fetch_listings()
    except Exception as e:
        print(f"ERROR fetching listings: {e}", file=sys.stderr)
        notify_error(e)
        sys.exit(1)

    if not listings:
        print(
            "WARNING: 0 listings parsed. Either there are genuinely no results for "
            "these filters, or the page structure/anti-bot protection blocked "
            "scraping. Debug artifacts were saved for inspection."
        )

    if first_run:
        print(f"First run: recording {len(listings)} existing listing(s) as baseline, no email sent.")
    else:
        new_listings = {url: title for url, title in listings.items() if url not in seen}
        if new_listings:
            print(f"Found {len(new_listings)} new listing(s), sending email...")
            notify_new_listings(new_listings)
        else:
            print("No new listings since last check.")

    seen.update(listings.keys())
    save_seen(seen)


if __name__ == "__main__":
    main()
