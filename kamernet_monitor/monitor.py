"""
Kamernet room monitor for Maastricht.

Checks the Kamernet search results page for new room listings. For each new
listing it logs into the configured Kamernet account and tries to send the
message in message_template.txt through the listing's contact form. Whatever
happens (sent / failed / skipped), it always emails a summary to NOTIFY_EMAIL
so there is a human-readable audit trail and a copy/paste fallback for any
listing the automation couldn't handle.

State (which listings have already been seen) is kept in seen_listings.json,
which this script rewrites on every run. The GitHub Actions workflow commits
that file back to the repo so state survives between runs.

The login/contact-form selectors were written without being able to load the
real site from the dev environment (network policy blocked it), so they are
best-effort heuristics. When a step can't find what it expects, it captures
debug_page.html / debug_screenshot.png (uploaded as a workflow artifact) and
reports the listing as failed rather than guessing - check those artifacts to
fix selectors if auto-send keeps failing.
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
HOME_URL = "https://kamernet.nl/en"

MAX_MESSAGES_PER_RUN = 5  # safety cap in case many new listings appear at once

HERE = Path(__file__).parent
STATE_FILE = HERE / "seen_listings.json"
MESSAGE_FILE = HERE / "message_template.txt"
DEBUG_HTML_FILE = HERE / "debug_page.html"
DEBUG_SCREENSHOT_FILE = HERE / "debug_screenshot.png"

# Matches listing detail pages like /en/for-rent/room-maastricht-somestreet,
# but not the search results page itself (/en/for-rent/properties-maastricht).
LISTING_HREF_RE = re.compile(r"/en/for-rent/(?!properties-)[^/?#]+/?$")

LOGIN_LINK_RE = re.compile(r"log\s*in", re.I)
COOKIE_ACCEPT_RE = re.compile(r"accept|akkoord|accepteren", re.I)
CONTACT_BUTTON_RE = re.compile(r"contact|message|react|send a message|reageren", re.I)
SUBMIT_BUTTON_RE = re.compile(r"^(send|submit|verstuur|verzenden)$", re.I)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def load_seen() -> set[str]:
    if STATE_FILE.exists():
        return set(json.loads(STATE_FILE.read_text()))
    return set()


def save_seen(seen: set[str]) -> None:
    STATE_FILE.write_text(json.dumps(sorted(seen), indent=2) + "\n")


def save_debug(page) -> None:
    try:
        DEBUG_HTML_FILE.write_text(page.content())
        page.screenshot(path=str(DEBUG_SCREENSHOT_FILE), full_page=True)
    except Exception as e:
        print(f"Could not save debug artifacts: {e}", file=sys.stderr)


def dismiss_cookie_banner(page) -> None:
    try:
        btn = page.get_by_text(COOKIE_ACCEPT_RE)
        if btn.count() > 0:
            btn.first.click(timeout=3000)
            page.wait_for_timeout(500)
    except Exception:
        pass  # banner not present or already dismissed - not fatal


def fetch_listings(page) -> dict[str, str]:
    """Returns {listing_url: title_text} for every listing found on the search page."""
    page.goto(SEARCH_URL, wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(3000)  # let client-side rendering settle
    dismiss_cookie_banner(page)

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
        save_debug(page)

    return listings


def kamernet_login(page) -> bool:
    email = os.environ.get("KAMERNET_EMAIL")
    password = os.environ.get("KAMERNET_PASSWORD")
    if not email or not password:
        print("KAMERNET_EMAIL/KAMERNET_PASSWORD not set, skipping auto-send.")
        return False

    try:
        page.goto(HOME_URL, wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(1500)
        dismiss_cookie_banner(page)

        login_link = page.get_by_text(LOGIN_LINK_RE)
        if login_link.count() == 0:
            print("Could not find a 'Log in' link on the homepage.")
            save_debug(page)
            return False
        login_link.first.click(timeout=10000)
        page.wait_for_timeout(2000)
        dismiss_cookie_banner(page)

        email_field = page.locator("input[type='email'], input[name*='email' i]")
        password_field = page.locator("input[type='password']")
        if email_field.count() == 0 or password_field.count() == 0:
            print("Login form fields not found.")
            save_debug(page)
            return False

        email_field.first.fill(email, timeout=10000)
        password_field.first.fill(password, timeout=10000)

        submit = page.locator("button[type='submit']")
        if submit.count() == 0:
            print("Login submit button not found.")
            save_debug(page)
            return False
        submit.first.click(timeout=10000)
        page.wait_for_timeout(4000)

        if page.locator("input[type='password']").count() > 0:
            print("Still seeing a password field after submit - login likely failed.")
            save_debug(page)
            return False

        return True
    except Exception as e:
        print(f"Login raised an exception: {e}", file=sys.stderr)
        save_debug(page)
        return False


def send_message_to_listing(page, url: str, message_text: str) -> str:
    """Returns one of: sent, no_contact_button, no_message_box, no_submit_button, error."""
    try:
        page.goto(url, wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(2000)
        dismiss_cookie_banner(page)

        contact_btn = page.get_by_role("button", name=CONTACT_BUTTON_RE)
        if contact_btn.count() == 0:
            contact_btn = page.get_by_text(CONTACT_BUTTON_RE)
        if contact_btn.count() == 0:
            save_debug(page)
            return "no_contact_button"
        contact_btn.first.click(timeout=10000)
        page.wait_for_timeout(2000)

        textarea = page.locator("textarea")
        if textarea.count() == 0:
            save_debug(page)
            return "no_message_box"
        textarea.first.fill(message_text)

        submit_btn = page.get_by_role("button", name=SUBMIT_BUTTON_RE)
        if submit_btn.count() == 0:
            submit_btn = page.locator("button[type='submit']")
        if submit_btn.count() == 0:
            save_debug(page)
            return "no_submit_button"
        submit_btn.first.click(timeout=10000)
        page.wait_for_timeout(3000)

        return "sent"
    except Exception as e:
        print(f"Failed to message {url}: {e}", file=sys.stderr)
        save_debug(page)
        return "error"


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


STATUS_LABELS = {
    "sent": "message sent automatically",
    "no_contact_button": "could not find the contact/message button",
    "no_message_box": "found contact button but no message box appeared",
    "no_submit_button": "filled the message but could not find a send button",
    "error": "an unexpected error occurred",
    "login_failed": "could not log into Kamernet",
    "skipped_cap": "skipped - per-run message cap reached",
}


def notify_summary(listing_titles: dict[str, str], statuses: dict[str, str]) -> None:
    message_text = MESSAGE_FILE.read_text()
    sent = [u for u, s in statuses.items() if s == "sent"]
    failed = [u for u, s in statuses.items() if s != "sent"]

    lines = [
        f"Found {len(statuses)} new room listing(s) on Kamernet (Maastricht).",
        f"Sent automatically: {len(sent)}. Needs your attention: {len(failed)}.",
        "",
    ]

    if sent:
        lines.append("Sent automatically:")
        for u in sent:
            lines.append(f"- {listing_titles.get(u, u)}")
            lines.append(f"  {u}")
        lines.append("")

    if failed:
        lines.append("Could NOT be sent automatically - please send manually:")
        for u in failed:
            lines.append(f"- {listing_titles.get(u, u)} ({STATUS_LABELS.get(statuses[u], statuses[u])})")
            lines.append(f"  {u}")
        lines.append("")
        lines.append("---")
        lines.append("Message to paste manually:")
        lines.append("")
        lines.append(message_text)

    subject = f"Kamernet: {len(sent)}/{len(statuses)} new room message(s) sent"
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
    message_text = MESSAGE_FILE.read_text()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=USER_AGENT,
            locale="en-US",
            viewport={"width": 1366, "height": 900},
        )
        page = context.new_page()

        try:
            listings = fetch_listings(page)
        except Exception as e:
            print(f"ERROR fetching listings: {e}", file=sys.stderr)
            notify_error(e)
            browser.close()
            sys.exit(1)

        if not listings:
            print(
                "WARNING: 0 listings parsed. Either there are genuinely no results for "
                "these filters, or the page structure/anti-bot protection blocked "
                "scraping. Debug artifacts were saved for inspection."
            )

        if first_run:
            print(f"First run: recording {len(listings)} existing listing(s) as baseline, no messages sent.")
        else:
            new_listings = {url: title for url, title in listings.items() if url not in seen}
            if new_listings:
                print(f"Found {len(new_listings)} new listing(s).")
                logged_in = kamernet_login(page)

                statuses: dict[str, str] = {}
                for i, url in enumerate(new_listings):
                    if not logged_in:
                        statuses[url] = "login_failed"
                    elif i >= MAX_MESSAGES_PER_RUN:
                        statuses[url] = "skipped_cap"
                    else:
                        statuses[url] = send_message_to_listing(page, url, message_text)

                notify_summary(new_listings, statuses)
            else:
                print("No new listings since last check.")

        seen.update(listings.keys())
        save_seen(seen)
        browser.close()


if __name__ == "__main__":
    main()
