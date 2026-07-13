# Kamernet Maastricht room monitor

Checks [this Kamernet search](https://kamernet.nl/en/for-rent/properties-maastricht?radius=5&minSize=2&maxRent=33)
every 15 minutes via GitHub Actions. When a new room listing appears, it emails
you the link plus the message ready to copy/paste - it never contacts landlords
automatically, you always send the message yourself.

## One-time setup

1. **Create a Gmail App Password** (needed because Gmail blocks plain-password
   SMTP login): go to <https://myaccount.google.com/apppasswords> (requires
   2-Step Verification enabled on the account), create an app password for
   "Mail", and copy the 16-character code.

2. **Add repository secrets**: in the GitHub repo, go to
   `Settings -> Secrets and variables -> Actions -> New repository secret`
   and add:
   - `GMAIL_ADDRESS` - the Gmail address the bot sends *from* (can be the same
     account you just created the app password for).
   - `GMAIL_APP_PASSWORD` - the app password from step 1.
   - `NOTIFY_EMAIL` - the address that should *receive* the alerts.

3. **Enable Actions** on the repo if not already enabled, and make sure
   scheduled workflows aren't disabled (GitHub auto-disables scheduled
   workflows after 60 days with no repository activity - a push or manual
   run re-enables them).

4. Trigger a first run manually: `Actions -> Kamernet Room Monitor -> Run workflow`.
   The first run only records existing listings as a baseline and does not
   send an email - subsequent runs email you only about listings that weren't
   seen before.

## If it stops finding listings

Kamernet may change its page structure or have anti-bot protection that blocks
automated browsers. When the script parses 0 listings, it uploads
`debug_page.html` and `debug_screenshot.png` as a workflow run artifact (see
the run's summary page) so you can see what the page actually returned and
adjust `LISTING_HREF_RE` in `monitor.py` accordingly. If the page is fully
blocked (e.g. a CAPTCHA/challenge page in the screenshot), a headless browser
alone won't be enough and a paid anti-bot-bypass scraping service would be the
next step.

Also note: if the run fails outright (exception), the script best-effort
emails a failure alert, and GitHub itself emails the repo owner about failed
scheduled workflow runs by default.
