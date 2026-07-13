# Kamernet Maastricht room monitor

Checks [this Kamernet search](https://kamernet.nl/en/for-rent/properties-maastricht?radius=5&minSize=2&maxRent=33)
every 15 minutes via GitHub Actions. When a new room listing appears, it logs
into your Kamernet account and tries to send the message in
`message_template.txt` through the listing's contact form. Whatever happens
(sent, or the automation couldn't do it), you always get an email summary -
so failures never happen silently, and any listing it couldn't message
automatically comes with the ready-to-paste message as a fallback.

## Risk you're accepting by using auto-send

- Automated login/contact-form submission likely goes against Kamernet's
  terms of service. If their anti-bot systems flag it, your account could be
  rate-limited, challenged (CAPTCHA), or suspended.
- The login and "send message" steps were written without being able to load
  the real site from the dev environment (network policy blocked it), so the
  selectors are best-effort. They're designed to fail safely (report
  "couldn't send" + email you the fallback) rather than guess, but you should
  check the first few runs closely.
- A cap of 5 auto-sent messages per run is built in, in case many new
  listings appear in the same 15-minute window.

If you'd rather not carry this risk, drop the `KAMERNET_EMAIL` /
`KAMERNET_PASSWORD` secrets below - the script automatically falls back to
notify-only mode when they're not set.

## One-time setup

1. **Create a Gmail App Password** (needed because Gmail blocks plain-password
   SMTP login): go to <https://myaccount.google.com/apppasswords> (requires
   2-Step Verification enabled on the account), create an app password for
   "Mail", and copy the 16-character code.

2. **Add repository secrets**: in the GitHub repo, go to
   `Settings -> Secrets and variables -> Actions -> New repository secret`
   and add:
   - `GMAIL_ADDRESS` - the Gmail address the bot sends *from*.
   - `GMAIL_APP_PASSWORD` - the app password from step 1.
   - `NOTIFY_EMAIL` - the address that should *receive* the summary emails.
   - `KAMERNET_EMAIL` - your Kamernet account email.
   - `KAMERNET_PASSWORD` - your Kamernet account password.

   Secrets are encrypted by GitHub and are never visible in the repo, logs,
   or to anyone browsing the (public) repository.

3. **Enable Actions** on the repo if not already enabled, and make sure
   scheduled workflows aren't disabled (GitHub auto-disables scheduled
   workflows after 60 days with no repository activity - a push or manual
   run re-enables them).

4. Trigger a first run manually: `Actions -> Kamernet Room Monitor -> Run workflow`.
   The first run only records existing listings as a baseline and does not
   message anyone - subsequent runs only act on listings that weren't seen
   before.

## Debugging

Whenever a step doesn't find what it expects (0 listings parsed, login form
not found, contact button missing, etc.) the workflow uploads
`debug_page.html` and `debug_screenshot.png` as a run artifact (see the run's
summary page). Use those to see what the page actually looked like and fix
the relevant selector/regex in `monitor.py` (`LISTING_HREF_RE`,
`LOGIN_LINK_RE`, `CONTACT_BUTTON_RE`, `SUBMIT_BUTTON_RE`).

If a run fails outright (exception), the script best-effort emails a failure
alert, and GitHub itself emails the repo owner about failed scheduled
workflow runs by default.
