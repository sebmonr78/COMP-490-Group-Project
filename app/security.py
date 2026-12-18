"""Web security: response headers, the same-site check, and the security log.

Module      : security.py   (Design: Server Security)
Date        : 2026-12-05
Programmer  : Sebastian

DESCRIPTION
    Three things every request goes through (main.py adds them as one
    middleware), and the log the login code writes to.

    1. Security headers on every response (HEADERS):
         Content-Security-Policy  pages may only load scripts, styles,
                                  pictures and connections from this server;
                                  no page may be framed by another site
         X-Content-Type-Options   the browser trusts our Content-Type, so an
                                  uploaded or odd file can't be run as script
         X-Frame-Options          older browsers: no framing by other sites
         Referrer-Policy          links to other sites don't carry our URLs
                                  (a reset link has its token in it)
         Permissions-Policy       no camera, microphone or location, ever
       and Cache-Control: no-store on /api/ answers, so a shared computer's
       browser cache never keeps someone's scans or account details.

    2. The same-site check (same_site()): a request that changes something
       (POST, PUT, PATCH, DELETE) must come from one of our own pages. The
       browser says where a request comes from (Origin, or Referer); if that
       is another site, it is refused with 403. This stops cross-site request
       forgery: another page making your logged-in browser log you out, stop
       your run, or start one. The session cookie's SameSite=Lax already
       blocks most of it; this closes the rest (and covers older browsers).
       A request that names no origin at all (curl, the tests) is let through:
       it can't be riding on a victim's browser cookie.

    3. The security log (log_event()): logins, failed logins, lockouts,
       registrations, password resets and refused requests, one line each,
       to app/logs/security.log (DELTA_SECURITY_LOG to put it elsewhere),
       kept to 5 files of 1 MB. Passwords, tokens and cookies are never
       written to it.

IMPORTANT FUNCTIONS
    same_site(request) -> bool
        In : the request. Out: False only if the browser says it came from
             another site.
    log_event(event, request=None, **details)
        In : a short event name ("login_failed"), the request (for the
             address), and details (email=..., reason=...).
        Out: nothing; one line in the log.

ALGORITHMS
    Origin checking instead of CSRF tokens: the pages here send JSON with
    fetch(), and every browser in use sends Origin on those, so comparing it
    with Host needs no token plumbing in every form. OWASP lists it as a
    complete defence for this kind of app.
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.parse import urlsplit

CHANGES_SOMETHING = {"POST", "PUT", "PATCH", "DELETE"}

HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; "
        # The pages keep their scripts and styles inline (one file each)
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "font-src 'self' data:; "
        # The simulation window's WebSocket comes back to this same server
        "connect-src 'self' ws: wss:; "
        "frame-src 'self'; "
        "frame-ancestors 'self'; "
        "base-uri 'self'; "
        "form-action 'self'; "
        "object-src 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


def same_site(request):
    """False if the browser says this request came from another site (see the top)."""
    if request.method not in CHANGES_SOMETHING:
        return True
    source = request.headers.get("origin") or request.headers.get("referer")
    if not source or source == "null":
        return source != "null"          # "null": a sandboxed or file:// page
    return urlsplit(source).netloc.lower() == (request.headers.get("host") or "").lower()


def _logger():
    log = logging.getLogger("delta.security")
    if not log.handlers:
        path = Path(os.environ.get("DELTA_SECURITY_LOG",
                                   Path(__file__).resolve().parent / "logs" / "security.log"))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=4, encoding="utf-8")
        except OSError:
            handler = logging.StreamHandler()    # can't write the file: the terminal still shows it
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


def log_event(event, request=None, **details):
    """Writes one line to the security log: the event, where from, and details.

    Never pass passwords, tokens or cookies in `details`.
    """
    address = request.client.host if request is not None and request.client else "-"
    parts = [f"event={event}", f"ip={address}"]
    for key, value in details.items():
        text = str(value).replace("\n", " ").replace(" ", "_")[:200]   # one line, one field each
        parts.append(f"{key}={text}")
    _logger().info(" ".join(parts))
