"""Claim bookkeeping: each notebook writes measured values; this module records the
pre-registered statements and evaluates them from reports/ JSON."""
from __future__ import annotations

import json
from pathlib import Path

from . import config as C

CLAIMS = {
    "C1": "No observer exceeds the certificate ceiling at any prefix beyond the simultaneous interval",
    "C2": "Bookings alone leak the focal tier on matched calendars; text adds to it",
    "C3": "FlipBook closes at least half of the gap between feasibility-only and full disclosure",
    "C4": "A stored card holds the ceiling where a fresh card lets accuracy climb",
    "C5": "Side information raises the undefended observer and stays within the certificate",
    "C6": "Offer noise after the decision changes nothing on the booking channel",
}


def write_report(name: str, payload: dict) -> Path:
    path = C.REPORTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, default=float))
    return path


def read_report(name: str) -> dict:
    return json.loads((C.REPORTS_DIR / f"{name}.json").read_text())
