#!/usr/bin/env python3
"""Build the scheduled FOMC and CPI calendar from primary public pages.

FOMC statement dates come from the Federal Reserve's historical meeting
pages and the current FOMC calendar. Only headings that are scheduled
meetings are kept. Conference calls, unscheduled meetings, notation votes,
and cancelled meetings are dropped, because those dates were not on the
advance calendar.

CPI dates come from Bureau of Labor Statistics news-release archive
filenames captured by the Wayback CDX index (the filename is the release
date) plus release dates on the BLS CPI schedule page that are not in that
archive yet. The schedule page used here is the Wayback snapshot of
https://www.bls.gov/schedule/news_release/cpi.htm taken 2026-11-27.

The script does not invent a date. A year with no captured CPI release is
left empty and recorded in ``coverage``.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "macro_calendar.json"
FOMC_CURRENT = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FOMC_YEAR = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
CPI_CDX = (
    "https://web.archive.org/cdx/search/cdx?url=www.bls.gov/news.release/archives/cpi_"
    "&matchType=prefix&output=json&fl=original&filter=statuscode:200&collapse=urlkey&limit=20000"
)
CPI_SCHEDULE_SNAPSHOT = (
    "https://web.archive.org/web/20261127225133id_/https://www.bls.gov/schedule/news_release/cpi.htm"
)
USER_AGENT = "quantforge-research"

MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
MONTH_ABBR = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def _get(url: str, timeout: int = 60) -> str:
    cache = Path("/tmp/macrocal/http")
    cache.mkdir(parents=True, exist_ok=True)
    key = re.sub(r"[^A-Za-z0-9._-]+", "_", url)[-180:]
    path = cache / key
    if path.exists() and path.stat().st_size > 0:
        return path.read_text(errors="replace")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", errors="replace")
    except Exception:
        fallbacks = []
        if "cpi.htm" in url:
            fallbacks.append(Path("/tmp/macrocal/cpi_sched/20261127.html"))
        if "web.archive.org/cdx" in url:
            fallbacks.append(Path("/tmp/macrocal/cpi_urls.json"))
        for fallback in fallbacks:
            if fallback.exists() and fallback.stat().st_size > 0:
                return fallback.read_text(errors="replace")
        raise
    path.write_text(text)
    return text


def _iso(year: int, month: int, day: int) -> str:
    if not (1 <= month <= 12 and 1 <= day <= 31 and 1990 <= year <= 2035):
        raise ValueError(f"bad date {year}-{month}-{day}")
    return f"{year:04d}-{month:02d}-{day:02d}"


def _scheduled_heading(heading: str) -> str | None:
    """Last day of a scheduled meeting, as YYYY-MM-DD, or None."""
    clean = re.sub(r"\s+", " ", heading).strip()
    lower = clean.lower()
    if "meeting" not in lower:
        return None
    if any(word in lower for word in ("unscheduled", "cancelled", "canceled", "notation", "conference call")):
        return None
    month_names = "|".join(sorted(MONTHS, key=len, reverse=True))
    match = re.match(
        rf"({month_names})(?:\s*/\s*({month_names}))?\s+(\d{{1,2}})"
        rf"(?:\s*[-–]\s*(?:({month_names})\s+)?(\d{{1,2}}))?"
        rf"\*?\s+Meeting\s*-\s*(\d{{4}})",
        clean,
        flags=re.I,
    )
    if not match:
        raise ValueError(f"unparsed scheduled FOMC heading: {clean}")
    start_month = MONTHS[match.group(1).lower()]
    slash_month = MONTHS[match.group(2).lower()] if match.group(2) else None
    range_month = MONTHS[match.group(4).lower()] if match.group(4) else None
    end_day = int(match.group(5) or match.group(3))
    end_month = range_month or slash_month or start_month
    year = int(match.group(6))
    # A December-January meeting labeled with the start year ends in January of the next year.
    if end_month < start_month:
        year += 1
    return _iso(year, end_month, end_day)


def _fomc_historical(year: int) -> list[str]:
    text = _get(FOMC_YEAR.format(year=year))
    parts = re.split(r"<h5[^>]*>", text)[1:]
    found = []
    for part in parts:
        raw = part.split("</h5>", 1)[0]
        body = part.split("</h5>", 1)[-1][:2500]
        clean = re.sub(r"<[^>]+>", "", raw)
        date = _scheduled_heading(clean)
        if date is None:
            continue
        has_statement = re.search(r"statement", body, flags=re.I) is not None
        found.append((date, has_statement))
    # A heading with no public statement whose next calendar day is also a
    # scheduled meeting is the first day of a split two-day meeting. The
    # statement is on the second day. September 15-16, 2003 is that case.
    kept = []
    dates = {date for date, _flag in found}
    for date, has_statement in found:
        nxt = _next_day(date)
        if (not has_statement) and nxt in dates:
            continue
        kept.append(date)
    return kept


def _next_day(iso: str) -> str:
    import datetime as _dt
    return (_dt.date.fromisoformat(iso) + _dt.timedelta(days=1)).isoformat()


def _meeting_day(year: int, month_text: str, day_text: str) -> str:
    names = [piece.strip().lower() for piece in month_text.split("/") if piece.strip()]
    if not names or any(name not in MONTHS for name in names):
        raise ValueError(f"bad FOMC month {month_text!r}")
    start_month = MONTHS[names[0]]
    end_month = MONTHS[names[-1]]
    days = [int(piece) for piece in re.findall(r"\d{1,2}", day_text)]
    if not days:
        raise ValueError(f"no day in {year} {month_text} {day_text!r}")
    end_day = days[-1]
    if end_month < start_month or (end_month == start_month and len(days) == 2 and days[-1] < days[0]):
        # April/May 30-1, or a December-January wrap labeled with the start year.
        if end_month <= start_month and end_month == 1 and start_month == 12:
            year += 1
        elif "/" in month_text:
            end_month = MONTHS[names[-1]]
        else:
            raise ValueError(f"FOMC day order {year} {month_text} {day_text}")
    return _iso(year, end_month, end_day)


def _fomc_current(html: str) -> list[str]:
    years = re.findall(r'<a id="\d+">(\d{4}) FOMC Meetings</a>', html)
    if not years:
        raise ValueError("the current FOMC calendar has no year headings")
    chunks = re.split(r'<a id="\d+">\d{4} FOMC Meetings</a>', html)
    if len(chunks) != len(years) + 1:
        raise ValueError("FOMC year chunks do not match headings")
    dates = []
    for year_text, chunk in zip(years, chunks[1:]):
        year = int(year_text)
        blocks = re.split(r'class="[^"]*fomc-meeting"', chunk)[1:]
        if len(blocks) < 8:
            raise ValueError(f"{year} FOMC calendar has {len(blocks)} rows")
        kept = 0
        for block in blocks:
            head = block[:500].lower()
            if "notation vote" in head or "unscheduled" in head or "cancelled" in head:
                continue
            statement = re.search(r"monetary(\d{4})(\d{2})(\d{2})a", block)
            if statement:
                dates.append(_iso(int(statement.group(1)), int(statement.group(2)), int(statement.group(3))))
                kept += 1
                continue
            month = re.search(r"<strong>([^<]+)</strong>", block)
            day = re.search(r'fomc-meeting__date[^>]*>\s*([^<]+)', block)
            if not month or not day:
                raise ValueError(f"{year} meeting has no statement and no date cell")
            dates.append(_meeting_day(year, month.group(1), day.group(1)))
            kept += 1
        if kept < 8:
            raise ValueError(f"{year} FOMC calendar kept {kept} scheduled meetings")
    return dates


def _cpi_archive() -> list[str]:
    payload = json.loads(_get(CPI_CDX, timeout=90))
    dates = set()
    for row in payload[1:]:
        match = re.search(r"cpi_(\d{2})(\d{2})(\d{4})\.(?:htm|pdf|txt)", row[0], flags=re.I)
        if not match:
            continue
        month, day, year = (int(match.group(i)) for i in (1, 2, 3))
        if 1 <= month <= 12 and 1 <= day <= 31 and 1990 <= year <= 2030:
            dates.add(_iso(year, month, day))
    return sorted(dates)


def _cpi_schedule(html: str) -> list[str]:
    rows = re.findall(r"<td>([^<]*)</td>\s*<td>([^<]*)</td>\s*<td>([^<]*)</td>", html)
    dates = []
    for _reference, release, _clock in rows:
        match = re.match(r"([A-Za-z]+)\.?\s+(\d{1,2}),\s*(\d{4})", release.strip())
        if not match:
            raise ValueError(f"unparsed CPI release cell {release!r}")
        month = MONTH_ABBR[match.group(1).lower()[:3]]
        dates.append(_iso(int(match.group(3)), month, int(match.group(2))))
    return dates


def _by_year(dates: list[str]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for date in dates:
        counts[date[:4]] += 1
    return {year: counts[year] for year in sorted(counts)}


def main() -> None:
    historical = []
    historical_counts = {}
    for year in range(1994, 2021):
        try:
            found = _fomc_historical(year)
        except Exception as exc:
            raise SystemExit(f"FOMC {year} failed: {exc}") from exc
        historical_counts[str(year)] = len(found)
        if year >= 2000 and len(found) < 7:
            raise SystemExit(f"FOMC {year} has only {len(found)} scheduled meetings")
        historical.extend(found)
    current_html = _get(FOMC_CURRENT)
    current = _fomc_current(current_html)
    fomc = sorted(set(historical + current))
    archive = _cpi_archive()
    schedule = _cpi_schedule(_get(CPI_SCHEDULE_SNAPSHOT))
    # Archive filenames are releases that already happened. The schedule page
    # adds dates BLS has published that are not in the archive yet.
    cpi = sorted(set(archive) | set(schedule))
    added = sorted(set(schedule) - set(archive))
    payload = {
        "retrieved": "2026-12-03",
        "fomc": {
            "dates": fomc,
            "rule": (
                "Scheduled FOMC statement date: the last day of a meeting whose "
                "Federal Reserve heading is a Meeting and is not unscheduled, "
                "cancelled, a notation vote, or a conference call."
            ),
            "sources": [
                "https://www.federalreserve.gov/monetarypolicy/fomchistoricalYYYY.htm for 1994-2020",
                FOMC_CURRENT + " for 2021-2026",
            ],
            "meetings_by_year": _by_year(fomc),
            "historical_meetings_by_year": historical_counts,
        },
        "cpi": {
            "dates": cpi,
            "rule": (
                "BLS Consumer Price Index news-release date. Archive filenames "
                "are the release date. Dates that are on the 2026-11-27 BLS "
                "schedule and not yet in the archive are included from that schedule."
            ),
            "sources": [
                "Wayback CDX prefix www.bls.gov/news.release/archives/cpi_ (htm, pdf, txt filenames)",
                CPI_SCHEDULE_SNAPSHOT,
            ],
            "from_schedule_not_in_archive": added,
            "releases_by_year": _by_year(cpi),
            "coverage_note": (
                "The Wayback CDX capture has no CPI news-release filename before "
                f"{archive[0]}. Those earlier sessions are not treated as CPI days. "
                "From 2003 through the latest schedule date, every captured release is included."
            ),
        },
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "fomc": len(fomc),
        "fomc_first": fomc[0],
        "fomc_last": fomc[-1],
        "cpi": len(cpi),
        "cpi_first": cpi[0],
        "cpi_last": cpi[-1],
        "schedule_added": added,
        "fomc_2020": [d for d in fomc if d.startswith("2020")],
        "fomc_2024": [d for d in fomc if d.startswith("2024")],
        "fomc_2026": [d for d in fomc if d.startswith("2026")],
        "cpi_2024": [d for d in cpi if d.startswith("2024")],
        "cpi_2026": [d for d in cpi if d.startswith("2026")],
    }, indent=2))


if __name__ == "__main__":
    main()
