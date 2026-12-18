"""Resolve a task deadline once against the meeting's local date."""
import re
import calendar
from datetime import datetime, timedelta

def resolve(value, reference):
    text = str(value or "").strip().lower()
    text = re.sub(r"^(?:due\s+)?(?:by|before|on)\s+", "", text)
    text = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", text)
    text = re.sub(r"\s+(?:morning|afternoon|evening|at \d.*|eod)$", "", text)
    base = reference.replace(hour=0, minute=0, second=0, microsecond=0)
    if text in ("today", "tonight", "eod", "end of day"):
        return base
    if text == "tomorrow":
        return base + timedelta(days=1)
    if text in ("end of week", "end of this week"):
        return base + timedelta(days=6-base.weekday())
    if text == "end of month":
        return base.replace(day=calendar.monthrange(base.year, base.month)[1])
    for i, day in enumerate(calendar.day_name):
        if text in (day.lower(), "this "+day.lower(), "next "+day.lower()):
            delta = i-base.weekday()
            return base + timedelta(days=delta+7 if text.startswith("next ") else delta%7)
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None)
    except ValueError:
        pass
    for fmt in ("%Y/%m/%d","%d/%m/%Y","%d/%m/%y","%d-%m-%Y","%d.%m.%Y",
                "%d %B %Y","%d %b %Y","%B %d %Y","%b %d %Y",
                "%d %B","%d %b","%B %d","%b %d","%d/%m"):
        try:
            explicit = "%Y" in fmt or "%y" in fmt
            raw = text.replace(",", "")
            if not explicit:
                raw += f" {base.year}"
                fmt += " %Y"
            result = datetime.strptime(raw, fmt)
            if not explicit and base.month == 12 and result.month == 1:
                result = result.replace(year=base.year+1)
            return result
        except ValueError:
            continue
    return None
