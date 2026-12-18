"""Meeting checks and accessible, label-first analytics."""
from html import escape
from workspace import unassigned


def review(items, today):
    open_items = [t for t in items if t["status"] != "done"]
    findings = []
    for t in open_items:
        reasons = []
        if unassigned(t):
            reasons.append("Assign an owner")
        if not t["due"]:
            reasons.append("Set a deadline")
        elif t["due"] < today:
            reasons.append("Overdue by %d days — confirm completion or revise the date" %
                           (today - t["due"]).days)
        elif t["due"] == today:
            reasons.append("Due today — check progress")
        if reasons:
            findings.append((t, reasons))
    findings.sort(key=lambda pair: (pair[0]["due"] is None, pair[0]["due"] or today))
    return open_items, findings


def bars(values, unit, color="#3168b6", maximum=None):
    """Encode values against zero, including zero rows and a fixed score scale."""
    limit = max(1, maximum or max((v for _, v in values), default=1))
    parts = []
    for label, value in values:
        pct = min(100, max(0, 100 * value / limit))
        parts.append(f"""<div class="mm-measure">
          <div>{escape(str(label))}</div><strong>{value:g} {escape(unit)}</strong>
          <div class="mm-scale" aria-hidden="true"><div style="width:{pct:.3f}%;background:{color}"></div></div>
        </div>""")
    return '<div class="mm-measures">' + ''.join(parts) + '</div>'
