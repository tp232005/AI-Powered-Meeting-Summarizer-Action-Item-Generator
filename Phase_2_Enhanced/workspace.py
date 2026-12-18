"""Shared UI primitives and meeting-specific formatting."""

from datetime import date, datetime, timezone, timedelta
from html import escape
from pathlib import Path

import streamlit as st

from deadlines import resolve

BRAND = """
<div class="mm-brand">
  <span class="mm-brand-mark" aria-hidden="true"></span>
  <span class="mm-brand-text">
    <span class="mm-brand-name">MeetMind</span>
    <span class="mm-brand-sub">Meeting Assistant</span>
  </span>
</div>
"""

NAV = {
    "Workspace": [
        ("Home", "home"),
        ("Analyze Meeting", "add_circle"),
        ("Meetings", "folder_open"),
        ("Action Items", "checklist"),
        ("Calendar", "calendar_month"),
    ],
    "Intelligence": [
        ("Meeting Minutes", "description"),
        ("Meeting Insights", "insights"),
        ("Knowledge Base", "inventory_2"),
        ("Memory Assistant", "forum"),
        ("Quality Coach", "fact_check"),
    ],
    "Reporting": [
        ("Analytics", "bar_chart"),
        ("Reports", "file_download"),
    ],
    "Account": [
        ("Settings", "settings"),
    ],
}


def style():
    st.html(Path(__file__).with_name("workspace.css"))


def text(value, kind="text"):
    st.html(f'<div class="mm-{kind}">{escape(str(value))}</div>')


def nav():
    if st.session_state.pop("scroll_top", False):
        # Streamlit preserves the previous long page's scroll offset on reruns.
        from inspect import signature

        if "unsafe_allow_javascript" in signature(st.html).parameters:
            st.html(
                """<script>requestAnimationFrame(() => {
                document.querySelector('[data-testid="stMain"]')?.scrollTo(0,0);
            });</script>""",
                unsafe_allow_javascript=True,
            )
    with st.sidebar:
        st.html(BRAND)
        for group, entries in NAV.items():
            text(group.upper(), "group")
            for name, icon in entries:
                st.button(
                    name,
                    key="nav_" + name,
                    icon=f":material/{icon}:",
                    width="stretch",
                    type="primary" if st.session_state.page == name else "tertiary",
                    on_click=go,
                    args=(name,),
                )

        user = st.session_state.current_user
        user_name = str(user.get("name") or "User").strip()
        user_role = str(user.get("role") or "Member").strip()
        initials = "".join(part[0].upper() for part in user_name.split()[:2]) or "U"
        st.html(
            f"""
            <div class="mm-account-card">
              <div class="mm-avatar">{escape(initials)}</div>
              <div class="mm-account-info">
                <div class="mm-account-name" title="{escape(user_name)}">{escape(user_name)}</div>
                <div class="mm-account-role">{escape(user_role)}</div>
              </div>
            </div>
            """
        )
        st.button(
            "Sign out",
            key="nav_sign_out",
            icon=":material/logout:",
            width="stretch",
            type="secondary",
            on_click=st.session_state.clear,
        )


def go(page, mid=None, section=None):
    s = st.session_state
    s.page = page
    s.scroll_top = True
    if mid is not None:
        s.current_meeting_id = mid
    s.focus = section
    s.pop("confirm_delete", None)
    if mid is not None:
        s.pop("scope_" + page, None)
        s.pop(f"view{mid}", None)
        s.pop(f"play{mid}",None)
    if page == "Action Items" and (mid is not None or section) and not str(section).startswith("task-"):
        s.last_query=""
        s.board_filters = {"Meeting":mid} if mid else {}
        if section in ("Today","Overdue","Open"):
            s.board_filters["Deadline" if section!="Open" else "Status"] = section
        for k in list(s):
            if k.startswith("bf_"):
                del s[k]


def link(label, page, key, mid=None, section=None, primary=False, width="stretch", icon=None):
    st.button(
        label,
        key=key,
        on_click=go,
        args=(page, mid, section),
        type="primary" if primary else "secondary",
        width=width,
        icon=icon,
    )


def kpi_cards(cards):
    """Render compact SaaS KPI cards.

    Each item is a dict with keys: label, value, icon, tone, hint (optional).
    """
    grid_cls = "mm-kpi-grid mm-kpi-grid-3" if len(cards) == 3 else "mm-kpi-grid"
    parts = [f'<div class="{grid_cls}">']
    for item in cards:
        tone = item.get("tone", "neutral")
        val_tone = item.get("value_tone", "")
        icon_name = item.get("icon", "analytics")
        hint = escape(str(item.get("hint", "")))
        parts.append(
            f"""
            <div class="mm-kpi-card">
              <div class="mm-kpi-top">
                <span class="mm-kpi-label">{escape(str(item["label"]))}</span>
                <span class="mm-kpi-icon {escape(tone)} mm-ico-{escape(icon_name)}" aria-hidden="true"></span>
              </div>
              <div class="mm-kpi-bottom">
                <span class="mm-kpi-value {escape(val_tone)}">{escape(str(item["value"]))}</span>
                {f'<span class="mm-kpi-hint">{hint}</span>' if hint else ''}
              </div>
            </div>
            """
        )
    parts.append("</div>")
    st.html("".join(parts))


def metrics(*pairs):
    cards = []
    for name, value in pairs:
        low = str(name).lower()
        tone = "neutral"
        val_tone = ""
        icon = "analytics"
        if "overdue" in low:
            icon = "overdue"
            is_pos = str(value).isdigit() and int(value) > 0
            tone = "error" if is_pos else "neutral"
            val_tone = "error" if is_pos else ""
        elif "complete" in low:
            icon = "done"
            tone = "success"
            val_tone = "success"
        elif "pending" in low or "open" in low or "unassigned" in low or "missing" in low:
            icon = "actions"
            tone = "warning"
        elif "meeting" in low or "event" in low or "readiness" in low or "productivity" in low:
            icon = "meetings" if "meeting" in low else "events"
            tone = "blue"
        cards.append(dict(label=name, value=value, icon=icon, tone=tone, value_tone=val_tone))
    kpi_cards(cards)


def panel_header(title, subtitle=None, badge_text=None, badge_tone="neutral"):
    badge = badge_html(badge_text, badge_tone) if badge_text else ""
    sub = f'<div class="mm-panel-sub">{escape(str(subtitle))}</div>' if subtitle else ""
    st.html(
        f"""
        <div class="mm-panel-head">
          <div>
            <div class="mm-panel-title">{escape(str(title))}</div>
            {sub}
          </div>
          {badge}
        </div>
        """
    )


def badge_html(label_text, tone="neutral"):
    return f'<span class="mm-badge mm-badge-{escape(tone)}">{escape(str(label_text))}</span>'


def task_status_info(t, today_date=None):
    ref_today = today_date or datetime.now(timezone(timedelta(hours=5,minutes=30))).date()
    if t["status"] == "done":
        return "Completed", "success"
    if t["due"] and t["due"] < ref_today:
        return "Overdue", "error"
    if t["status"] == "in progress":
        return "In Progress", "info"
    if t["due"] == ref_today:
        return "Due today", "warning"
    if t["due"] and t["due"] > ref_today:
        return "Upcoming", "info"
    return "Pending", "warning"


def day(row):
    return date.fromisoformat(row["date"][:10])


def duration(row):
    seconds = row.get("recording_duration")
    if seconds:
        return f"{int(seconds) // 60}:{int(seconds) % 60:02d} min"
    return (
        f"~{max(1, int(row['minutes']))} min"
        if row.get("minutes") is not None
        else "Duration unknown"
    )


def meta(row):
    return f"{day(row):%d %b %Y}   ·   {duration(row)}   ·   {(row.get('mode') or 'Text').title()}"


def tasks(rows):
    for row in rows:
        for i, task in enumerate(row["items"]):
            due = resolve(
                task.get("due_date") or task.get("deadline"),
                datetime.fromisoformat(row["date"]),
            )
            priority = str(task.get("priority") or "low").strip().lower()
            status = str(task.get("status") or "pending").replace("_", " ").strip().lower()
            if status in ("complete", "completed"):
                status = "done"
            yield dict(
                mid=row["id"],
                idx=i,
                meeting=row["title"],
                raw=task,
                owner=task.get("assignee") or "Team",
                task=task.get("task", ""),
                priority=priority if priority in ("low", "medium", "high", "critical") else "low",
                status=status if status in ("pending", "in progress", "done") else "pending",
                due=due.date() if due else None,
            )


def unassigned(t):
    return t["owner"].lower() in ("team", "unknown", "unassigned", "not specified", "")


def due_label(t):
    if not t["due"]:
        raw = t["raw"].get("deadline", "Not specified")
        return "No deadline" if raw == "Not specified" else f"Check date · {raw}"
    late = t["due"] < datetime.now(timezone(timedelta(hours=5,minutes=30))).date() and t["status"] != "done"
    return ("Overdue · " if late else "") + t["due"].strftime("%d %b %Y")


def followup(t):
    status_label, status_tone = task_status_info(t)
    prio = t["priority"].lower()
    prio_tone = "error" if prio == "critical" else "warning" if prio == "high" else "neutral"
    st.html(
        f"""
        <div class="mm-task-top">
          <div class="mm-task-title">{escape(t['task'])}</div>
          <div style="display:flex;gap:6px;flex-shrink:0;">
            {badge_html(t['priority'].title(), prio_tone)}
            {badge_html(status_label, status_tone)}
          </div>
        </div>
        <div class="mm-task-meta">
          <span>Owner: <strong>{escape(t['owner'])}</strong></span>
          <span>Due: {escape(due_label(t))}</span>
        </div>
        """
    )


def minutes_export(title, a):
    lines = [
        title,
        a.get("date", ""),
        "\nSUMMARY",
        a.get("short_summary", ""),
        "\nACTION ITEMS",
    ]
    lines.extend(
        f"- {t['task']} | {t.get('assignee', 'Team')} | {t.get('due_date') or t.get('deadline')} | {t.get('status', 'pending')}"
        for t in a.get("tasks", [])
    )
    lines.extend(["\nDECISIONS"] + ["- " + d for d in a.get("decisions", [])])
    return "\n".join(lines)
