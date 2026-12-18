from collections import defaultdict
from datetime import date, datetime, time, timedelta
import json
import streamlit as st
from workspace import day, meta, text, go, link, panel_header, due_label, unassigned
from work_data import uid, rank, now, personal, bucket
from action_board import filters, task_match, passes, create, save

S = st.session_state


@st.fragment(run_every=1)
def clock(name):
    current = now()
    h = current.hour
    part = (
        "morning"
        if 5 <= h < 12
        else "afternoon" if 12 <= h < 17 else "evening" if 17 <= h < 21 else "night"
    )
    text(f"Good {part}, {name.split()[0] if name.strip() else 'there'}", "greeting")
    text(current.strftime("%A, %d %B %Y   ·   %I:%M:%S %p IST"), "meta")


def notices(rows, pending, events, current):
    today = current.date()
    for t in pending:
        d = t["due"]
        r = t["raw"]
        reasons = []
        if d and d <= today + timedelta(days=7):
            reasons.append("Due today" if d == today else bucket(t, today))
        if unassigned(t):
            reasons.append("Unassigned")
        if d and r.get("workspace_reminder") is not None:
            when = datetime.combine(
                d,
                time.fromisoformat(r.get("due_time") or "09:00"),
                tzinfo=current.tzinfo,
            )
            if current >= when - timedelta(minutes=r["workspace_reminder"]):
                reasons.append("Reminder")
        if reasons:
            label = " · ".join(reasons)
            yield uid(t) + str(d) + label, label + " · " + t["task"], (
                "Action Items",
                t["mid"],
                "task-" + uid(t),
            )
    for e in events:
        d = date.fromisoformat(e["event_date"])
        at = datetime.combine(
            d, time.fromisoformat(e["event_time"] or "09:00"), tzinfo=current.tzinfo
        )
        if (
            at - timedelta(minutes=e.get("reminder_minutes") or 0) <= current
            and d >= today
            and e.get("reminder_minutes") is not None
        ):
            yield f"event{e['id']}{at}", f"{at:%d %b %H:%M} · {e['title']}", (
                "Calendar",
                None,
                d,
            )
    for m in rows:
        if m["review"] == "Review pending":
            yield f"review{m['id']}", "Review · " + m["title"], (
                "Meeting Minutes",
                m["id"],
                None,
            )


def mark(kb, keys, dest=None):
    kb.set_actor(S.current_user["id"], S.current_user["organization_id"])
    personal(kb, lambda d: d.update(read=list(set(d.get("read", [])) | set(keys))))
    if dest:
        if dest[0] == "Calendar":
            S.picked = dest[2]
            go("Calendar")
        else:
            go(*dest)


def bell(kb, alerts, state):
    read = set(state.get("read", []))
    count = sum(k not in read for k, _, _ in alerts)
    with st.popover(f"{count} unread", icon=":material/notifications:"):
        panel_header("Notifications")
        if not alerts:
            st.caption("You're caught up.")
        if count:
            st.button(
                "Mark all as read", on_click=mark, args=(kb, [k for k, _, _ in alerts])
            )
        with st.container(height=340, border=False):
            for i, (key, title, dest) in enumerate(alerts):
                text(title, "title" if key not in read else "meta")
                with st.container(horizontal=True):
                    st.button(
                        "Open", key=f"notice{i}", on_click=mark, args=(kb, [key], dest)
                    )
                    if key not in read:
                        st.button(
                            "Mark read", key=f"read{i}", on_click=mark, args=(kb, [key])
                        )
                st.divider()


def search(kb, rows, ts, user, today):
    with st.container(border=True, key="panel_global"):
        a, b = st.columns([3, 1])
        scopes = ["All", "Meetings", "Tasks", "Decisions", "Participants"]
        q = a.text_input(
            "Search workspace",
            value=S.get("home_query", ""),
            key="gf_search",
            placeholder="Search meetings, tasks, people or decisions...",
            label_visibility="collapsed",
        ).strip()
        scope = b.selectbox(
            "Search in",
            scopes,
            index=scopes.index(S.get("home_scope", "All")),
            key="gf_scope",
            label_visibility="collapsed",
        )
        S.home_query, S.home_scope = q, scope
        f = filters(rows, ts, "gf", scope)
    task_filter = any(
        f.get(k, "All") != "All" for k in ("Owner", "Deadline", "Priority", "Status")
    )
    if (
        not q
        and not task_filter
        and f.get("Meeting") == None
        and f.get("Input", "All") == "All"
    ):
        return False
    results = defaultdict(list)
    matched = [t for t in ts if passes(t, f, user, today)]
    ids = {t["mid"] for t in matched}
    eligible = {
        m["id"]: m
        for m in rows
        if f.get("Input", "All") in ("All", m["mode"].title())
        and f.get("Meeting") in (None, m["id"])
        and (not task_filter or m["id"] in ids)
    }

    def add(group, score, title, detail, page, mid, focus=None):
        if score is not None and scope in ("All", group):
            results[group].append((score, title, detail, page, mid, focus))

    transcripts = {}
    if f.get("Transcript") == "On" and len(q) > 1:
        for rec in kb.search_records(f.get("Meeting")):
            if (
                rec["id"] in eligible
                and rank(
                    q,
                    rec["analysis"].get("review_transcript") or rec["transcript"],
                    True,
                )
                != None
            ):
                transcripts[rec["id"]] = True
    for mid, m in eligible.items():
        title = m["title"]
        info = f"{title} · #{mid}"
        hit = rank(q, title)
        field = "Title"
        if (
            hit is None
            and f.get("Summary") == "On"
            and rank(q, m["short_summary"], True) != None
        ):
            hit, field = 5, "Summary"
        if hit is None and mid in transcripts:
            hit, field = 6, "Transcript"
        add(
            "Meetings",
            hit,
            title,
            meta(m) + f" · #{mid} · " + field,
            "Meeting Minutes",
            mid,
        )
        for d in json.loads(m["choices"] or "[]"):
            add(
                "Decisions",
                rank(q, d, True),
                d,
                info,
                "Meeting Minutes",
                mid,
                "Decisions",
            )
        for p in json.loads(m["people"] or "[]"):
            add(
                "Participants",
                rank(q, p["name"]),
                p["name"],
                info,
                "Meeting Insights",
                mid,
                "Participants",
            )
    for t in matched:
        hit = task_match(q, t)
        if hit and (
            t["mid"] in eligible
            or (t["mid"] is None and f.get("Input", "All") == "All")
        ):
            add(
                "Tasks",
                hit[0],
                t["task"],
                t["meeting"] + " · " + t["owner"] + " · " + hit[1],
                "Action Items",
                t["mid"],
                "task-" + uid(t),
            )
    n = sum(map(len, results.values()))
    if not n:
        st.info("No matches. Try a title or owner, or clear the filters.")
    else:
        st.caption(f"{n} results" if n != 1 else "1 result")
    for group in scopes[1:]:
        if group in results:
            with st.container(border=True):
                panel_header(group + " · " + str(len(results[group])))
                for i, (_, title, detail, page, mid, focus) in enumerate(
                    sorted(results[group], key=lambda x: x[0])
                ):
                    link(title, page, group + str(i), mid, focus, width="content")
                    text(detail, "meta")
    return True


def agenda(rows, pending, events, today):
    selected = S.setdefault("picked", today)
    start = selected - timedelta(days=selected.weekday())
    with st.container(horizontal=True, vertical_alignment="center"):
        for label, day_value in [
            ("‹", selected - timedelta(days=7)),
            ("Today", today),
            ("›", selected + timedelta(days=7)),
        ]:
            st.button(
                label,
                key="week" + label,
                on_click=S.update,
                args=({"picked": day_value},),
            )
        text(f"{selected:%d %b %Y}", "title")
    with st.container(key="calendargrid"):
        for i, col in enumerate(st.columns(7, gap="small")):
            d = start + timedelta(days=i)
            n = (
                sum(day(m) == d for m in rows)
                + sum(t["due"] == d for t in pending)
                + sum(e["event_date"] == d.isoformat() for e in events)
            )
            col.button(
                f"{d:%a}  \n{d.day}" + (f" ·{n}" if n else ""),
                key="wk" + str(i),
                type="primary" if d == selected else "secondary",
                icon=":material/today:" if d == today and d != selected else None,
                width="stretch",
                help=f"{d:%d %b} · {n} items",
                on_click=S.update,
                args=({"picked": d},),
            )
    links = (
        [
            ("Meeting · " + m["title"], "Meeting Minutes", m["id"], None)
            for m in rows
            if day(m) == selected
        ]
        + [
            ("Due · " + t["task"], "Action Items", t["mid"], "task-" + uid(t))
            for t in pending
            if t["due"] == selected
        ]
        + [
            (str(e["event_time"] or "") + " · " + e["title"], "Calendar", None, None)
            for e in events
            if e["event_date"] == selected.isoformat()
        ]
    )
    mode = st.radio(
        "Show", ["Meetings", "Tasks due"], horizontal=True, label_visibility="collapsed"
    )
    links = [
        item for item in links if (item[1] == "Action Items") == (mode == "Tasks due")
    ]
    if not links:
        text(
            (
                "No tasks due."
                if mode == "Tasks due"
                else "No meetings or events for this day."
            ),
            "meta",
        )
    for i, (title, page, mid, focus) in enumerate(links):
        link(title, page, "ag" + str(i), mid, focus)
    link("Open calendar", "Calendar", "weekfull", width="content")


def home(kb, rows, ts, pending, events, state, user, today):
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(width="stretch"):
            clock(user["name"])
        link(
            "New meeting",
            "Analyze Meeting",
            "newmeeting",
            primary=True,
            width="content",
            icon=":material/add:",
        )
        create(kb, rows, "home")
        bell(kb, list(notices(rows, pending, events, now())), state)
    due = sum(t["due"] == today for t in pending)
    late = sum(bool(t["due"] and t["due"] < today) for t in pending)
    upcoming = [e for e in events if e["event_date"] >= today.isoformat()]
    text(
        (
            f"{due} due today · {late} overdue · {len(upcoming)} scheduled events from today"
            if pending or upcoming
            else "You're caught up. Start a new meeting when you're ready."
        ),
        "meta",
    )
    if search(kb, rows, ts, user, today):
        return
    with st.container(key="homecounts"):
        for col, (name, val, focus) in zip(
            st.columns(4),
            [
                ("Meetings", len(rows), None),
                ("Open actions", len(pending), "Open"),
                ("Due today", due, "Today"),
                ("Overdue", late, "Overdue"),
            ],
        ):
            with col:
                link(
                    f"{name}  \n**{val}**",
                    "Action Items" if focus else "Meetings",
                    "count" + name,
                    section=focus,
                )
    l, r = st.columns([1.25, 1])
    with l:
        with st.container(border=True, key="panel_recent"):
            panel_header("Recent Meetings")
            if not rows:
                text("Analyze a meeting or load examples in Settings.", "meta")
            last = None
            for m in rows[:5]:
                d = day(m)
                monday = today - timedelta(days=today.weekday())
                group = (
                    "Today"
                    if d == today
                    else (
                        "Yesterday"
                        if d == today - timedelta(days=1)
                        else (
                            "Earlier this week"
                            if monday <= d < today
                            else (
                                "Last week"
                                if monday - timedelta(days=7) <= d < monday
                                else d.strftime("%B %Y")
                            )
                        )
                    )
                )
                if last != group:
                    text(group, "accent")
                    last = group
                mid = m["id"]
                text(m["title"], "title")
                text(meta(m) + " · " + m["date"][11:16] + " · " + m["review"], "meta")
                n = len(m["items"])
                done = sum(t["mid"] == mid and t["status"] == "done" for t in ts)
                text(
                    f"{done}/{n} actions complete · {m['decisions_count']} decisions",
                    "meta",
                )
                if n:
                    st.html(
                        f'<div class="mm-scale"><div style="width:{done/n:.2%};background:#19745c"></div></div>'
                    )
                with st.container(horizontal=True):
                    link(
                        "Minutes",
                        "Meeting Minutes",
                        "minutes" + str(mid),
                        mid,
                        width="content",
                    )
                    link(
                        "Tasks",
                        "Action Items",
                        "tasks" + str(mid),
                        mid,
                        width="content",
                    )
                    link(
                        "Analytics",
                        "Analytics",
                        "charts" + str(mid),
                        mid,
                        width="content",
                    )
            link("All meetings", "Meetings", "allmt")
        with st.container(border=True):
            panel_header("Recent decisions")
            ds = [(m["id"], d) for m in rows for d in json.loads(m["choices"] or "[]")][
                :3
            ]
            for i, (mid, d) in enumerate(ds):
                link(d, "Meeting Minutes", "decision" + str(i), mid, "Decisions")
            if not ds:
                text("No decisions recorded.", "meta")
            link("Ask MeetMind", "Memory Assistant", "askhome")
    with r:
        with st.container(border=True, key="panel_week"):
            panel_header(
                "This week"
                if abs((S.get("picked", today) - today).days) < 1
                else "Weekly agenda"
            )
            agenda(rows, pending, events, today)
        with st.container(border=True, key="panel_follow"):
            panel_header(
                "Next actions", f"{len(ts)-len(pending)} of {len(ts)} completed"
            )
            if not pending:
                text("No open tasks.", "meta")
            for t in sorted(pending, key=lambda t: t["due"] or date.max)[:5]:
                if st.checkbox(t["task"], key="check" + uid(t)):
                    save(kb, t["mid"], {"status": "done"}, t)
                text(
                    f"{t['owner']} · {due_label(t)} · {t['priority'].title()} · {t['meeting']}",
                    "meta",
                )
            link("View all tasks", "Action Items", "alltasks")
        if upcoming:
            with st.container(border=True):
                panel_header("Upcoming events")
                for e in upcoming[:3]:
                    text(f"{e['event_date']} · {e['event_time']} · {e['title']}")
