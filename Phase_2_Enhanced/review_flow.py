from datetime import date
import json
import streamlit as st
from workspace import link, text, day, panel_header
from work_data import now, uid, demo
import editions


@st.dialog("Review meeting", width="large")
def edit(kb, m):
    user = st.session_state.current_user
    kb.set_actor(user["id"], user["organization_id"])
    a = m["analysis"]
    original = editions.original(a)
    statuses = ["Review pending", "Reviewed", "Completed"]
    with st.form("review" + str(m["id"])):
        title = st.text_input("Meeting title", m["title"])
        summary = st.text_area(
            "Executive summary", original.get("short_summary", ""), height=135
        )
        decisions = st.text_area(
            "Decisions · one per line", "\n".join(a.get("decisions", []))
        )
        transcript = st.text_area(
            "Reviewed transcript",
            a.get("review_transcript", m["transcript"]),
            height=160,
        )
        st.caption(
            "Corrections keep the original recording, source transcript and extraction metrics."
        )
        aliases = {}
        for i, p in enumerate(a.get("participants", [])):
            aliases[p["name"]] = st.text_input(
                "Speaker · " + p["name"], p["name"], key=f"alias{m['id']}_{i}"
            )
        status = st.selectbox(
            "Review status",
            statuses,
            index=statuses.index(a.get("review_status", statuses[0])),
        )
        submit = st.form_submit_button("Save review", type="primary")
        if st.form_submit_button("Cancel"):
            st.rerun()
    if submit:
        if (
            not title.strip()
            or not transcript.strip()
            or not summary.strip()
            or any(not v.strip() for v in aliases.values())
        ):
            st.error("Complete the title, summary, transcript and speaker names.")
            return

        def apply(latest):
            if latest.get("reviewed_at") != a.get("reviewed_at"):
                raise ValueError("The meeting changed. Reopen the review.")
            latest.setdefault(
                "initial_review",
                dict(
                    summary=original,
                    decisions=a.get("decisions", []),
                    title=m["title"],
                    participants=a.get("participants", []),
                ),
            )
            latest.update(
                short_summary=summary.strip(),
                decisions=list(
                    dict.fromkeys(
                        v.strip() for v in decisions.splitlines() if v.strip()
                    )
                ),
                review_status=status,
                reviewed_at=now().isoformat(),
            )
            if "original_summaries" in latest:
                latest["original_summaries"]["short_summary"] = summary.strip()
            for p in latest.get("participants", []):
                p["name"] = aliases.get(p["name"], p["name"]).strip()
            for seg in latest.get("transcript_segments", []):
                if seg.get("speaker") in aliases:
                    seg["speaker"] = aliases[seg["speaker"]].strip()
            for t in latest.get("tasks", []):
                if t.get("assignee") in aliases:
                    t["assignee"] = aliases[t["assignee"]].strip()
            lines = []
            for line in transcript.splitlines():
                name, sep, rest = line.partition(":")
                lines.append(
                    aliases.get(name, name).strip() + sep + rest
                    if sep and name in aliases
                    else line
                )
            latest["review_transcript"] = "\n".join(lines)

        label = title.strip()
        if a.get("demo_key") and not label.startswith("[Demo] "):
            label = "[Demo] " + label
        try:
            kb.edit_analysis(m["id"], apply, label)
        except ValueError as err:
            st.error(str(err))
            return
        st.session_state.pop("history", None)
        st.rerun()


def timeline(rows, ts, events, state):
    items = []
    for m in rows:
        items.append(
            (day(m), "Meeting · " + m["title"], "Meeting Minutes", m["id"], None)
        )
    for t in ts:
        if t["due"]:
            items.append(
                (
                    t["due"],
                    "Deadline · " + t["task"] + " · " + t["status"],
                    "Action Items",
                    t["mid"],
                    "task-" + uid(t),
                )
            )
    for m in rows + [{"activity": json.dumps(state.get("activity", [])), "id": None}]:
        for x in json.loads(m["activity"] or "[]"):
            task = next((t for t in ts if uid(t) == x["key"]), None)
            items.append(
                (
                    date.fromisoformat(x["at"][:10]),
                    x["action"] + " · " + x["title"],
                    "Action Items" if task else None,
                    m["id"],
                    "task-" + x["key"],
                )
            )
    for e in events:
        items.append(
            (
                date.fromisoformat(e["event_date"]),
                "Event · " + e["title"],
                "Calendar",
                None,
                None,
            )
        )
    last = None
    for i, (d, title, dest, mid, focus) in enumerate(
        sorted(items, key=lambda v: v[0], reverse=True)
    ):
        if last != d:
            delta = (d - now().date()).days
            label = (
                "Today"
                if delta == 0
                else (
                    "Yesterday"
                    if delta == -1
                    else "Upcoming" if delta > 0 else "Previous"
                )
            )
            text(label + " · " + d.strftime("%A, %d %b %Y"), "title")
            last = d
        if dest == "Calendar":
            st.button(
                title,
                key=f"eventday{i}",
                on_click=st.session_state.update,
                args=({"picked": d},),
            )
        elif dest:
            link(title, dest, f"time{i}", mid, focus, width="content")
        else:
            text(title, "meta")
    if not items:
        st.caption("No activity yet.")


def examples(kb, rows, get_analyzer):
    with st.container(border=True, key="panel_examples"):
        panel_header(
            "Demo meetings",
            "Five sample discussions with example dates in previous months. Import time is recorded separately.",
        )
        demos = [m for m in rows if m["demo"]]
        for m in demos:
            text(m["title"] + " · " + str(day(m)), "meta")
        if st.button("Load Demo Meetings", disabled=len(demos) >= 5):
            with st.spinner("Analyzing example transcripts…"):
                demo(kb, get_analyzer())
            st.rerun()
        if demos and st.checkbox(
            "Confirm removal of demo meetings and their linked tasks"
        ):
            if st.button("Remove Demo Meetings"):
                for m in demos:
                    record = kb.get(m["id"])
                    if record and record["analysis"].get("demo_key") == m["demo"]:
                        kb.delete(m["id"])
                st.session_state.pop("history", None)
                st.rerun()
