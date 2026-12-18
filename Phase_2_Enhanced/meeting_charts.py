"""Single-meeting charts with visible values and keyboard-readable labels."""

from collections import Counter
from datetime import datetime
from html import escape
import re
import streamlit as st
from workspace import text, tasks, metrics, panel_header, duration, unassigned, link
from work_data import bucket
from action_board import STATUS, PRIORITY

BLUE = "#3468b3"
TEAL = "#117762"
AMBER = "#a36214"
RED = "#b23c4d"
SLATE = "#617796"


def chart(title, caption, values, unit, colors=(BLUE,), share=False, stack=False):
    panel_header(title, caption)
    total = sum(values.values())
    if not total:
        text("No recorded " + unit + " for this meeting.", "meta")
        return
    maximum = max(values.values())
    tracks = []
    rows = []
    for i, (name, value) in enumerate(values.items()):
        color = colors[i % len(colors)]
        label = escape(str(name))
        number = f"{value:,} {unit}" + (f" · {value/total:.1%}" if share else "")
        tracks.append(
            f'<span style="background:{color};width:{100*value/total}%"></span>'
        )
        bar = (
            ""
            if stack
            else f'<div class="mm-scale"><div style="background:{color};width:{100*value/maximum}%"></div></div>'
        )
        rows.append(
            f'<div class="mm-measure" tabindex="0" title="{label} · {number}"><div><i style="background:{color}"></i>{label}</div><strong>{number}</strong>{bar}</div>'
        )
    top = '<div class="distribution">' + "".join(tracks) + "</div>" if stack else ""
    st.html(top + '<div class="mm-measures chartrows">' + "".join(rows) + "</div>")


def seconds(value):
    try:
        h, m, s = map(float, str(value).split(":"))
        return int(h * 3600 + m * 60 + s)
    except (ValueError, OverflowError):
        return -1


def segments(a):
    return (
        [
            s
            for s in a.get("transcript_segments", [])
            if 0 <= seconds(s.get("start")) < seconds(s.get("end"))
        ]
        if a.get("timing") and not str(a["timing"]).startswith("Approximate")
        else []
    )


def render(m, row, today):
    a = m["analysis"]
    ts = list(tasks([row]))
    open_tasks = [t for t in ts if t["status"] != "done"]
    count = len(ts) - len(open_tasks)
    people = Counter()
    for p in a.get("participants", []):
        name = p.get("name") or "Unknown"
        people["Unidentified" if name.lower() == "unknown" else name] += p.get(
            "word_count", 0
        )
    owners = Counter("Unassigned" if unassigned(t) else t["owner"] for t in ts)
    dates = Counter(bucket(t, today) for t in open_tasks)
    words = a.get("stats", {}).get("word_count", len(m["transcript"].split()))
    text(
        f"{datetime.fromisoformat(row['date']):%d %b %Y · %I:%M %p}  ·  {duration(row)}  ·  {row['mode'].title()}  ·  {len(people)-int('Unidentified' in people)} speaker labels  ·  {words:,} words",
        "meta",
    )
    metrics(
        ("Action items", len(ts)),
        ("Completed", f"{count/len(ts):.0%}" if ts else "—"),
        ("Decisions", len(a.get("decisions", []))),
        ("Risks", len(a.get("risks", []))),
    )
    with st.container(border=True, key="panel_productivity"):
        panel_header("Meeting productivity and sentiment", "Recorded NLP estimates; not a measure of individual performance.")
        score = a.get("productivity_score") or {}
        sentiment = a.get("sentiment") or {}
        if isinstance(score, dict) and isinstance(score.get("total"), (int,float)):
            st.progress(max(0., min(1., score["total"]/100)), text=f"Productivity: {score['total']}/100")
            limits = {"action_density":25,"decision_ratio":25,"participation_balance":25,"risk_awareness":15,"clarity":10}
            for name, value in (score.get("breakdown") or {}).items():
                text(f"{name.replace('_',' ').title()}: {value}" + (f" / {limits[name]}" if name in limits else ""), "note")
        else:
            st.caption("No productivity score recorded.")
        if isinstance(sentiment,dict) and sentiment.get("label"):
            text("Meeting sentiment: " + str(sentiment["label"]), "meta")
    l, r = st.columns(2)
    with l, st.container(border=True, key="panel_words"):
        chart(
            "Participant contribution",
            "Share of labeled words by speaker, measured in words rather than time.",
            dict(people.most_common()),
            "words",
            share=True,
        )
    with r, st.container(border=True, key="panel_status"):
        chart(
            "Action item status",
            "Share of all action items by current status.",
            {v: sum(t["status"] == k for t in ts) for k, v in STATUS.items()},
            "tasks",
            (SLATE, BLUE, TEAL),
            True,
            True,
        )
        if ts:
            text(
                f"{count} of {len(ts)} complete · {len(open_tasks)} remain open.",
                "note",
            )
    l, r = st.columns(2)
    with l, st.container(border=True, key="panel_priority"):
        chart(
            "Task priority",
            "All tasks, including completed work.",
            {k.title(): sum(t["priority"] == k for t in ts) for k in PRIORITY},
            "tasks",
            (RED, AMBER, BLUE, SLATE),
        )
    with r, st.container(border=True, key="panel_health"):
        chart(
            "Deadline health",
            "Open actions only. Each appears in one group.",
            {k: dates[k] for k in ("Overdue", "Today", "Upcoming", "No deadline")},
            "tasks",
            (RED, AMBER, TEAL, SLATE),
        )
    topics = Counter()
    for group in a.get("topics", []):
        name = group.get("topic", "")
        lines = group.get("sentences", [])
        if not name or re.fullmatch(r"topic\s*\d+", name, re.I):
            name = " ".join(lines[0].split()[:7]) if lines else ""
        if name:
            topics[name] += len(lines)
    l, r = st.columns(2)
    with l, st.container(border=True, key="panel_owners"):
        chart(
            "Task ownership",
            "Total actions per owner across all statuses.",
            dict(owners.most_common()),
            "tasks",
            (TEAL,),
        )
    with r, st.container(border=True, key="panel_topics"):
        chart(
            "Discussion topics",
            "Sentences associated with each topic.",
            dict(topics.most_common()),
            "sentences",
            (SLATE,),
        )
    timeline = segments(a)
    if timeline:
        with st.container(border=True, key="panel_timing"):
            panel_header(
                "Speaker timeline",
                "Select a segment to open its transcript and available recording.",
            )
            with st.container(height=290):
                for i, x in enumerate(timeline):
                    link(
                        f"{x['start']} – {x['end']} · {x['speaker']} · {x['text'][:75]}",
                        "Meeting Insights",
                        f"jump{i}",
                        m["id"],
                        "seek:" + str(i),
                    )
    with st.container(border=True, key="panel_takeaways"):
        panel_header("Follow-up priorities")
        if people:
            text(
                "Highest word count · "
                + ", ".join(k for k, v in people.items() if v == max(people.values()))
                + f" ({max(people.values())} words)"
            )
        loads = Counter(t["owner"] for t in open_tasks if not unassigned(t))
        if loads:
            text(
                "Most open tasks · "
                + ", ".join(k for k, v in loads.items() if v == max(loads.values()))
                + f" ({max(loads.values())})"
            )
        text(
            f"{dates['Overdue']} overdue · {dates['No deadline']} without a deadline · {sum(unassigned(t) for t in open_tasks)} without an owner"
        )
        with st.container(horizontal=True):
            for page in ["Action Items", "Meeting Minutes", "Quality Coach", "Reports"]:
                link(page, page, "analytics" + page, m["id"], width="content")


def waveform(path):
    """Compute a bounded envelope of decoded audio. No user data in a shared cache."""
    import av
    import numpy as np

    peaks = []
    stride = 1
    peak = 0
    frames = 0
    with av.open(str(path)) as stream:
        for frame in stream.decode(audio=0):
            samples = frame.to_ndarray().astype("float32")
            if samples.size:
                peak = max(peak, float(np.max(np.abs(samples))))
            frames += 1
            if frames == stride:
                peaks.append(peak)
                peak = frames = 0
                if len(peaks) >= 1024:
                    peaks = [max(peaks[k : k + 2]) for k in range(0, len(peaks), 2)]
                    stride *= 2
    if frames:
        peaks.append(peak)
    if not peaks:
        raise ValueError("No audio frames")
    limit = max(peaks) or 1
    values = [max(x) for x in np.array_split(peaks, min(180, len(peaks)))]
    return (
        '<div class="audio-peaks" role="img" aria-label="Relative peak audio level in recording order">'
        + "".join(f'<i style="height:{100*x/limit:.2f}%"></i>' for x in values)
        + "</div>"
    )
