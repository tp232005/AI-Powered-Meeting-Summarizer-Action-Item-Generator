from datetime import date, time
from itertools import groupby
import streamlit as st
from meeting_search import normalize
from workspace import text, due_label, link, unassigned, go
from work_data import uid, mutate, rank, bucket, now
from task_quality import reviewable_task

STATUS = {"pending": "Pending", "in progress": "In progress", "done": "Completed"}
PRIORITY = ["critical", "high", "medium", "low"]
S = st.session_state


def save(kb, mid, changes, t=None):
    kb.set_actor(S.current_user["id"], S.current_user["organization_id"])
    try:
        mutate(kb, mid, changes, t)
    except ValueError as err:
        st.error(str(err))
        return
    S.pop("history", None)
    if changes is None:
        S.focus = None
    S.flash = "Task saved." if changes else "Task deleted."
    st.rerun()


@st.dialog("Task details", width="large")
def editor(kb, rows, mid=None, t=None, due=None):
    raw = t["raw"] if t else {}
    options = {
        None: "Standalone",
        **{m["id"]: f"{m['title']} · #{m['id']}" for m in rows},
    }
    with st.form("edit_" + (uid(t) if t else "create"), border=False):
        title = st.text_input("Task title", raw.get("task", ""), max_chars=500)
        desc = st.text_area("Description", raw.get("description", ""), height=80)
        a, b = st.columns(2)
        target = a.selectbox(
            "Related meeting",
            list(options),
            index=list(options).index(mid),
            format_func=options.get,
            disabled=t is not None,
            help="A saved task stays with its original meeting to preserve the activity history.",
        )
        owner = b.text_input("Assigned person", raw.get("assignee", ""))
        pr = a.selectbox(
            "Priority",
            PRIORITY,
            index=PRIORITY.index(t["priority"]) if t else 2,
            format_func=str.title,
        )
        status = b.selectbox(
            "Status",
            list(STATUS),
            index=list(STATUS).index(t["status"]) if t else 0,
            format_func=STATUS.get,
        )
        deadline = a.date_input(
            "Deadline", value=t["due"] if t else due, format="DD/MM/YYYY"
        )
        clock = b.time_input(
            "Deadline time",
            value=time.fromisoformat(raw["due_time"]) if raw.get("due_time") else None,
        )
        reminders = {
            None: "Off",
            0: "At deadline",
            60: "One hour before",
            1440: "One day before",
        }
        remind = st.selectbox(
            "Reminder",
            list(reminders),
            index=list(reminders).index(raw.get("workspace_reminder")),
            format_func=reminders.get,
            help="In-app notifications. Dates without a time use 09:00 IST.",
        )
        notes = st.text_area("Notes", raw.get("notes", ""), height=70)
        with st.container(horizontal=True):
            submit = st.form_submit_button("Save task", type="primary")
            if st.form_submit_button("Cancel"):
                st.rerun()
        if submit:
            if not deadline and (clock or remind is not None):
                st.error("Select a date for this time or reminder.")
                return
            iso = deadline.isoformat() if deadline else None
            save(
                kb,
                target,
                dict(
                    task=title.strip(),
                    description=desc.strip(),
                    assignee=owner.strip() or "Team",
                    priority=pr,
                    status=status,
                    deadline=iso or "Not specified",
                    due_date=iso,
                    due_time=clock.strftime("%H:%M") if clock else None,
                    workspace_reminder=remind,
                    notes=notes.strip(),
                ),
                t,
            )


@st.dialog("Delete task?")
def remove(kb, t):
    text(t["task"], "title")
    st.caption("The meeting and transcript will be kept.")
    if st.button("Delete task", type="primary"):
        save(kb, t["mid"], None, t)
    if st.button("Cancel"):
        st.rerun()


def create(kb, rows, key, mid=None, due=None):
    if st.button("New task", icon=":material/add:", key="new_" + key):
        editor(kb, rows, mid, due=due)


def controls(kb, rows, t, prefix):
    k = prefix + uid(t)
    with st.container(horizontal=True):
        done = t["status"] == "done"
        if st.button(
            "Reopen" if done else "Complete",
            key="done" + k,
            icon=":material/check_circle:" if not done else ":material/undo:",
        ):
            save(kb, t["mid"], dict(status="pending" if done else "done"), t)
        if st.button("Edit", key="edit" + k):
            editor(kb, rows, t["mid"], t)
        if st.button("Delete", key="del" + k, type="tertiary"):
            remove(kb, t)


def task_match(q, t):
    r = t["raw"]
    matches = []
    for i, (field, v) in enumerate(
        [
            ("Task", t["task"]),
            ("Owner", t["owner"]),
            ("Meeting", t["meeting"]),
            ("Description", r.get("description")),
            ("Notes", r.get("notes")),
            ("Priority", t["priority"]),
            ("Status", STATUS[t["status"]]),
            ("Deadline", str(t["due"] or "")),
        ]
    ):
        n = rank(q, v, i > 1)
        if n is not None:
            matches.append((n + 4 * i, field))
    return min(matches, default=None)


def passes(t, f, user, today):
    if f.get("Meeting") is not None and f["Meeting"] != t["mid"]:
        return False
    owner = f.get("Owner", "All")
    if owner == "Assigned to me":
        if normalize(t["owner"]) not in {normalize(user[k]) for k in ("name", "email")}:
            return False
    elif owner == "Unassigned":
        if not unassigned(t):
            return False
    elif owner != "All" and owner != t["owner"]:
        return False
    if f.get("Priority", "All") not in ("All", t["priority"]):
        return False
    status = f.get("Status", "All")
    if status not in ("All", t["status"]) and not (
        status == "Open" and t["status"] != "done"
    ):
        return False
    deadline = f.get("Deadline", "All")
    return deadline == "All" or (t["status"] != "done" and deadline == bucket(t, today))


def reset(prefix):
    if prefix == "gf":
        S.home_query = ""
        S.home_scope = "All"
    if prefix == "bf":
        S.last_query = ""
        S.focus = None
    for k in list(S):
        if k.startswith(prefix + "_"):
            del S[k]
    S["board_filters" if prefix == "bf" else "global_filters"] = {}


def drop_filter(name, prefix, k):
    S[name].pop(k, None)
    S.pop(prefix + "_" + k, None)


def filters(rows, ts, prefix, scope="All"):
    name = "board_filters" if prefix == "bf" else "global_filters"
    saved = S.setdefault(name, {})
    choice = {
        None: "All meetings",
        **{r["id"]: f"{r['title']} · #{r['id']}" for r in rows},
    }
    opts = {
        "Meeting": list(choice),
        "Owner": [
            "All",
            "Assigned to me",
            "Unassigned",
            *sorted({t["owner"] for t in ts if not unassigned(t)}),
        ],
        "Priority": ["All", *PRIORITY],
        "Status": ["All", "Open", *STATUS],
        "Deadline": ["All", "Overdue", "Today", "Upcoming", "No deadline"],
    }
    if prefix != "bf":
        opts["Input"] = ["All", "Text", "Audio", "Video"]
        if scope not in ("All", "Tasks"):
            opts = {k: opts[k] for k in ("Meeting", "Input")}
        if scope in ("All", "Meetings"):
            opts.update(Transcript=["Off", "On"], Summary=["Off", "On"])
        saved = {k: v for k, v in saved.items() if k in opts}
    for k, v in opts.items():
        if saved.get(k) not in v:
            saved.pop(k, None)
    with st.expander("Advanced filters"):
        with st.form(prefix + "form", border=False):
            cols = st.columns(2)
            values = {}
            for i, (k, v) in enumerate(opts.items()):
                values[k] = cols[i % 2].selectbox(
                    k,
                    v,
                    index=v.index(saved.get(k, v[0])),
                    format_func=(
                        choice.get
                        if k == "Meeting"
                        else lambda x: STATUS.get(x, x.capitalize())
                    ),
                    key=prefix + "_" + k,
                )
            if st.form_submit_button("Apply filters", type="primary"):
                S[name] = saved = values
    if not (
        S.get(prefix + "_search")
        or S.get(prefix + "_query")
        or scope != "All"
        or any(v not in ("All", "Off", None) for v in saved.values())
    ):
        return saved
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Clear all",
            key=prefix + "clear",
            on_click=reset,
            args=(prefix,),
            type="tertiary",
        )
        for k, v in saved.items():
            if v not in ("All", "Off", None):
                st.button(
                    f"{k} · {choice[v] if k=='Meeting' else STATUS.get(v,v)} ×",
                    key=prefix + "drop" + k,
                    on_click=drop_filter,
                    args=(name, prefix, k),
                )
    return saved


def review_extracted_tasks(kb, ts):
    candidates = [t for t in ts if reviewable_task(t)]
    if not candidates:
        return
    with st.expander(f"Review vague extracted tasks ({len(candidates)})"):
        st.caption("These look like status estimates without a specific action. Select only incorrect entries. Valid repeated tasks in different meetings are kept.")
        with st.form("review_vague_tasks"):
            selected = [t for t in candidates if st.checkbox(
                f"{t['meeting']} · #{t['mid']} · {t['task']}", key="vague_" + uid(t))]
            submit = st.form_submit_button("Remove selected tasks", type="primary")
        if submit and selected:
            removed = 0
            errors = []
            for t in sorted(selected, key=lambda t: (t["mid"], -t["idx"])):
                try:
                    mutate(kb, t["mid"], None, t)
                    removed += 1
                except ValueError as exc:
                    errors.append(str(exc))
            S.pop("history", None)
            S.flash = f"Removed {removed} selected tasks." + (" Some tasks changed; review again." if errors else "")
            st.rerun()


def board(kb, rows, ts, user, today):
    if str(S.get("focus")).startswith("task-"):
        target = S.focus[5:]
        if st.button("All tasks"):
            S.focus = None
            st.rerun()
        item = next((t for t in ts if uid(t) == target), None)
        if not item:
            st.info("Task no longer available.")
            return
        with st.container(border=True):
            text(item["task"], "title")
            text(
                " · ".join(
                    [
                        item["meeting"],
                        item["owner"],
                        item["priority"].title(),
                        STATUS[item["status"]],
                        due_label(item),
                    ]
                ),
                "meta",
            )
            for field in ("description", "notes"):
                if item["raw"].get(field):
                    text(item["raw"][field])
            controls(kb, rows, item, "focus")
        return
    review_extracted_tasks(kb, ts)
    a, b = st.columns([4, 1], vertical_alignment="bottom")
    q = a.text_input(
        "Search tasks",
        value=S.get("last_query", ""),
        placeholder="Task, owner, meeting, notes or deadline",
        key="bf_query",
    )
    S.last_query = q
    with b:
        create(kb, rows, "board")
    f = filters(rows, ts, "bf")
    matches = [(task_match(q, t), t) for t in ts if passes(t, f, user, today)]
    matches = sorted(
        [(hit, t) for hit, t in matches if hit],
        key=lambda x: (x[0], x[1]["status"] == "done", x[1]["due"] or date.max),
    )
    groups = {
        "List": lambda t: "",
        "Meeting": lambda t: t["meeting"] + (f" · #{t['mid']}" if t["mid"] else ""),
        "Status": lambda t: STATUS[t["status"]],
        "Assignee": lambda t: t["owner"],
        "Deadline": lambda t: str(t["due"] or "No deadline"),
    }
    group = st.radio("Group by", list(groups), horizontal=True)
    key = lambda x: groups[group](x[1])
    st.caption(
        f"{len(matches)} results · {sum(t['status']=='done' for _,t in matches)} completed"
    )
    if not matches:
        st.info("No matching tasks. Clear filters or create a task.")
    for g, items in groupby(sorted(matches, key=key), key):
        if g:
            text(g, "title")
        for hit, t in items:
            with st.container(border=True, key="panel_work_" + uid(t)):
                text(t["task"], "title")
                r = t["raw"]
                source = "Manual" if r.get("source") == "manual" else "Extracted"
                text(
                    " · ".join(
                        [
                            STATUS[t["status"]],
                            t["priority"].title(),
                            t["owner"],
                            due_label(t) + " " + (r.get("due_time") or ""),
                            source,
                        ]
                        + (["Matched " + hit[1]] if q else [])
                    ),
                    "meta",
                )
                if t["mid"]:
                    link(
                        t["meeting"],
                        "Meeting Minutes",
                        "mt" + uid(t),
                        t["mid"],
                        "Action Items",
                        width="content",
                    )
                for field in ("description", "notes"):
                    if r.get(field):
                        text(r[field])
                controls(kb, rows, t, "board")
