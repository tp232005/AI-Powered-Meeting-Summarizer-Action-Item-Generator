"""Scoped personal state and task operations. Meeting tasks remain in analysis."""

import json
import sqlite3
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from meeting_search import normalize
from workspace import tasks

IST = timezone(timedelta(hours=5, minutes=30))


def now():
    return datetime.now(IST)


def personal(kb, change=None):
    where, params = kb._scope()
    if len(params) != 2 or None in params:
        raise PermissionError("Sign in first.")
    db = kb._get_conn()
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='personal_workspace'"
    ).fetchone():
        if Path(kb.db_path).is_file():
            path = Path(
                str(kb.db_path) + ".before-workspace-" + uuid.uuid4().hex[:10] + ".bak"
            )
            dest = sqlite3.connect(path)
            try:
                db.backup(dest)
            finally:
                dest.close()
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS personal_workspace(
                user_id INTEGER, organization_id INTEGER, state TEXT NOT NULL,
                PRIMARY KEY(user_id, organization_id))""")
    with db:
        if change:
            db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT state FROM personal_workspace" + where, params
        ).fetchone()
        data = json.loads(row[0]) if row else {}
        if change:
            change(data)
            db.execute(
                "INSERT OR REPLACE INTO personal_workspace VALUES(?,?,?)",
                (*params, json.dumps(data, ensure_ascii=False)),
            )
        return data


def task_id(mid, i, raw):
    return (
        raw.get("workspace_id")
        or uuid.uuid5(uuid.NAMESPACE_URL, f"{mid}/{i}/{raw.get('task')}").hex
    )


def uid(t):
    return task_id(t["mid"], t["idx"], t["raw"])


def standalone(state):
    return list(
        tasks(
            [
                dict(
                    id=None,
                    title="Standalone",
                    date=now().isoformat(),
                    items=state.get("tasks", []),
                )
            ]
        )
    )


def mutate(kb, mid, changes, previous=None):
    def apply(data):
        items = data.setdefault("tasks", [])
        key = uid(previous) if previous else uuid.uuid4().hex
        ids = [task_id(mid, i, v) for i, v in enumerate(items)]
        if previous and (
            mid != previous["mid"]
            or key not in ids
            or items[ids.index(key)] != previous["raw"]
        ):
            raise ValueError("This task changed. Refresh before editing again.")
        for v, k in zip(items, ids):
            v["workspace_id"] = k
        stamp = now().isoformat()
        if previous:
            item = items[ids.index(key)]
            item.setdefault("original_task", item.get("task"))
        else:
            item = dict(workspace_id=key, source="manual", created_at=stamp)
            items.append(item)
        action = "Created" if not previous else "Edited"
        if changes is None:
            if not previous:
                raise ValueError("Select a task.")
            items.remove(item)
            action = "Deleted"
        else:
            if (
                "status" in changes
                and previous
                and changes["status"] != previous["status"]
            ):
                action = (
                    "Completed"
                    if changes["status"] == "done"
                    else "Reopened" if previous["status"] == "done" else "Updated"
                )
            item.update(changes, updated_at=stamp)
            if any(
                v is not item
                and normalize(v.get("task")) == normalize(item["task"])
                and normalize(v.get("assignee")) == normalize(item.get("assignee"))
                and v.get("due_date") == item.get("due_date")
                for v in items
            ) and (not previous or "task" in changes):
                raise ValueError(
                    "This task already exists for that owner and deadline."
                )
            if not item.get("task", "").strip():
                raise ValueError("Enter a task title.")
            if action == "Completed" or (not previous and item.get("status") == "done"):
                item["completed_at"] = stamp
            elif item.get("status") != "done":
                item.pop("completed_at", None)
        data.setdefault("activity", []).append(
            dict(at=stamp, action=action, title=item["task"], key=key)
        )

    if mid is None:
        personal(kb, apply)
    else:
        kb.edit_analysis(mid, apply)


def bucket(t, today):
    due = t["due"]
    return (
        "No deadline"
        if not due
        else "Overdue" if due < today else "Today" if due == today else "Upcoming"
    )


def rank(query, value, content=False):
    q, v = normalize(query), normalize(value)
    if not q:
        return 0
    if len(q) == 1 and content:
        return None
    if v == q:
        return 0
    if v.startswith(q):
        return 1
    if any(w.startswith(q) for w in v.split()):
        return 2
    if len(q) > 1 and q in v:
        return 3
    return None


def demo(kb, analyzer):
    from enrichment import finalize

    topics = [
        (
            "Project Requirements Discussion",
            "support text and audio uploads",
            "draft the acceptance criteria",
            "review the upload limits",
            "large recordings may exceed the storage limit",
        ),
        (
            "Database and Authentication Review",
            "isolate each user's meeting records",
            "test account isolation",
            "document the backup process",
            "shared sessions may expose private notes",
        ),
        (
            "Speech-to-Text Integration Meeting",
            "use local transcription by default",
            "measure transcription latency",
            "test noisy audio samples",
            "background noise may obscure speaker names",
        ),
        (
            "NLP and Summarization Evaluation",
            "evaluate summaries against human notes",
            "label the reference decisions",
            "verify the extracted owners",
            "short transcripts may omit useful context",
        ),
        (
            "Final Project Testing and UI Review",
            "keep the dashboard focused on tasks",
            "check the mobile layout",
            "verify the exported minutes",
            "long titles may hide the deadline",
        ),
    ]
    today = now().date()
    existing = {m["demo"] for m in kb.workspace_rows()}
    for i, (title, choice, first, second, risk) in enumerate(topics):
        key = f"meetmind-example-{i+1}"
        if key in existing:
            continue
        year, month = divmod(today.year * 12 + today.month - 1 - 5 + i, 12)
        when = datetime(year, month + 1, 10 + i, 10, 30)
        transcript = f"""Asha: Welcome to our {title.lower()}. We need to agree on the acceptance test before the next build.
Ravi: The main risk is that {risk}. Can we check this on two devices?
Asha: Yes. We decided to {choice}.
Priya: I will {first} by {(when+timedelta(days=3)):%B %d, %Y}.
Ravi: I will {second} by {(when+timedelta(days=5)):%B %d, %Y}.
Asha: Please attach the results to the review notes. We will compare the evidence at our next check-in and decide whether to release the build."""
        result = analyzer.analyze_hierarchical(transcript, summary_len=5)
        if "error" in result:
            raise ValueError(result["error"])
        finalize(result, analyzer, transcript, when)
        result.update(demo_key=key, imported_at=now().isoformat(), analysis_mode="text")
        kb.save("[Demo] " + title, transcript, result)
