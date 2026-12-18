from datetime import date, timedelta
import pytest
from knowledge_base import KnowledgeBase
from work_data import personal, mutate, standalone, uid, now, rank, demo
from workspace import tasks
from memory_search import lookup
from home_view import notices
from action_board import passes, task_match
from report_generator import ReportGenerator
from meeting_charts import segments


@pytest.fixture
def db(tmp_path):
    kb = KnowledgeBase(str(tmp_path / "test.db"))
    kb.set_actor(1, 1)
    yield kb
    kb.close()


def test_actor_private_and_backup(db, tmp_path):
    assert personal(db) == {}
    assert list(tmp_path.glob("*.bak"))
    mutate(db, None, {"task": "Follow up"})
    personal(db, lambda d: d.update(read=["x"]))
    db.close()
    assert standalone(personal(db))[0]["task"] == "Follow up"
    for actor in ((2, 1), (1, 2)):
        db.set_actor(*actor)
        assert personal(db) == {}
    db.set_actor()
    with pytest.raises(PermissionError):
        personal(db)


def test_meeting_changes(db):
    mid = db.save("Project", "Source", dict(tasks=[dict(task="A"), dict(task="B")]))
    get = lambda: list(tasks(db.workspace_rows()))
    a, b = get()
    mutate(db, mid, None, a)
    assert uid(get()[0]) == uid(b)
    with pytest.raises(ValueError):
        mutate(db, mid, {"status": "done"}, a)
    mutate(
        db,
        mid,
        dict(
            task="Publish plan",
            assignee="Priya",
            deadline="2021-01-01",
            due_date="2021-01-01",
            due_time="10:00",
            status="pending",
            priority="high",
        ),
    )
    assert db.workspace_rows()[0]["tasks_count"] == 2
    with pytest.raises(ValueError):
        mutate(
            db, mid, dict(task="Publish plan", assignee="Priya", due_date="2021-01-01")
        )
    assert lookup(db, "Which tasks are overdue?", mid)[0]
    t = get()[-1]
    mutate(db, mid, dict(status="done"), t)
    with pytest.raises(ValueError):
        mutate(db, mid, None, t)
    assert not lookup(db, "Which tasks are overdue?", mid)[0]
    db.close()
    m = db.get(mid)
    assert m["transcript"] == "Source"
    for fmt in ("html", "markdown", "email", "ics"):
        assert "done" in getattr(ReportGenerator, "generate_" + fmt)(m["analysis"])
    assert "DTSTART:20210101T043000Z" in ReportGenerator.generate_ics(m["analysis"])
    mutate(db, mid, dict(status="pending"), get()[-1])
    db.set_actor(2, 1)
    assert not db.workspace_rows()
    with pytest.raises(ValueError):
        mutate(db, mid, dict(task="Bad"))
    db.set_actor(1, 1)
    mutate(db, mid, None, get()[-1])
    assert db.workspace_rows()[0]["tasks_count"] == 1


def test_matching_and_filters(db):
    assert rank("  pRoJect  ", "Project") == 0
    assert rank("म", "मराठी") == 1 and rank("हि", "हिन्दी") == 1
    assert rank("p", "Sample") is None and rank("p", "Plan", True) is None
    d = now().date()
    mutate(
        db,
        None,
        dict(
            task="Plan",
            assignee="Ravi",
            priority="high",
            due_date=str(d - timedelta(days=2)),
            description="account security",
        ),
    )
    t = standalone(personal(db))[0]
    assert task_match("security", t)[1] == "Description"
    f = dict(Owner="Assigned to me", Priority="high", Deadline="Overdue")
    user = dict(name="Ravi", email="x")
    assert passes(t, f, user, d)
    assert not passes(dict(t, status="done"), f, user, d)
    assert len(list(notices([], [t], [], now()))) == 1


def test_demo_scoped(db):
    class Analyzer:
        def analyze_hierarchical(self, txt, summary_len):
            return dict(tasks=[], short_summary=txt[:45])

    real = db.save("Real", "Original", {})
    demo(db, Analyzer())
    demo(db, Analyzer())
    assert len(db.workspace_rows()) == 6
    for m in db.workspace_rows():
        if m["demo"]:
            rec = db.get(m["id"])
            assert rec["date"] < rec["analysis"]["imported_at"]
            db.delete(m["id"])
    assert db.get(real)["transcript"] == "Original"


def test_timestamp_filter():
    segs = [
        dict(start="00:00:00", end="00:00:00"),
        dict(start="00:00:05", end="00:00:07"),
    ]
    assert segments(dict(timing=True, transcript_segments=segs)) == segs[1:]
    assert not segments(dict(transcript_segments=segs))


def test_task_lifecycle_two_meetings(db):
    from review_tools import review
    from work_data import bucket

    today = now().date()
    past = str(today - timedelta(days=3))
    one = db.save("Same name", "First", dict(tasks=[]))
    two = db.save("Same name", "Second", dict(tasks=[]))
    mutate(
        db,
        one,
        dict(
            task="Review UI mockup",
            assignee="Priya",
            priority="critical",
            status="pending",
            due_date=past,
            deadline=past,
        ),
    )
    rows = db.workspace_rows()
    items = list(tasks(rows))
    assert (
        len(items) == 1
        and items[0]["mid"] == one
        and bucket(items[0], today) == "Overdue"
    )
    assert not list(tasks([m for m in rows if m["id"] == two]))
    assert review(items, today)[1]
    assert not lookup(db, "Review UI mockup", two)[0]
    mutate(
        db,
        one,
        dict(assignee="Maya", due_date=str(today), deadline=str(today)),
        items[0],
    )
    new = list(tasks(db.workspace_rows()))[0]
    assert new["owner"] == "Maya" and new["due"] == today
    assert lookup(db, "What tasks are assigned to Maya?", one)[0]
    assert "Due today" in list(notices([], [new], [], now()))[0][1]
    mutate(db, one, dict(status="done"), new)
    db.close()
    completed = list(tasks(db.workspace_rows()))
    assert review(completed, today) == ([], [])
    assert "done" in ReportGenerator.generate_markdown(db.get(one)["analysis"])
    assert not [t for t in completed if t["status"] != "done"]
    mutate(db, one, None, completed[0])
    assert not list(tasks(db.workspace_rows()))
    assert all(m["tasks_count"] == 0 for m in db.workspace_rows())


def test_event_and_settings(db):
    from calendar_manager import CalendarManager

    calendar = CalendarManager(db.db_path)
    calendar.set_actor(1, 1)
    eid = calendar.create_event("Project review", "2026-11-15", "10:30")
    calendar.edit_event(
        eid, "Project rehearsal", "2026-11-16", "12:40", "Room 2", "Asha", 60
    )
    assert calendar.list_events()[0]["event_date"] == "2026-11-16"
    assert "Project rehearsal" in calendar.export_ics()
    assert calendar.delete_event(eid)
    personal(db, lambda d: d.update(preferences=dict(length=8)))
    db.close()
    assert personal(db)["preferences"]["length"] == 8
