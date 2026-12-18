from datetime import date

from knowledge_base import KnowledgeBase
from meeting_search import task_matches
from memory_search import retrieve


def sample_db(path):
    kb = KnowledgeBase(str(path))
    kb.set_actor(1, 20)
    kb.save("Q1   Plan", "Meeting for review", {
        "short_summary": "Budget check",
        "tasks": [{"task": "Call Maya", "assignee": None, "priority": "high"}],
        "decisions": ["बैठक उद्या होईल"], "risks": [],
        "timestamp": "2026-12-11T11:00:00",
    })
    return kb


def test_unicode_and_scope(tmp_path):
    kb = sample_db(tmp_path / "test.db")
    assert kb.search("q", field="Title")
    assert kb.search("Q1 Plan")[0]["matched_field"] == "Title"
    assert not kb.search("review", field="Title")
    assert kb.search("review", field="Transcript")
    assert kb.search("maya")[0]["matched_field"] == "Actions"
    assert kb.search("उद्या")[0]["matched_field"] == "Decisions"
    assert kb.search("budget")[0]["matched_field"] == "Summary"
    assert not kb.search("%") and not kb.search("_") and not kb.search("   ")
    assert "उद्या" in retrieve(kb, "उद्या")[0]["evidence"][0]
    kb.set_actor(2, 20)
    assert not kb.search("Q1") and not retrieve(kb, "उद्या")
    kb.set_actor()
    assert not kb.search("Q1") and not kb.list_meetings()
    kb.close()


def test_single_query(tmp_path):
    kb = sample_db(tmp_path / "test.db")
    kb.save("Review", "review", {"tasks": []})
    log = []
    kb._get_conn().set_trace_callback(log.append)
    assert len(kb.search("review")) == 2
    assert sum(line.startswith("SELECT") for line in log) == 1
    kb.close()


def test_task_terms():
    t = dict(meeting="Design brief", owner="Ravi", task="Send report",
             priority="high", status="in progress", raw={}, due=date(2026,12,11))
    ref = date(2026,12,12)
    assert task_matches(t, "Ravi high overdue", "", ref)
    assert task_matches(t, "in progress 2026-12-11", "", ref)
    assert not task_matches(t, "low", "", ref)
    t["status"] = "done"
    assert task_matches(t, "completed", "", ref)
    assert not task_matches(t, "overdue", "", ref)


def test_devanagari_speaker():
    from transcription_engine import TranscriptionEngine
    result = TranscriptionEngine.parse_speaker_turns("दीक्षा: काम पूर्ण झाले आहे.")
    assert result[0]["speaker"] == "दीक्षा"
