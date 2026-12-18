from datetime import date
import requests
from review_tools import review, bars
from memory_search import lookup, answer
from knowledge_base import KnowledgeBase
from editions import select


def test_current_tasks_only():
    t = dict(status="pending", owner="Team", due=None)
    today = date(2026,12,18)
    active, issues = review([t, dict(t,status="done")],today)
    assert active == [t] and len(issues[0][1])==2
    t.update(owner="Anu",due=date(2026,12,17))
    assert "Overdue" in review([t],today)[1][0][1][0]
    t.update(due=date(2026,12,19))
    assert review([t],today)[1]==[]


def test_chart_labels():
    html = bars([("A & B",0), ("<second>",12)],"words")
    assert "0 words" in html and "12 words" in html and "&lt;second&gt;" in html


def test_source_and_ownership(tmp_path):
    kb=KnowledgeBase(str(tmp_path/"a.db"))
    kb.set_actor(3,1)
    a=dict(short_summary="old translation",original_summaries=dict(short_summary="Source"),
           requested_language="Marathi",translation_error="timeout",
           tasks=[dict(task="Email the report",assignee="Ravi",deadline="Friday")])
    mid=kb.save("Launch","",a)
    assert kb.workspace_rows()[0]["short_summary"]=="Source"
    assert select(kb.get(mid)["analysis"],"Original")["short_summary"]=="Source"
    for q,word in [("Who will send the report?", "Ravi"),("When is the report due?", "Friday")]:
        hits,_=lookup(kb,q,mid)
        assert word in answer(q,hits)
    assert not lookup(kb,"cobalt",mid)[0]
    kb.set_actor(4,1)
    assert not lookup(kb,"report",mid)[0]
    kb.close()


def test_offline_fallback(tmp_path,monkeypatch):
    kb=KnowledgeBase(str(tmp_path/"a.db"))
    kb.set_actor(1,1)
    kb.save("Launch","",dict(decisions=["Approved the launch."]))
    def unavailable(*args,**kwargs):
        raise requests.Timeout()
    monkeypatch.setattr("memory_search.requests.post",unavailable)
    hits,method=lookup(kb,"What decisions were made?",endpoint="http://localhost")
    assert "local" in method and hits[0]["evidence"]==["Approved the launch."]
    kb.close()


def test_local_similarity():
    from memory_search import local_rank
    sample = [(1, {}, s) for s in ("Review logo", "Review budget", "Review venue",
                                   "Complete tests", "Review design", "Share costs")]
    ranked = local_rank("budget", sample)
    assert sorted(x[2] for x in ranked) == sorted(x[2] for x in sample)
    assert ranked[0][0] > ranked[-1][0]
