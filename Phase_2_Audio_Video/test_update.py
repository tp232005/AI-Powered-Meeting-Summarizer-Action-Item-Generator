from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import json
import pytest
from calendar_manager import CalendarManager
from deadlines import resolve
from enrichment import finalize
from llm_engine import OllamaEngine
from knowledge_base import KnowledgeBase
from memory_search import retrieve
from nlp_engine import MeetingAnalyzer
from report_generator import ReportGenerator
from transcription_engine import TranscriptionEngine

REF = datetime(2026,12,16,11,30)
ROOT = Path(__file__).parent

@pytest.mark.parametrize("text,date", [
    ("Friday",18),("tomorrow",17),("25 December 2026",25),("25th December 2026",25),
    ("2026-12-25",25),("15/12/2026",15),("by Wednesday afternoon",16)])
def test_deadlines(text,date):
    assert resolve(text,REF)==datetime(2026,12,date)

def test_unknown_dates_are_not_today():
    assert resolve("whenever possible",REF) is None
    data = dict(timestamp=REF.isoformat(),tasks=[dict(task="Prepare report",deadline="Friday"),dict(task="TBD",deadline="Unknown")])
    ics=ReportGenerator.generate_ics(data)
    assert ics.count("BEGIN:VEVENT")==1 and "DTSTART;VALUE=DATE:20261218" in ics

def test_calendar_parallel(tmp_path):
    db=str(tmp_path/"c.db")
    managers=[CalendarManager(db),CalendarManager(db)]
    sync=Barrier(2)
    def run(i):
        m=managers[i]
        m.set_actor(i,1)
        m.create_event(f"Private {i}","2026-12-16","12:00",reminder_minutes=60)
        sync.wait(timeout=10)
        assert [event["title"] for event in m.active_reminders(REF)]==[f"Private {i}"]
        assert not m.active_reminders(REF.replace(hour=9))
        first=m.export_ics()
        assert "TRIGGER:-PT60M" in first and "BEGIN:VALARM" in first
        assert first.split("UID:")[1].splitlines()[0]==m.export_ics().split("UID:")[1].splitlines()[0]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run,range(2)))

def test_natural_tasks():
    a=MeetingAnalyzer()
    result=a.analyze("Diksha: Rahul will prepare the final report by 25 December 2026. We agreed to release the new dashboard next week.")
    finalize(result,a,"",REF)
    task=result["tasks"][0]
    assert task["assignee"]=="Rahul" and task["due_date"]=="2026-12-25"
    demo=next((ROOT/"samples/demo_meetings").glob("01*.txt")).read_text(encoding="utf8")
    result=a.analyze(demo)
    assert result["stats"]["speaker_count"]==3
    assert [t["assignee"] for t in result["tasks"]]==["Priya","Omar","Omar","Priya","Hana","Hana"]

def test_summary_and_aggregate():
    a=MeetingAnalyzer()
    text=("Priya: I will prepare the project report by Friday.\nRahul: We agreed to deliver the software on time.\n"*125)+"Hana: I will email everyone tomorrow."
    full=a.analyze(text,2)
    split=a.analyze_hierarchical(text,summary_len=5)
    assert split["source_chunk_count"]>1 and split["stats"]==full["stats"]
    assert split["participants"]==full["participants"]
    assert split["sentiment"]==full["sentiment"]
    assert any(t["assignee"]=="Hana" for t in split["tasks"])
    assert len(a.analyze(text[:490],5)["short_summary"])>len(full["short_summary"])

def test_llm_once(monkeypatch):
    calls=[]
    engine=OllamaEngine()
    def fake(*args,**kwargs):
        calls.append(1)
        return json.dumps(dict(summary="Review",tasks=[dict(task="Contact Anu before Friday",assignee="Ravi",deadline="Friday"),None,dict(task="Invent missing work")]))
    monkeypatch.setattr(engine,"_generate",fake)
    text="Ravi: Contact Anu before Friday. The team discussed staffing and planning."
    a=MeetingAnalyzer()
    r=a.analyze(text)
    finalize(r,a,text,REF,engine.generate_structured_analysis(text))
    assert len(calls)==1 and len(r["tasks"])==1 and r["tasks"][0]["due_date"]=="2026-12-18"
    monkeypatch.setattr(engine,"_generate",lambda *args,**kwargs:"bad json")
    assert engine.generate_structured_analysis(text)=={}

def test_detect_language():
    detect=TranscriptionEngine.detect_language
    assert detect("OK")["code"]=="und"
    assert detect("आज आपण आपल्या प्रकल्पाच्या कामावर चर्चा करणार आहोत. उद्या सर्वांनी आपले काम पूर्ण करावे.")["code"]!="en"
    assert detect("We have a meeting today. आज आपण आपल्या प्रकल्पाची चर्चा करणार आहोत.")["code"]=="mul"

def test_diarized_offsets(tmp_path,monkeypatch):
    engine=TranscriptionEngine()
    path=tmp_path/"test.wav"
    path.write_bytes(b"test")
    monkeypatch.setattr(engine,"_has_openai_api_key",lambda:True)
    monkeypatch.setattr(engine,"_estimate_duration",lambda p:300)
    monkeypatch.setattr(engine,"_segment_audio_file",lambda p,d:[p,p])
    monkeypatch.setattr(engine,"_diarize",lambda p:[(2,4,"A","I will call tomorrow."),(6,9,"B","Great.")])
    result=engine.transcribe_file_detailed(str(path),diarize=True)
    assert result["segments"][2]["start"]=="00:03:02"
    assert result["segments"][0]["speaker"]!=result["segments"][2]["speaker"]
    assert result["transcript"].startswith("Speaker 1 A:")

def test_memory_limits_and_isolation(tmp_path):
    kb=KnowledgeBase(str(tmp_path/"m.db"))
    kb.set_actor(1,1)
    r=dict(timestamp=REF.isoformat(),tasks=[],decisions=[],stats={},sentiment={},productivity_score={})
    mid=kb.save("Archived","meeting "*180+"blueprint and easels",r)
    for i in range(102):
        kb.save(str(i),"Other meeting",r)
    assert "easels" in retrieve(kb,"easels")[0]["evidence"][0]
    kb.set_actor(2,1)
    assert retrieve(kb,"easels",meeting_id=mid)==[]
    kb.close()

def test_semantic_mock(monkeypatch):
    pytest.importorskip("faiss")
    from memory_search import semantic_scores
    class Reply:
        def raise_for_status(self): pass
        def json(self): return {"embeddings":[[1,0],[0,1],[1,0]]}
    monkeypatch.setattr("memory_search.requests.post",lambda *a,**kw:Reply())
    assert semantic_scores(["car","food","vehicle"],"http://localhost","mock").tolist()==[0,1]
