from datetime import date, datetime
import json
import pytest
from calendar_manager import CalendarManager
from knowledge_base import KnowledgeBase
from report_generator import ReportGenerator
from workspace import tasks, minutes_export
import editions

EN = "The team will send the final project report on 25 December."
HI = "टीम 25 दिसंबर को अंतिम परियोजना रिपोर्ट भेजेगी।"
MR = "संघ 25 डिसेंबर रोजी प्रकल्पाचा अंतिम अहवाल पाठवेल."


class Translator:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def is_available(self):
        return True

    def _generate(self, prompt, system, **kwargs):
        self.calls += 1
        return json.dumps({k: self.value for k in json.loads(prompt)})


def analysis(line):
    return dict(
        timestamp="2026-12-16T12:00:00",
        short_summary=line,
        detailed_summary=line,
        llm_summary=line,
        bullet_points=[line],
        decisions=[line],
        stats={"estimated_duration": 2},
        sentiment={},
        productivity_score={},
        tasks=[
            dict(
                task="Send report",
                assignee="Team",
                priority="low",
                status="pending",
                deadline="Friday",
            )
        ],
    )


@pytest.mark.parametrize(
    "source,target,expected",
    [(EN, "Marathi", MR), (EN, "Hindi", HI), (MR, "English", EN), (HI, "Marathi", MR)],
)
def test_versions(source, target, expected, tmp_path):
    kb = KnowledgeBase(str(tmp_path / "db"))
    kb.set_actor(1, 1)
    a = analysis(source)
    engine = Translator(expected)
    editions.prepare(a, target, engine)
    editions.activate(a, target)
    mid = kb.save("Project", source, a)
    kb.close()
    record = kb.get(mid)
    assert record["transcript"] == source
    view = record["analysis"]
    assert (
        view["short_summary"]
        == view["detailed_summary"]
        == view["llm_summary"]
        == expected
    )
    assert view["bullet_points"] == [expected]
    assert editions.select(view, "Original")["short_summary"] == source
    assert expected in ReportGenerator.generate_markdown(view)
    assert expected in ReportGenerator.generate_html(view)
    assert expected in minutes_export("Project", view)
    editions.prepare(view, target, engine)
    assert engine.calls == 1
    kb.close()


@pytest.mark.parametrize("bad", [EN, HI, MR.replace("25", "24"), ""])
def test_wrong_language_or_number(bad):
    a = analysis(EN)
    with pytest.raises(editions.TranslationError):
        editions.prepare(a, "Marathi", Translator(bad))
    assert a["short_summary"] == EN and not editions.select(a, "Marathi")


def test_edit_and_ownership(tmp_path):
    kb = KnowledgeBase(str(tmp_path / "db"))
    kb.set_actor(1, 1)
    a = analysis(EN)
    mid = kb.save("Project", EN, a)
    before = a["tasks"][0]
    assert list(tasks(kb.workspace_rows()))[0]["due"] == date(2026, 12, 18)
    after = dict(
        before,
        assignee="Ravi",
        status="done",
        deadline="2026-12-25",
        due_date="2026-12-25",
    )
    kb.change_task(mid, 0, after, before)
    assert list(tasks(kb.workspace_rows()))[0]["owner"] == "Ravi"
    with pytest.raises(ValueError):
        kb.change_task(mid, 0, before, before)
    kb.set_actor(2, 1)
    assert not kb.workspace_rows()
    with pytest.raises(ValueError):
        kb.change_task(mid, 0, before, after)
    kb.close()


def test_event_edit(tmp_path):
    c = CalendarManager(str(tmp_path / "c.db"))
    c.set_actor(1, 1)
    eid = c.create_event("Test", "2026-12-16", "12:00")
    args = (eid, "New date", "2027-01-01", "10:00", "", "Team", 60)
    c.edit_event(*args)
    assert c.active_reminders(datetime(2027, 1, 1, 9, 15))[0]["title"] == "New date"
    assert "TRIGGER:-PT60M" in c.export_ics()
    c.set_actor(2, 1)
    with pytest.raises(ValueError):
        c.edit_event(*args)


def test_indic_text():
    from nlp_engine import MeetingAnalyzer

    analyzer = MeetingAnalyzer()
    for source in [
        "प्रिया: मी उद्या अहवाल पाठवणार आहे।\nराहुल: आज आपण प्रकल्पाबद्दल चर्चा करणार आहोत।",
        "प्रिया: हम इस सप्ताह परियोजना पर काम करेंगे।\nराहुल: राहुल शुक्रवार तक अंतिम रिपोर्ट भेजेगा।",
    ]:
        a = analyzer.analyze(source)
        assert a["stats"]["speaker_count"] == 2
        assert a["stats"]["word_count"] >= 10
        assert a["stats"]["sentence_count"] == 2
