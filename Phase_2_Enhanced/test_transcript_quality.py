import unittest
import tempfile
import json
import sys
import types
from datetime import datetime
from pathlib import Path
from transcript_quality import (participant_candidates, normalize_deadlines, proposal,
    single_speaker, merge_tasks, transcribe_options, preprocess)
from speaker_local import manual_mapping

class QualityTests(unittest.TestCase):
    def test_dates(self):
        reference=datetime(2026,11,18)
        rows=[{"task":"Ravi will verify summary by 21st November","deadline":"21st November"},
              {"task":"Ravi will verify summary by 25 November 2026","deadline":"25 November 2026"},
              {"task":"Test complete workflow by 27th November","deadline":"27th November"},
              {"task":"Check backup","deadline":"20 norm birth 20 and 26"}]
        normalize_deadlines(rows,reference)
        self.assertEqual(rows[0]["deadline_candidates"],["2026-11-21","2026-11-25"])
        self.assertIsNone(rows[1]["due_date"])
        self.assertEqual(rows[2]["due_date"],"2026-11-27")
        self.assertEqual(rows[3]["deadline"],"Review required")

    def test_names(self):
        self.assertEqual(participant_candidates("My name is Diksha. Rahul will test. Priya will review."),
                         {"introductions":["Diksha"],"mentioned":["Rahul","Priya"]})
        self.assertEqual(participant_candidates("माझं नाव दीक्षा आहे.")["introductions"],["दीक्षा"])
        self.assertEqual(single_speaker("First.\nSecond.","Diksha"),"Diksha: First.\nDiksha: Second.")
        mapped, text=manual_mapping([{"speaker":"Unknown","text":"First."},{"speaker":"Unknown","text":"Second."}],{0:"Diksha"})
        self.assertIn("Unknown: Second.",text)

    def test_ai_guard(self):
        class Fake:
            def __init__(self, value): self.value=value
            def _generate(self,*a,**kw): return json.dumps({"transcript":self.value})
        source="My name is Diksha. Rahul will test by 21 November."
        self.assertIsNone(proposal(Fake(source.replace("Rahul","Ravi")),source))
        self.assertIsNone(proposal(Fake(source.replace("21","25")),source))
        self.assertEqual(proposal(Fake(source+"!"),source),source+"!")

    def test_audio_options(self):
        import numpy as np
        audio=np.linspace(-.3,.3,16000,dtype=np.float32)+.1
        out=preprocess(audio)
        self.assertEqual(len(out),len(audio)); self.assertTrue(np.isfinite(out).all())
        self.assertLessEqual(np.abs(out).max(),1)
        self.assertEqual(transcribe_options(True,"en")["beam_size"],5)
        self.assertTrue(transcribe_options(True)["word_timestamps"])

    def test_merge(self):
        original=[{"task":"Test","assignee":"Team","status":"done","notes":"Keep","workspace_id":"abc"}]
        new=merge_tasks(original,[{"task":"Test corrected","assignee":"Diksha","deadline":"2026-11-21","due_date":"2026-11-21"}],[0],1)
        self.assertEqual(new[0]["status"],"done"); self.assertEqual(new[0]["workspace_id"],"abc")
        self.assertEqual(new[0]["notes"],"Keep"); self.assertEqual(original[0]["task"],"Test")

    def test_db_reanalysis_scope_and_fts(self):
        # Lightweight test environment can supply config without Streamlit; real app uses config.py.
        if "config" not in sys.modules:
            try: import config
            except ModuleNotFoundError:
                sys.modules["config"]=types.SimpleNamespace(DB_PATH="",RECORDINGS_DIR="")
        from knowledge_base import KnowledgeBase
        with tempfile.TemporaryDirectory() as tmp:
            kb=KnowledgeBase(str(Path(tmp)/"test.db"))
            kb.set_actor(1,1)
            import config
            from unittest.mock import patch
            source=Path(tmp)/"sample.wav"
            source.write_bytes(b"fixture audio bytes")
            with patch.object(config,"RECORDINGS_DIR",str(Path(tmp)/"media")), patch.object(config,"SUPPORTED_AUDIO_EXTENSIONS",{".wav"},create=True), patch.object(config,"MAX_AUDIO_FILE_SIZE_BYTES",100000,create=True):
                mid=kb.save("Meeting","old phrase",{"timestamp":"2026-11-18T09:00:00","tasks":[]},recording_path=str(source),recording_type="audio",recording_duration=3)
                managed=kb.get_recording_path(mid)
                self.assertEqual(managed.read_bytes(),source.read_bytes())
            before=kb.get(mid)
            new=dict(before["analysis"],short_summary="new phrase",participant_name_candidates={"mentioned":["Diksha"]})
            kb.set_actor(2,1)
            with self.assertRaises(ValueError): kb.replace_reviewed_transcript(mid,before,"new phrase",new)
            kb.set_actor(1,1)
            kb.replace_reviewed_transcript(mid,before,"new phrase",new)
            current=kb.get(mid)
            self.assertEqual(current["transcript"],"new phrase")
            self.assertEqual(current["recording_path"],before["recording_path"])
            self.assertEqual(managed.read_bytes(),source.read_bytes())
            self.assertEqual(len(kb.list_meetings()),1)
            self.assertEqual(current["analysis"]["original_transcript"],"old phrase")
            self.assertEqual(kb.search("Diksha",field="Participants")[0]["id"],mid)
            self.assertEqual(kb._get_conn().execute("SELECT rowid FROM meetings_fts WHERE meetings_fts MATCH 'new'").fetchone()[0],mid)
            with self.assertRaises(ValueError): kb.replace_reviewed_transcript(mid,before,"stale",new)
            kb.close()

if __name__=="__main__": unittest.main()
