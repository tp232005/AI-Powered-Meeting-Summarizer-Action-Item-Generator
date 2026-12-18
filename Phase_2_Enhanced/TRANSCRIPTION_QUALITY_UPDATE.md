# MeetMind – transcription quality update
Requires previously applied KnowledgeBase, Speaker/Chat/Media (or equivalent code patch), and Token-Free Speakers updates. Run from meeting_summarizer:
```powershell
git apply --check --directory=Phase_2_Enhanced .\MeetMind_Transcription_Accuracy.patch
git apply --directory=Phase_2_Enhanced .\MeetMind_Transcription_Accuracy.patch
cd Phase_2_Enhanced
python -m unittest -v test_transcript_quality
python -m streamlit run app.py
```
Back up the SQLite database plus recordings first. No migration or new dependency is introduced. The existing Faster-Whisper, SciPy, PyAV, spaCy and Ollama configuration is reused. First model download needs internet; no Hugging Face account/token or Pyannote needed. Small recommended on CPU; medium/large-v3 require more time and memory.

For an existing meeting: Meetings > Meeting > Transcript & playback > Re-transcribe / re-analyze this saved meeting. Select language and model, add optional vocabulary hints, start re-transcription, enable transcript review, listen and correct names/dates, choose Single speaker only if true, preview analysis, map extracted actions to existing tasks or choose Add new / Skip, review and save. Current task statuses, IDs, notes and unselected tasks are retained. The original recording, meeting ID, date and first transcript remain; the first prior analysis is archived inside the meeting JSON. The canonical reviewed transcript and SQLite FTS are updated in the same transaction. Old translations are invalidated. New summaries and decisions replace the displayed analysis only on confirmed save. Changed text without reliable timing does not retain stale timestamps. Chat history is cleared after save so new queries use revised evidence. Older raw ASR remains available in Original transcript. The latest raw re-transcription is stored in analysis.raw_transcript.

AI correction is an optional unverified draft, never auto-saved; changed recognized person names, dates and numbers cause rejection. Model/NER output and vocabulary hints are not proof of identity. No automatic diarization is added. Conflicts are detected conservatively for equivalent action wording or multiple dates in one task; ambiguous phrasing/paraphrases may still need manual review. English NER plus simple English and Marathi/Hindi introduction patterns do not provide complete multilingual name recognition. Audio preprocessing removes low-frequency rumble and normalizes volume; it is not full noise cancellation.

Verification in isolated reconstructed source: compilation; 6 unit/integration tests (including SQLite scope, FTS, preserved recording and task identifiers); three prior speaker-helper tests; git apply --check against the reconstructed baseline. No production data modified. Environment lacks Streamlit/Faster-Whisper/spaCy/Ollama dependencies, so actual model inference, real audio accuracy and UI interaction were not tested. Test with the original recording before the external demonstration; do not claim live real-meeting validation yet.
