# Testing and verification

## Recorded evidence — 18 December 2026

| Evidence | Result | Scope |
|---|---|---|
| Windows pytest log supplied by project owner | 74 passed, 1 skipped, 1 warning (75 collected) | Before the final automatic-transcription and task-memory updates |
| Transcript quality unit tests | 6 passed | Included in the 75 above; not additional coverage |
| Speaker helper tests | 3 passed | Included in the 75 above; no live diarization verified |
| Automatic-transcription helper tests | 5 passed | Model-free mocked model/cache/retry tests |
| Task-quality tests | 3 passed | Vague status matching, specific tasks and manual/completed tasks protection |
| Latest reconstructed Python syntax | 49 files parsed | Syntax only, not application runtime |
| Git patch application | Passed check on reconstructed baseline | Not a verification of the current laptop's Git state |
| Actual 95.1 MB video | Failed before latest memory fix | Memory allocation error on an 8 GB machine with approximately 700 MB free |
| Latest full suite and UI startup | Pending | Review environment lacked pytest, Streamlit and speech/NLP packages |
| FAISS semantic search | Pending | Earlier test was skipped because FAISS was unavailable |

The final two patches add eight tests (5 plus 3). A full run may collect 83 tests if the previous configuration remains the same. Do not report this as an observed pass count.

## Running tests locally

Stop the app and use a copy with no real personal data. From Phase_2_Enhanced, activate the virtual environment:

```powershell
python -m pytest --collect-only -q
python -m unittest -v test_auto_transcription test_task_quality test_transcript_quality
python -m pytest -v --tb=short
```

If FAISS is missing, install it in the venv if a compatible wheel exists, then rerun the semantic mock test:

```powershell
python -m pip install faiss-cpu
python -m pytest test_update.py::test_semantic_mock -v
```

A mock test is not proof that embedding requests or live search work. Record actual output and verify a real query.

## End-to-end checklist (pending unless individually recorded)

| Area | Test and expected behavior |
|---|---|
| Authentication | Correct login succeeds; invalid password fails; another account cannot see private meetings. |
| Home | Date, time, meeting/task counts and notifications reflect actual records. |
| Text analysis | Named task owners and explicit dates are retained; summaries and decisions match the input. |
| Audio / video | Short WAV, MP4, then original long video; note processing time, RAM, actual transcript and errors. |
| Microphone | Record, stop, transcribe, save and replay. |
| Speaker review | Confirm single speaker; do not confuse mentioned people with voices; manually edit uncertain segments. |
| Multilingual | Separate English, Hindi and Marathi transcript/summary tests; preserve names/dates. |
| Saved re-analysis | Review and confirm before saving; preserve original media and completed tasks. |
| History/Knowledge Base | Search titles, transcripts, participants and tasks; download; restart and verify persistence. |
| Task quality | Reject vague forecasts such as “We estimate it will be completed by March 28”; retain specific commitments; review existing entries manually. |
| Task CRUD | Create, edit, complete and remove only a disposable test task; verify related analytics/calendar. |
| Calendar | Check due dates, overdue states, event CRUD and ICS export. |
| Memory / chatbot | Ask a grounded question and one without evidence; check meeting references and account scope. |
| Reports / insights / Quality Coach | Compare selected meeting values with stored data; open downloaded exports. |
| Errors | Empty input, silent/invalid audio, limited RAM and unavailable Ollama; preserve saved data. |

## Real-world performance status

The latest memory optimization lowers inference thread count and avoids keeping Whisper and the local Ollama model loaded together when possible. Lower decoding complexity can reduce accuracy. These changes do not establish that the original video will succeed on a constrained system. Retry on a fresh session with ample available memory or a better-equipped team laptop before external demonstration.
