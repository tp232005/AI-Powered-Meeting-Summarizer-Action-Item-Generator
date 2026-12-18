# MeetMind — Phase 2 Enhanced: Developer and Demo Guide

[Project overview](../README.md) · [Testing](../TESTING.md) · [Changelog](../CHANGELOG.md)

## Requirements

Windows with Python 3.13.1 was used in the supplied test run; compatibility with other Python versions depends on installed wheels. Use 8 GB RAM as a constrained development baseline, with 16 GB or more recommended for local speech recognition and LLM workloads. Available RAM matters more than total RAM for inference. A CPU is sufficient for the implemented local INT8 path; SSD storage is helpful. An internet connection is needed for initial dependency and model downloads.

## Setup

From the repository root:

```powershell
cd Phase_2_Enhanced
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader punkt_tab stopwords
```

The requirements file includes Streamlit, speech recognition, NLP, spaCy's English model, and dependencies for optional semantic search. Install the spaCy model through the requirements file. If it is missing, check the installation before running the app. No Pyannote installation or Hugging Face access token is required for the active manual speaker workflow.

Install Ollama locally, start its service if not running, and use:

```powershell
ollama pull llama3.2
ollama list
```

An address-in-use message from `ollama serve` usually means its port is already occupied; verify with `ollama list`. For optional embedding-based semantic search:

```powershell
ollama pull nomic-embed-text
python -m pip show faiss-cpu
```

Copy the example configuration to `.env` only if one does not exist. The code can work with defaults; never overwrite an existing configuration without review.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m streamlit run app.py
```

Use the Local URL printed in the terminal. Press Ctrl+C to stop the application.

## Configuration

| Setting | Purpose |
|---|---|
| OLLAMA_URL | Local Ollama endpoint (default http://localhost:11434) |
| OLLAMA_MODEL | Local generation model (default llama3.2) |
| OLLAMA_TRANSLATION_TIMEOUT | Optional translation timeout in seconds |
| MEETING_DATABASE_PATH | Optional alternate SQLite file; default meeting_knowledge_base.db beside app.py |
| MEETING_RECORDINGS_DIR | Optional managed media root; default recordings/ beside app.py |
| MAX_AUDIO_FILE_SIZE_MB | Upload validation limit (default 1024); hardware may impose stricter practical limits |
| DEFAULT_OUTPUT_LANGUAGE | Preferred output language setting |
| TRANSCRIPT_CHUNK_CHARS | Long transcript analysis chunk size |
| WHISPER_MODEL, AUDIO_CHUNK_SECONDS | Legacy/general transcription configuration; the automatic upload workflow uses its own Base/Tiny models and 30-second audio blocks |
| SPEECH_TO_TEXT_PROVIDER, OPENAI_API_KEY, SPEECH_TO_TEXT_API_KEY | Legacy provider settings, not necessary for automatic local upload; set provider to local for a local demo |
| LLM_API_KEY | Optional configuration setting; not required for local Ollama |

The default automatic upload mode has no model picker: Base is attempted first, then Tiny on memory allocation errors. It uses CPU INT8, a single inference thread, and bounded audio blocks. After a completed job the model cache is released; local Ollama generation requests specify model unloading. First use can download public model weights.

## Main modules

```text
Phase_2_Enhanced/
  app.py                  Streamlit entry point, navigation and workflow
  home_view.py             Dashboard and search
  workspace.py             Shared UI helpers and task projections
  workspace.css            Workspace styles
  action_board.py          Task views, editing and review
  work_data.py             User-scoped workspace/task mutations
  transcription_engine.py  Media validation and speech recognition
  transcript_quality.py    Transcript review, names and date safeguards
  quality_view.py          Transcript UI and saved-recording re-analysis
  speaker_local.py         Token-free speaker mapping helpers
  nlp_engine.py            Meeting intelligence and metrics
  enrichment.py            Evidence-checked structured LLM results
  llm_engine.py            Ollama interface
  deadlines.py             Deadline parsing
  task_quality.py          Vague-action filtering and review candidates
  knowledge_base.py        SQLite repository, scoped queries and media paths
  repository_view.py       Knowledge Base UI
  meeting_search.py        Text search
  memory_search.py         Retrieval and optional semantic ranking
  meeting_chat.py          Chat interface
  auth.py                  Account registration and authentication
  calendar_manager.py      Events, reminders and ICS export
  analytics.py             Analytical aggregation
  meeting_charts.py        Charts
  report_generator.py      Report generation
  review_flow.py           Review and example workflows
  media_demos.py           Synthetic media importer
  samples/                 Text and synthetic media fixtures
  .streamlit/config.toml    Application theme and upload configuration
  requirements.txt         Dependencies
  test_*.py                Tests and legacy diagnostic scripts
```

The actual source also contains earlier HTML/CSS/JS resources. The active application is launched from app.py (not index.html).

## Database and privacy

```mermaid
erDiagram
    ORGANIZATIONS ||--o{ USERS : membership
    USERS ||--o{ MEETINGS : owns
    ORGANIZATIONS ||--o{ MEETINGS : scopes
    USERS ||--o{ CALENDAR_EVENTS : scopes
    CALENDAR_EVENTS ||--o{ REMINDERS : references
    USERS ||--o{ PERSONAL_WORKSPACE : scopes
    ORGANIZATIONS ||--o{ PERSONAL_WORKSPACE : scopes
    MEETINGS ||--o| MEETINGS_FTS : indexed
```

The diagram shows logical associations; not every relationship is enforced by a foreign-key constraint. Personal workspace has a composite user/organization key. Meeting tasks, decisions and risk information reside in the meeting analysis JSON, not a separate tasks table. Standalone task data is in personal_workspace.state. FTS5 triggers synchronize meeting text indexes. Recording paths are references to managed files. Calendar event meeting_id is optional.

To move personal data to another trusted laptop, stop the app, privately back up the SQLite database (use SQLite backup API if active), recordings and any custom configured paths. Keep credentials private. Never upload these files to GitHub.

## Manual demonstration

1. Register or sign in; use a disposable test account for destructive tests.
2. Analyze a short explicit transcript with a named owner and a date.
3. Upload a short sample WAV and MP4; confirm transcript, speaker, media playback and download.
4. Review editable names and deadlines, then analyze and save.
5. Verify saved history, Knowledge Base search and Memory Assistant.
6. Create/edit/complete a test task; confirm calendar and analytics update.
7. Run meeting insights, minutes, Quality Coach and report exports.
8. Re-analyze a saved test recording and verify original media and task states.
9. Import synthetic demos on Knowledge Base only if desired. The reference-transcript import does not measure ASR quality.
10. Restart the app; verify persistence and account isolation.

## Troubleshooting

- Missing dependency: activate the local venv and reinstall from requirements.txt. Install langdetect or faiss-cpu if they are missing; semantic search may fall back to lexical retrieval.
- `mkl_malloc` / memory allocation error: save work, close unnecessary applications, stop the idle Ollama model with `ollama stop llama3.2`, restart the app and try short audio first. Test the original video on a higher-memory laptop. Low memory is a likely contributor, not the only possible cause.
- Slow initial transcription: cached model weights may need downloading. Duration, CPU and available RAM affect speed.
- Missing meetings: verify the signed-in account, filters and configured database. Do not overwrite the database merely because a different account has no meetings.
- Uncertain recognition: compare against the original recording; correct names/dates manually. Do not treat candidate names as confirmed speakers.
- Ollama unavailable: use local NLP features where offered; AI actions may be unavailable or fall back depending on the workflow.

No fixed accuracy, latency or production security guarantees are claimed. See [testing](../TESTING.md).
