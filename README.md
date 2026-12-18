# MeetMind — AI-Powered Meeting Summarizer & Action Item Generator

**Final-year B.Tech Artificial Intelligence and Machine Learning project · 2026 · Phase 2 Enhanced**

MeetMind is a local-first meeting intelligence application that turns text transcripts and audio/video recordings into searchable meeting records, structured summaries, decisions, risks and assigned action items. It combines speech recognition, natural language processing, an optional local language model and persistent storage to support the complete meeting-to-task workflow.

**Quick links:** [Installation and configuration](Phase_2_Enhanced/README.md) · [Testing and limitations](TESTING.md) · [Changelog](CHANGELOG.md)

## Problem and proposed solution

Manual note-taking is time-consuming, decisions can be lost, ambiguous responsibilities create follow-up work, and retrieving earlier discussions becomes difficult as the number of meetings grows. MeetMind addresses these problems by capturing meeting content, allowing users to review the transcript, extracting structured information, and connecting saved meetings to task management, calendars, analytics and a searchable knowledge base. It is designed for student teams, project groups and small organizations.

## Development phases

| Phase | Scope |
|---|---|
| Phase 1 | Text-based meeting summarization and action-item extraction. |
| Phase 2 Audio/Video | Extends the workflow to speech-to-text and uploaded recordings. |
| Phase 2 Enhanced (active) | Unified workspace, authentication, recording repository, review and re-analysis, task tracking, calendar, analytics and meeting memory. |

The first two rows describe the documented project progression. The earlier source folders were not available in the reviewed snapshot; their individual capabilities are not independently verified here.

## Key capabilities

| Area | Capabilities in the enhanced source |
|---|---|
| Capture | Paste text, upload audio/video, record through the microphone, replay and download saved recordings. |
| Transcription | Local multilingual Faster-Whisper; automatic Base/Tiny workflow; segment timestamps, spelling hints, editable transcripts and saved-recording re-analysis. |
| Speaker review | Self-introduction/name candidates, single-speaker confirmation and manual segment mapping. Mentioned names are not verified voice identities. |
| Meeting intelligence | NLP summaries, optional Ollama analysis, decisions, topics, risks, action items, participant insights, deadline review and conflicts. |
| Workspace | Home, meeting history, task creation/editing/completion/deletion, priority, assignee, deadlines, task filters and review of vague extracted tasks. |
| Knowledge | Searchable meeting repository, lexical retrieval, optional semantic ranking, Memory Assistant and Ask MeetMind chat. |
| Accountability | Task progress, overdue tracking, calendar events, in-app reminders and ICS export. |
| Reports | Meeting minutes, insights, Quality Coach, meeting-oriented analytics and downloadable reports offered by the application. |
| Privacy | User-specific SQLite records, password hashing, managed recording paths and a local transcription workflow without API credentials. |

Features are implemented in the reviewed source, not a guarantee of successful real-world processing. See [testing and limitations](TESTING.md).

## Architecture

```mermaid
flowchart TD
    U[Authenticated user] --> I{Meeting input}
    I -->|Audio or video or microphone| ASR[Faster-Whisper CPU INT8]
    I -->|Text| R[Transcript review]
    ASR --> R
    R --> N[NLP extraction]
    N --> L[Optional Ollama analysis]
    N --> S[(SQLite meeting and task data)]
    L --> S
    ASR --> F[Managed recording files]
    S --> H[Meeting history and Knowledge Base]
    S --> T[Action items and calendar]
    S --> A[Insights and reports]
    H --> M[Memory Assistant and chatbot]
    H --> Q[FTS5 / optional FAISS ranking]
    S -. recording reference .-> F
```

## Technology stack

| Technology | Role |
|---|---|
| Python, Streamlit | Application logic and interactive web interface |
| Faster-Whisper, CTranslate2, PyAV | Local speech recognition, CPU INT8 inference and audio decoding |
| spaCy, NLTK, scikit-learn | NLP, entity candidates, lexical features and text similarity |
| Ollama, Llama 3.2 | Optional local structured generation, summaries and review suggestions |
| SQLite, FTS5 | Persistent accounts, meetings, task JSON and full-text search |
| FAISS, Ollama embeddings | Optional semantic ranking of retrieved meeting passages |
| Plotly | Interactive analytical charts |
| MoviePy, SoundFile, NumPy, SciPy | Media utilities and numerical/audio processing |

Retrieval-augmented assistance uses saved meeting passages as evidence. It does not train a new language model on private recordings.

## Quick start (Windows PowerShell)

Clone or open the repository, then from its root:

```powershell
cd Phase_2_Enhanced
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader punkt_tab stopwords
ollama pull llama3.2
python -m streamlit run app.py
```

Install Ollama separately and ensure the local service is running before using its AI features. Open the Local URL printed by Streamlit. Create a local account, or use your existing account if the same database has been migrated privately. See the [full setup guide](Phase_2_Enhanced/README.md) for model downloads, environment configuration and troubleshooting.

## Typical workflow

1. Sign in, open **Analyze Meeting**, and select text, audio, video or microphone input.
2. For media, click **Transcribe**. Review the generated transcript, confirmed speaker names and deadlines.
3. Analyze and save the meeting, optionally enabling the local AI summary.
4. Open **Meetings** or **Knowledge Base** to replay the recording and consult saved information.
5. Manage action items and confirm progress and deadlines in calendar, analytics and reports.
6. Ask the Memory Assistant or chat about saved meetings; check evidence and review uncertain answers.
7. Re-transcribe or re-analyze a saved recording without replacing its original media file unnecessarily.

## Demonstration data

The enhanced source includes eight explicitly synthetic media examples (four WAV and four MP4) with fictional transcripts dated August–November 2026. On **Knowledge Base**, use **Import 8 media demos**. The importer uses reference transcripts, so importing them is not a speech-recognition accuracy test. Upload one of the recordings separately to test transcription. Do not commit real personal recordings, private transcripts or the live database.

## Testing and known limitations

The last supplied Windows test report recorded **74 passed, 1 skipped (FAISS unavailable), 1 warning** before the latest performance/task fixes. Eight targeted tests for the latest fixes passed in model-free testing, with mocked model operations where applicable. Real 95.1 MB video transcription previously failed under low available memory; the latest optimization has not yet been verified on that recording. [Testing details and manual checklist](TESTING.md).

Speech recognition is probabilistic, especially for names, mixed-language speech, dates and background noise. Token-free speaker mapping is not automatic biometric recognition. Local hardware, available memory and the optional LLM/embedding services affect performance. Review outputs before treating them as authoritative.

## Privacy and deployment

The default upload workflow performs speech recognition locally. Accounts use salted scrypt password hashes; scoped queries associate meetings with their user and organization. Recording references are stored in SQLite and media files reside in a managed recordings directory. Optional legacy cloud features are not required for the active local workflow. This is an academic local-first prototype, not a certified production security system. Keep recordings, backups, credentials and actual account data outside Git.

## Contributors and roadmap

Academic project: B.Tech AI & ML, R. C. Patel Institute of Technology, Shirpur. Contributor: Diksha Sudhakar Patil. Other team members and roles should be added only after confirmation.

Future improvements include validated low-memory performance on additional hardware, broader real-world multilingual accuracy evaluation, optional automatic speaker diarization, and more comprehensive end-to-end and security testing.

MeetMind demonstrates an integrated application of NLP, speech recognition, local generative AI, retrieval and database-backed task management to a practical meeting documentation problem.
