# Changelog

## 2026-12-18 — Phase 2 Enhanced updates

### Features and improvements
- Added/restored a scoped Knowledge Base, media repository, transcript and summary access, search/filtering and meeting-oriented analytics.
- Added Ask MeetMind chat and eight clearly labelled synthetic audio/video demo recordings with historical example dates.
- Added token-free participant suggestions, manual mapping, single-speaker confirmation, and editable transcript review.
- Added guarded Ollama correction suggestions, date normalization/conflict review, saved recording re-transcription, explicit task preservation/merge choices, and repository synchronization.
- Simplified media upload to one automatic local Faster-Whisper workflow (Base, Tiny fallback on memory errors), bounded audio blocks and progress information.
- Deferred loading of heavyweight NLP/legacy transformer components, reduced CPU thread usage, removed extra preprocessing from the automatic path and enabled inference model unloading to reduce peak RAM.
- Added conservative vague-status task filtering and a user-confirmed cleanup option for existing unedited pending extracted tasks. Valid tasks across separate meetings and manually edited/completed tasks are retained.

### Verification
- Earlier Windows suite: 74 passed, 1 skipped (FAISS missing), 1 warning.
- New task-quality and automatic-transcription helper tests passed (3 and 5 respectively; model operations mocked).
- Latest reconstructed source syntax and patch applicability verified.
- Latest full suite, application startup and real video transcription remain to be verified on the target laptop.
- See [TESTING.md](TESTING.md) for the scope and limitations.
