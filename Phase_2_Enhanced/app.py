"""MeetMind Phase 2."""

import calendar as cal
import hashlib
from html import escape
import os
# Limit native numerical thread pools before importing ML libraries.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
import re
import uuid
from collections import Counter
from datetime import date, datetime, time

from review_tools import review
import work_data as wd
import action_board as board
import home_view
import repository_view
import speaker_local
import quality_view
import transcript_quality as tq
import meeting_chat
import media_demos
import meeting_charts
import review_flow
import streamlit as st

import config
import editions
from auth import AuthManager
from calendar_manager import CalendarManager
from enrichment import finalize
from knowledge_base import KnowledgeBase
from llm_engine import OllamaEngine
from memory_search import lookup, answer as memory_answer
from meeting_search import normalize, task_matches
from report_generator import ReportGenerator
from transcription_engine import TranscriptionEngine
from workspace import (
    BRAND,
    badge_html,
    day,
    due_label,
    duration,
    followup,
    go,
    kpi_cards,
    link,
    meta,
    metrics,
    minutes_export,
    nav,
    panel_header,
    style,
    task_status_info,
    tasks,
    text,
    unassigned,
)

st.set_page_config(
    page_title="MeetMind", page_icon=":material/graphic_eq:", layout="wide"
)
style()
S = st.session_state
today = wd.now().date()


@st.cache_resource
def get_analyzer():
    from nlp_engine import MeetingAnalyzer
    return MeetingAnalyzer()


@st.cache_resource
def get_kb():
    return KnowledgeBase()


@st.cache_resource
def get_llm():
    return OllamaEngine()


@st.cache_resource
def get_transcriber():
    return TranscriptionEngine()


@st.cache_resource
def get_auth():
    return AuthManager(config.DB_PATH)


def get_calendar():
    return CalendarManager(config.DB_PATH)


kb = get_kb()
llm = get_llm()
transcriber = get_transcriber()
report_gen = ReportGenerator()

auth = get_auth()
calendar = get_calendar()


def render_authentication():
    st.html(BRAND)
    st.markdown("### Your meeting workspace")
    st.caption("Sign in or create an organization workspace to summarize and track meetings.")
    sign_in, sign_up = st.tabs(["Sign in", "Create account"])
    with sign_in:
        with st.form("sign_in_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
        if submitted:
            user = auth.authenticate(email, password)
            if user:
                st.session_state["current_user"] = user
                st.rerun()
            st.error("Invalid email or password.")
    with sign_up:
        with st.form("sign_up_form"):
            name = st.text_input("Name")
            email = st.text_input("Email", key="register_email")
            password = st.text_input(
                "Password", type="password", key="register_password"
            )
            organization = st.text_input("Organization name")
            organization_type = st.selectbox(
                "Organization type",
                [
                    "Student Team",
                    "Company",
                    "College",
                    "School",
                    "University",
                    "Hospital",
                    "NGO",
                    "Research Lab",
                ],
            )
            submitted = st.form_submit_button("Create account", type="primary", width="stretch")
        if submitted:
            try:
                st.session_state["current_user"] = auth.register(
                    name, email, password, organization, organization_type
                )
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


current_user = st.session_state.get("current_user")
def meeting_preview():
    # Static example only. No account or meeting data is loaded here.
    peaks = [8,15,28,18,35,54,30,14,21,10,7,14,28,44,68,49,24,37,16,9,5,10,22,42,30,18,9,14,6,10,24,31,51,38,62,30,17,9,12,6,8,19,38,29,16,28,47,24,9,6,10,26,18,12,6]
    bars = "".join(f'<i style="height:{h}px"></i>' for h in peaks)
    st.html(f"""
    <section class="mm-preview" aria-label="Example meeting">
      <div class="mm-label">Example meeting</div>
      <h2>Campus event planning</h2>
      <div class="mm-wave" aria-hidden="true">{bars}</div>
      <div class="mm-quote">“Let’s open registration at 9 AM. I’ll email the student teams today.”</div>
      <div class="mm-by">Aditi · 02:14</div>
      <div class="mm-row"><div class="mm-label">Decision</div>Registration opens at 9 AM.</div>
      <div class="mm-row"><div class="mm-label">Action item</div>Email the student teams
      <div class="mm-by">Aditi · Due today</div></div>
    </section>
    """)


if not current_user:
    with st.container(key="welcome"):
        left, right = st.columns([1, 1.2], gap="large", vertical_alignment="center")
        with left, st.container(width=430, key="login"):
            render_authentication()
        with right:
            meeting_preview()
    st.stop()
kb.set_actor(current_user["id"], current_user["organization_id"])
calendar.set_actor(current_user["id"], current_user["organization_id"])


@st.fragment(run_every=60)
def reminder_panel():
    user = st.session_state.get("current_user")
    if not user or user["id"] != calendar.user_id:
        return
    for event in calendar.active_reminders(wd.now().replace(tzinfo=None)):
        st.warning(
            f"Reminder · {event['title']} · {event['event_date']} {event['event_time'] or '09:00'}"
        )


reminder_panel()


def render_recording(meeting: dict) -> None:
    """Render the saved original recording without loading it into application memory."""
    if not meeting.get("recording_path"):
        return
    recording_path = kb.get_recording_path(meeting["id"])
    if recording_path is None:
        st.warning(
            "The recording file for this meeting is missing from the media store."
        )
        return
    st.markdown("#### Original recording")
    segs=meeting_charts.segments(meeting["analysis"])
    offset=0
    if segs:
        focus=S.get("focus") or ""
        idx=int(focus[5:])+1 if focus.startswith("seek:") else 0
        choices=["Beginning"]+[f"{x['start']} · {x['speaker']} · {x['text'][:70]}" for x in segs]
        pos=st.selectbox("Play from",range(len(choices)),index=idx if idx<len(choices) else 0,format_func=choices.__getitem__,key="play"+str(meeting["id"]))
        if pos:
            offset=meeting_charts.seconds(segs[pos-1]["start"])
            text(segs[pos-1]["text"],"note")
    if st.checkbox("Show waveform",key="wave"+str(meeting["id"])):
        try:
            with st.spinner("Reading audio peaks…"):
                st.html(meeting_charts.waveform(recording_path))
        except (OSError,ValueError,IndexError):
            st.info("Waveform unavailable for this recording.")
    st.download_button("Download recording",lambda:recording_path.read_bytes(),file_name=meeting.get("recording_name") or recording_path.name,key=f"recording_download_{meeting['id']}")
    if meeting.get("recording_type") == "video":
        st.video(recording_path,start_time=offset)
    else:
        st.audio(recording_path,start_time=offset)


def safe_read_uploaded_audio(uploaded_file):
    """Validate and persist uploaded audio/video to a temporary processing file."""
    if uploaded_file is None:
        return None

    ext = os.path.splitext(uploaded_file.name)[1].lower()
    if ext not in config.SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(
            "Unsupported recording format. Upload a supported audio or video file."
        )

    file_size = uploaded_file.size
    max_size = config.MAX_AUDIO_FILE_SIZE_BYTES
    if file_size <= 0:
        raise ValueError("The uploaded recording is empty or corrupted.")
    if file_size > max_size:
        raise ValueError(
            f"Recording is too large ({file_size / (1024 * 1024):.1f} MB). "
            f"Keep it under {config.MAX_AUDIO_FILE_SIZE_MB} MB."
        )

    temp_dir = config.TEMP_DIR
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, f"upload_{uuid.uuid4().hex}{ext}")
    with open(temp_path, "wb") as temp_file:
        temp_file.write(uploaded_file.getbuffer())
    return temp_path


def load_text_sample() -> None:
    sample_path = os.path.join(
        os.path.dirname(__file__), "samples", "text", "sample_meeting.txt"
    )
    if not os.path.isfile(sample_path):
        st.error(f"Sample transcript is missing: {sample_path}")
        return
    with open(sample_path, "r", encoding="utf-8") as sample_file:
        sample_text = sample_file.read()
    st.session_state["_text_transcript"] = sample_text
    st.session_state["meeting_text_transcript"] = sample_text
    st.session_state["meeting_date_input"] = date(2025, 3, 15)
    st.session_state["_sample_title"] = "Q1 2025 Product Strategy Meeting"
    st.session_state["meeting_title_input"] = "Q1 2025 Product Strategy Meeting"


def update_meeting_title_from_upload(widget_key: str) -> None:
    uploaded_file = st.session_state.get(widget_key)
    if uploaded_file is not None:
        title = os.path.splitext(uploaded_file.name)[0]
        st.session_state["_sample_title"] = title
        st.session_state["meeting_title_input"] = title


def get_meeting_readiness(result: dict) -> dict:
    """Summarize whether the meeting is execution-ready and where blockers exist."""
    tasks = result.get("tasks", []) or []
    risks = result.get("risks", []) or []
    decisions = result.get("decisions", []) or []

    blocker_items = []
    for risk in risks:
        severity = str(risk.get("severity", "low")).lower()
        description = str(risk.get("title") or risk.get("description") or risk).strip()
        if (
            severity in {"high", "critical"}
            or "block" in description.lower()
            or "dependency" in description.lower()
        ):
            blocker_items.append(description)

    dependency_items = []
    for task in tasks:
        description = str(task.get("description") or task.get("task") or task).strip()
        if any(
            word in description.lower()
            for word in ["depends", "before", "waiting on", "blocked by", "requires"]
        ):
            dependency_items.append(description)

    readiness_score = 100
    readiness_score -= min(35, len(blocker_items) * 15)
    readiness_score -= min(25, max(0, len(tasks) - 4) * 4)
    readiness_score -= min(10, len(risks) * 2)
    readiness_score = max(0, min(100, readiness_score))

    return {
        "score": readiness_score,
        "blockers": blocker_items[:3],
        "dependencies": dependency_items[:3],
        "decision_count": len(decisions),
        "task_count": len(tasks),
        "risk_count": len(risks),
    }


def get_transcription_backend_status():
    """Return the fastest available transcription backend for the current environment."""
    backend_selector = getattr(transcriber, "get_backend_preference", None)
    if callable(backend_selector):
        return backend_selector()
    if (
        config.OPENAI_API_KEY
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("SPEECH_TO_TEXT_API_KEY")
    ):
        return "openai"
    if getattr(transcriber, "_faster_whisper_model", None) is not None:
        return "faster-whisper"
    return "transformers"


def run_processing_flow(
    transcript, meeting_title, use_llm, summary_len, transcribe_input=True
):
    analyzer = get_analyzer()
    stage = st.empty()
    status = stage.status("Analyzing transcript…")
    backend_text = get_transcription_backend_status() if transcribe_input else "text"
    result = analyzer.analyze_hierarchical(transcript, summary_len=summary_len)
    if "error" in result:
        status.update(label=result["error"], state="error")
        return result
    result["detected_language"] = transcriber.detect_language(transcript)
    structured = None
    if use_llm and ollama_ok:
        status.update(label="Generating structured analysis…", state="running")
        context = transcript
        if result.get("chunk_summaries"):
            summaries = [c["summary"] for c in result["chunk_summaries"]]
            budget = max(1, 10000 // len(summaries))
            context = "\n".join(s[:budget] for s in summaries)
        structured = llm.generate_structured_analysis(
            context,
            summary_len,
            result["detected_language"]["language"],
        )
    if use_llm and not structured:
        result["ai_unavailable"] = True
    finalize(
        result,
        analyzer,
        transcript,
        datetime.combine(meeting_day, wd.now().time()),
        structured,
    )
    result["requested_language"] = "Original"
    result["output_language"] = "Original"
    result["transcription_backend"] = backend_text
    result["processing_stage"] = "complete"
    stage.empty()
    return result


def analyze_and_save_meeting(
    transcript: str,
    meeting_title: str,
    use_llm: bool,
    summary_len: int,
    input_mode: str,
    uploaded_file,
) -> dict:
    """Analyze the submitted transcript and atomically associate its original recording."""
    recording_temp_path = None
    progress = st.empty()
    try:
        if uploaded_file is not None and input_mode != "Text transcript":
            recording_temp_path = safe_read_uploaded_audio(uploaded_file)

        result = run_processing_flow(
            transcript,
            meeting_title,
            use_llm,
            summary_len,
            transcribe_input=input_mode != "Text transcript",
        )
        if "error" in result:
            raise RuntimeError(result["error"])
        progress.progress(60, text="Preparing meeting details...")

        detected_language = result["detected_language"]
        result["input_language"] = detected_language["language"]
        result["detected_language"] = detected_language
        result["source_language"] = detected_language["language"]
        transcription_metadata = (
            st.session_state.get("_transcription_metadata", {})
            if input_mode != "Text transcript"
            else {}
        )
        result["transcript_segments"] = (
            transcription_metadata.get("segments", [])
            if transcription_metadata.get("transcript") == transcript
            else []
        )
        if transcription_metadata.get("backend"):
            result["transcription_backend"] = transcription_metadata["backend"]
        if transcription_metadata.get("diarization", {}).get("enabled"):
            result["transcription_backend"] = transcription_metadata["diarization"]["source"]
        result["timing"] = (
            transcription_metadata.get("timing")
            if result["transcript_segments"]
            else None
        )
        if not result["transcript_segments"]:
            result["transcript_segments"] = [
                {
                    "speaker": turn["speaker"],
                    "start": "",
                    "end": "",
                    "text": turn["text"],
                }
                for turn in transcriber.parse_speaker_turns(transcript)
            ]
        result["diarization"] = {
            "enabled": any(
                segment.get("speaker") != "Unknown"
                for segment in result["transcript_segments"]
            ),
            "source": (
                "explicit transcript labels"
                if any(
                    segment.get("speaker") != "Unknown"
                    for segment in result["transcript_segments"]
                )
                else "unavailable"
            ),
        }

        if transcription_metadata.get(
            "transcript"
        ) == transcript and transcription_metadata.get("diarization"):
            result["diarization"] = transcription_metadata["diarization"]
        if transcription_metadata.get("duration_seconds"):
            result["stats"]["estimated_duration"] = round(
                transcription_metadata["duration_seconds"] / 60, 1
            )
        title = meeting_title.strip() or "Untitled Meeting"
        result["participant_name_candidates"] = tq.participant_candidates(transcript,get_analyzer().nlp)
        result["original_transcript"] = transcription_metadata.get("raw_transcript",transcript)
        result["review_transcript"] = transcript
        result["transcription_backend"] = transcription_metadata.get("backend",result.get("transcription_backend"))
        tq.normalize_deadlines(result["tasks"],datetime.combine(meeting_day, time()),transcript)
        result["title"] = title
        result["meeting_language"] = detected_language["language"]
        result["summary_length"] = summary_len
        result["analysis_mode"] = (
            "video"
            if input_mode == "Video recording"
            else "audio"
            if input_mode == "Audio recording"
            else "text"
        )

        progress.progress(85, text="Saving meeting, transcript, and recording...")
        meeting_id = kb.save(
            title,
            transcript,
            result,
            recording_path=recording_temp_path,
            recording_name=uploaded_file.name if recording_temp_path else None,
            recording_type=(
                "video"
                if input_mode == "Video recording"
                else "audio"
                if recording_temp_path
                else None
            ),
            recording_duration=transcription_metadata.get("duration_seconds"),
        )
        full_meeting = kb.get(meeting_id)
        if full_meeting is None:
            raise RuntimeError(
                "The meeting was saved but could not be loaded from the Knowledge Base."
            )
        S.current_meeting_id = meeting_id
        progress.progress(100, text="Complete")
        return result
    finally:
        if recording_temp_path and os.path.exists(recording_temp_path):
            os.remove(recording_temp_path)


# ═══════════════════════════════════════════
#  PAGE: ANALYZE MEETING
# ═══════════════════════════════════════════

S.setdefault("page", "Home")
state = wd.personal(kb)
prefs=state.get("preferences",{})
S.setdefault("length",prefs.get("length",5))
S.setdefault("use_ai",prefs.get("use_ai",False))
S.setdefault("local_model",prefs.get("model",config.WHISPER_MODEL))
page = S.page
nav()
meeting_chat.render(kb, llm, current_user["id"])
rows = kb.workspace_rows()
byid = {m["id"]: m for m in rows}
all_tasks = list(tasks(rows)) + wd.standalone(state)
if S.get("flash"):
    st.toast(S.pop("flash"))
pending = [t for t in all_tasks if t["status"] != "done"]
late = [t for t in pending if t["due"] and t["due"] < today]
events = calendar.list_events()
ollama_ok = (
    page == "Settings" and llm.is_available()
)


def heading(name, subtitle):
    st.html(
        f"""
        <div class="mm-page-header">
          <h1 class="mm-page-title">{escape(str(name))}</h1>
          <div class="mm-page-sub">{escape(str(subtitle))}</div>
        </div>
        """
    )


def label(mid):
    if mid is None:
        return "All meetings"
    m = byid[mid]
    return f"{m['title']}   ·   {day(m):%d %b %Y}   ·   #{mid}"


def choose():
    if not rows:
        st.info("Analyze a meeting to see it here.")
        link("Analyze meeting", "Analyze Meeting", "first")
        st.stop()
    current = S.get("current_meeting_id")
    mid = st.selectbox(
        "Meeting",
        list(byid),
        format_func=label,
        index=list(byid).index(current) if current in byid else 0,
        key="scope_" + page,
    )
    if current!=mid:
        S.focus=None
    S.current_meeting_id = mid
    meeting = kb.get(mid)
    if not meeting:
        st.warning("This meeting is no longer available.")
        st.stop()
    return meeting


if page == "Analyze Meeting":
    heading(page, "Start with a transcript or recording.")
    with st.container(border=True, key="panel_analyze_details"):
        panel_header("Meeting details", "Provide a title and meeting date for relative deadlines.")
        col1, col2 = st.columns([3, 1])
        with col1:
            default_title = st.session_state.get("_sample_title", "")
            st.session_state.setdefault("meeting_title_input", default_title)
            meeting_title = st.text_input(
                "Meeting title",
                placeholder="e.g., Product Strategy Meeting",
                label_visibility="visible",
                key="meeting_title_input",
            )
        with col2:
            meeting_day = st.date_input(
                "Meeting date", key="meeting_date_input", help="Relative deadlines use this date."
            )

    with st.container(border=True, key="panel_analyze_content"):
        panel_header("Meeting content", "Paste an English or multilingual transcript, or upload an audio/video file.")
        input_mode = st.radio(
            "Meeting input",
            ["Text transcript", "Audio recording", "Video recording"],
            horizontal=True,
            key="meeting_input_mode",
        )
        if st.session_state.get("_last_input_mode") != input_mode:
            st.session_state["_last_input_mode"] = input_mode
            st.session_state.pop("_sample_text", None)
            st.session_state.pop("_transcription_metadata", None)
            st.session_state.pop("_uploaded_source_id", None)

        uploaded_file = None
        if input_mode == "Text transcript":
            st.button("Use sample transcript", on_click=load_text_sample, type="tertiary")
        else:
            is_video = input_mode == "Video recording"
            accepted_types = (
                ["mp4", "mkv", "avi", "mov", "webm", "flv", "wmv"]
                if is_video
                else ["mp3", "wav", "m4a", "flac", "ogg", "webm"]
            )
            uploader_key = f"{input_mode.lower().replace(' ', '_')}_uploader"
            uploaded_file = st.file_uploader(
                f"Upload {('video' if is_video else 'audio')} recording",
                type=accepted_types,
                help=(
                    f"Up to {config.MAX_AUDIO_FILE_SIZE_MB} MB. Recordings are split into "
                    "30-second audio blocks for transcription and saved "
                    "with the meeting so you can replay them later."
                ),
                key=uploader_key,
                on_change=update_meeting_title_from_upload,
                args=(uploader_key,),
            )
            if not is_video:
                microphone = st.audio_input("Record with microphone", key="meeting_microphone")
                if uploaded_file is not None and microphone is not None:
                    source = st.radio("Audio source", ["Uploaded file", "Microphone"], horizontal=True)
                    if source == "Microphone":
                        uploaded_file = microphone
                elif microphone is not None:
                    uploaded_file = microphone
        if uploaded_file is not None:
            quality_options = quality_view.controls("upload_quality_")
            st.caption("Automatic local transcription. No model selection or API key needed.")
            source_id = (
                uploaded_file.name,
                uploaded_file.size,
                getattr(uploaded_file, "file_id", None),
            )
            if st.session_state.get("_uploaded_source_id") != source_id:
                st.session_state["_uploaded_source_id"] = source_id
                st.session_state.pop("_sample_text", None)
                st.session_state.pop("_transcription_metadata", None)
                st.session_state["_sample_title"] = os.path.splitext(uploaded_file.name)[0]
            with st.container():
                if st.button(
                    "Transcribe", type="secondary", width="content"
                ):
                    try:
                        temp_file_path = safe_read_uploaded_audio(uploaded_file)
                        if temp_file_path is None:
                            st.error("Select an audio or video recording first.")
                        else:
                            status = st.status(
                                "Preparing recording for transcription...", expanded=True
                            )
                            try:
                                bar = status.progress(0.0, text="Opening audio…")

                                def show_progress(fraction, message):
                                    bar.progress(fraction, text=message)

                                transcription = transcriber.transcribe_auto(
                                    temp_file_path, progress=show_progress, **quality_options
                                )
                                transcription["raw_transcript"] = transcription["transcript"]
                                transcription["quality_revision"] = uuid.uuid4().hex
                                transcription["speaker_suggestions"] = speaker_local.suggestions(transcription.get("segments", []))
                                transcribed_text = transcription["transcript"]
                                status.update(label="Completed", state="complete")
                                st.session_state["_sample_text"] = transcribed_text
                                st.session_state["_transcription_metadata"] = transcription
                                st.session_state["_sample_title"] = os.path.splitext(
                                    uploaded_file.name
                                )[0]
                                detected = transcription["detected_language"]
                                st.success(
                                    f"Transcription complete. Detected language: {detected['language']} ({detected['confidence']} confidence)."
                                )
                                st.rerun()
                            except Exception as exc:
                                status.update(label="Failed", state="error")
                                st.error(f"Transcription failed: {exc}")
                            finally:
                                if os.path.exists(temp_file_path):
                                    os.remove(temp_file_path)
                    except ValueError as exc:
                        st.error(str(exc))
                    except Exception as exc:
                        st.error(f"Recording could not be prepared: {exc}")

        default_text = (
            st.session_state.get("_text_transcript", "")
            if input_mode == "Text transcript"
            else st.session_state.get("_sample_text", "")
        )
        transcript = ""
        if input_mode == "Text transcript":
            st.session_state.setdefault("meeting_text_transcript", default_text)
            transcript = st.text_area(
                "Paste transcript",
                height=260,
                placeholder="Paste your meeting transcript here. Speaker format is supported, for example:\n\nSarah: Good morning everyone.\nJames: Let's start with the agenda.",
                key="meeting_text_transcript",
            )
            st.session_state["_text_transcript"] = transcript
        elif default_text and uploaded_file is not None:
            metadata = st.session_state.get("_transcription_metadata", {})
            labeled = (
                metadata.get("diarization", {}).get("enabled", False)
            )
            if metadata.get("memory_fallback"):
                st.warning("A lighter model was used because memory was low. Review names and deadlines before analyzing.")
            if metadata.get("segments"):
                candidates = speaker_local.introduction_names(metadata.get("transcript", ""))
                with st.expander("Participant names and manual speaker mapping"):
                    st.caption("Self-introduction candidates: " + (", ".join(candidates) or "None detected") + ". Confirm names by listening; these are not voice identities.")
                    names = st.text_input("Participant names (comma separated)", value=", ".join(candidates), key=f"manual_names:{source_id}")
                    options = list(dict.fromkeys(["Unknown"] + [n.strip() for n in names.split(",") if n.strip()] + [s.get("speaker", "Unknown") for s in metadata["segments"]]))
                    count = len(metadata["segments"])
                    page_number = st.number_input("Segment page", min_value=1, max_value=max(1, (count+19)//20), step=1, key=f"manual_page:{source_id}")
                    with st.form("manual_segment_mapping"):
                        assignments = {}
                        for i in range((page_number-1)*20, min(page_number*20, count)):
                            seg = metadata["segments"][i]
                            st.write(f"{seg.get('start', '')} – {seg.get('end', '')} | {seg['text']}")
                            assignments[i] = st.selectbox("Confirmed speaker", options, index=options.index(seg.get("speaker", "Unknown")), key=f"manual:{source_id}:{i}")
                        if st.form_submit_button("Save speaker assignments"):
                            metadata["segments"], metadata["transcript"] = speaker_local.manual_mapping(metadata["segments"], assignments)
                            metadata["diarization"] = {"enabled": any(s["speaker"] != "Unknown" for s in metadata["segments"]), "source": "Manual speaker mapping (not automatic diarization)"}
                            st.session_state["_sample_text"] = metadata["transcript"]
                            st.rerun()
            if labeled and metadata.get("diarization", {}).get("source") != "Manual speaker mapping (not automatic diarization)":
                labels = sorted({s["speaker"] for s in metadata["segments"]})
                with st.expander("Confirm or edit speaker names"):
                    st.caption("Suggested names come from self-introductions; verify them before applying. Mentioned names are not proof of speaker identity.")
                    with st.form("speaker_labels"):
                        aliases = {
                            label: st.text_input(
                                label, value=metadata.get("speaker_suggestions", {}).get(label, label), key=f"{source_id}:{label}"
                            ).strip()
                            for label in labels
                        }
                        if st.form_submit_button("Apply names"):
                            if any(
                                not re.fullmatch(r"[A-Z\u0904-\u0939][\w\u0900-\u0963 .'\-]{0,32}", name)
                                for name in aliases.values()
                            ):
                                st.error(
                                    "Use a capital letter or a Devanagari name, up to 33 characters."
                                )
                            else:
                                for seg in metadata["segments"]:
                                    seg["speaker"] = aliases[seg["speaker"]]
                                metadata["transcript"] = "\n\n".join(
                                    s["speaker"] + ": " + s["text"]
                                    for s in metadata["segments"]
                                )
                                st.session_state["_sample_text"] = metadata["transcript"]
                                st.rerun()
            draft_prefix = "upload_review_" + hashlib.sha256(repr((source_id,default_text,metadata.get("quality_revision"))).encode()).hexdigest()[:16] + "_"
            with st.expander("Listen and compare original transcription"):
                if input_mode == "Video recording": st.video(uploaded_file)
                else: st.audio(uploaded_file)
                st.text(metadata.get("raw_transcript",default_text))
            transcript = quality_view.draft_review(default_text,metadata,llm,get_analyzer().nlp,draft_prefix)

    with st.container(border=True, key="panel_analyze_prefs"):
        panel_header("Summary preferences")
        summary_len = st.slider("Short summary · maximum sentences", 2, 12, S.length)
        use_llm = st.checkbox("Include AI summary", value=S.use_ai)
        if st.button(
            "Analyze meeting",
            type="primary",
            width="content",
            disabled=not bool(transcript.strip()),
        ):
            fp = hashlib.sha256(
                repr(
                    (
                        current_user["id"],
                        meeting_title,
                        meeting_day,
                        input_mode,
                        transcript,
                        use_llm,
                        summary_len,
                        S.get("_uploaded_source_id"),
                    )
                ).encode()
            ).hexdigest()
            try:
                last = S.get("saved_fingerprint")
                if last and last[0] == fp and kb.get(last[1]):
                    S.current_meeting_id = last[1]
                else:
                    ollama_ok = use_llm and llm.is_available()
                    analyze_and_save_meeting(
                        transcript,
                        meeting_title,
                        use_llm,
                        summary_len,
                        input_mode,
                        uploaded_file,
                    )
                    S.saved_fingerprint = (fp, S.current_meeting_id)
                    S.pop("history", None)
                    S.pop("ask_meetmind_history", None)
                go("Meeting Minutes", S.current_meeting_id)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save the meeting. {exc}")

elif page == "Home":
    home_view.home(kb,rows,all_tasks,pending,events,state,current_user,today)

elif page == "Meetings":
    heading(page, "Find a meeting by title or search its contents.")

    def clear_meetings():
        for key in ("find_query", "find_field", "find_kind", "find_sort", "find_date"):
            S.pop(key, None)

    with st.container(border=True, key="panel_meetings_filter"):
        a, b = st.columns([2, 1])
        q = a.text_input("Search", placeholder="Type a name, topic or phrase", key="find_query").strip()
        field = b.selectbox("Search in", ["Title", "All", "Summary", "Actions", "Decisions", "Transcript"], key="find_field")
        b, c = st.columns(2)
        kind = b.selectbox("Input type", ["All", "Text", "Audio", "Video"], key="find_kind")
        sort = c.selectbox("Sort", ["Newest", "Oldest"], key="find_sort")
    hits = {}
    if q and (field=="Title" or len(q)==1 and field=="All"):
        hits = {r["id"]: "Title" for r in rows if wd.rank(q,r["title"]) is not None}
    elif q:
        hits = {h["id"]: h["matched_field"] for h in kb.search(q, limit=-1, field=field)}
    filtered = [
        row for row in rows
        if (not q or row["id"] in hits)
        and (kind == "All" or row["mode"].casefold() == kind.casefold())

    ]
    if sort=="Oldest":
        filtered.reverse()
    if q and field=="Title":
        filtered.sort(key=lambda r:wd.rank(q,r["title"]))
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"Showing {len(filtered)} of {len(rows)} meetings")
        st.button("Clear filters", type="tertiary", on_click=clear_meetings)
    if not filtered:
        with st.container(border=True, key="panel_meetings_empty"):
            text("No meetings match the current search or filter criteria.", "meta")
    for m in filtered:
        mid = m["id"]
        mode_label = (m.get("mode") or "Text").title()
        mode_tone = "info" if mode_label != "Text" else "neutral"
        snippet = m.get("short_summary") or ""
        with st.container(border=True, key=f"panel_meeting_{mid}"):
            st.html(
                f"""
                <div class="mm-meeting-title">{escape(m['title'])}</div>
                <div class="mm-meta-row">
                  <span>{day(m):%d %b %Y}</span>
                  <span>·</span>
                  <span>{escape(duration(m))}</span>
                  {badge_html(mode_label, mode_tone)}
                  {badge_html(m["review"],"info")}
                  {badge_html(f"{m['tasks_count']} actions", "neutral")}
                  {badge_html(f"{m['decisions_count']} decisions", "neutral")}
                </div>
                {f'<div class="mm-snippet">{escape(snippet)}</div>' if snippet else ''}
                """
            )
            if m["items"]:
                n_done=sum(t["status"]=="done" for t in tasks([m]))
                st.progress(n_done/len(m["items"]),text=f"{n_done} of {len(m['items'])} complete")
            if q:
                st.caption(f"Matched in {hits[mid].lower()}")
            with st.container(horizontal=True):
                for name, dest, section in [
                    ("Minutes", "Meeting Minutes", None),
                    ("Analytics", "Analytics", None),
                    ("Insights", "Meeting Insights", None),
                    ("Transcript & playback", "Meeting Insights", "Transcript"),
                    ("Report", "Reports", None),
                ]:
                    st.button(
                        name, key=f"{name}{mid}", on_click=go, args=(dest, mid, section)
                    )
                if st.button("Review / rename",key=f"review{mid}"):
                    review_flow.edit(kb,kb.get(mid))
                if st.button("Delete", key=f"d{mid}", type="tertiary"):
                    S.confirm_delete = mid
            if S.get("confirm_delete") == mid:
                st.warning("Permanently remove this meeting and its saved recording?")
                with st.container(horizontal=True):
                    if st.button("Delete permanently", key=f"yes{mid}", type="primary"):
                        kb.delete(mid)
                        S.pop("history", None)
                        S.pop("ask_meetmind_history", None)
                        S.pop("saved_fingerprint", None)
                        S.pop("confirm_delete", None)
                        st.rerun()
                    if st.button("Cancel", key=f"no{mid}"):
                        S.pop("confirm_delete", None)
                        st.rerun()

elif page == "Meeting Minutes":
    heading(page, "Summary, action items and decisions from one meeting.")
    with st.container(border=True, key="panel_minutes_header"):
        m = choose()
        mid = m["id"]
        a = m["analysis"]
        text(meta(byid[mid]), "meta")
    view = editions.select(a, "Original") or a
    ts = list(tasks([byid[mid]]))
    ds = a.get("decisions", [])
    with st.container(horizontal=True):
        if st.button("Review meeting"):
            review_flow.edit(kb,m)
        for name,dest,focus in [("Analytics","Analytics",None),("Transcript","Meeting Insights","Transcript"),("Related tasks","Action Items",None),("Reports","Reports",None)]:
            link(name,dest,"minutes"+name,mid,focus,width="content")
    text(byid[mid]["review"]+(" · Imported "+a["imported_at"][:16].replace("T"," ") if a.get("imported_at") else ""),"meta")
    flagged=[t for t in ts if t["raw"].get("deadline_review") and not t["due"]]
    if flagged:
        st.warning(f"{len(flagged)} action item(s) have uncertain or conflicting deadlines. Review before scheduling.")
        with st.expander("Deadline evidence"):
            for t in flagged:
                st.write(t["task"],t["raw"].get("deadline_review"),t["raw"].get("deadline_candidates",[]))
    tabs=["Summary",f"Action Items ({len(ts)})",f"Decisions ({len(ds)})"]
    summary,actions,decisions=st.tabs(tabs,default=next((v for v in tabs if S.get("focus") and v.startswith(S.focus)),tabs[0]))
    with summary:
        with st.container(border=True, key=f"panel_minutes_sum_{mid}"):
            if a.get("ai_unavailable"):
                st.warning("AI generation failed. Your extractive summaries are preserved.")
                if st.button("Retry AI summary"):
                    with st.spinner("Generating summary…"):
                        source = m["transcript"]
                        chunks = a.get("chunk_summaries", [])
                        if chunks:
                            source = "\n".join(
                                c["summary"][: max(1, 10000 // len(chunks))] for c in chunks
                            )
                        generated = llm.generate_structured_analysis(
                            source,
                            a.get("summary_length", 5),
                            a.get("source_language", "English"),
                        )
                        if not generated:
                            st.error("Check Ollama in Settings and try again.")
                        else:
                            try:
                                def update_ai(latest):
                                    latest["llm_summary"] = generated["summary"]
                                    if latest.get("original_summaries"):
                                        latest["original_summaries"]["llm_summary"] = generated["summary"]
                                    latest.pop("ai_unavailable", None)

                                kb.edit_analysis(mid, update_ai)
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))
            if not view:
                st.info("No summary was saved for this meeting.")
            else:
                panel_header("Executive summary")
                with st.expander("Copy summary"):
                    st.code(view.get("short_summary",""),language=None,wrap_lines=True)
                text(view.get("short_summary", "No summary available."), "note")
                points = [
                    point
                    for point in view.get("bullet_points", [])
                    if point.strip() not in view.get("short_summary", "")
                    and point.strip() != m["title"]
                ]
                if points:
                    st.subheader("Key points")
                    for point in dict.fromkeys(points):
                        text("•  " + point)
                for title, key in [
                    ("Detailed summary", "detailed_summary"),
                    ("AI summary", "llm_summary"),
                ]:
                    if view.get(key) and view[key] != view.get("short_summary"):
                        with st.expander(title):
                            text(view[key])
                st.download_button(
                    "Download minutes",
                    minutes_export(m["title"], view),
                    f"minutes-{mid}.txt",
                    "text/plain",
                    icon=":material/download:",
                )
    with actions:
        with st.container(border=True, key=f"panel_minutes_act_{mid}"):
            board.create(kb,rows,"minutes",mid)
            if not ts:
                st.info("No actions were identified in this meeting.")
            else:
                gaps = [
                    t
                    for t in ts
                    if t["status"] != "done" and (unassigned(t) or not t["due"])
                ]
                count = sum(t["status"] == "done" for t in ts)
                panel_header("Meeting action items", None, f"{count} / {len(ts)} complete", "success" if count == len(ts) else "neutral")
                st.progress(count / len(ts), text=f"{count} of {len(ts)} complete")
                review = False
                if gaps:
                    review = st.checkbox(
                        f"Only actions missing an owner or date ({len(gaps)})",
                        key=f"gap_{mid}",
                    )
                for idx_t, t in enumerate(gaps if review else ts):
                    with st.container(border=True, key=f"subcard_min_task_{mid}_{idx_t}"):
                        followup(t)
                        board.controls(kb,rows,t,"minutes")
                link("Edit these actions", "Action Items", "minutes_tasks", mid, width="content")
    with decisions:
        with st.container(border=True, key=f"panel_minutes_dec_{mid}"):
            if not ds:
                st.info("No decisions were identified in this meeting.")
            else:
                panel_header("Recorded decisions", None, f"{len(ds)} decisions", "info")
                for i, d in enumerate(ds, 1):
                    with st.container(border=True, key=f"subcard_min_dec_{mid}_{i}"):
                        text(f"DECISION {i:02}", "accent")
                        text(d)
                        needle = d.casefold().strip()
                        pos = m["transcript"].casefold().find(needle)
                        if pos >= 0:
                            with st.expander(f"Source context · {i}"):
                                text(m["transcript"][max(0, pos - 130) : pos + len(d) + 130])

elif page == "Action Items":
    heading(page,"Create, assign and track your work.")
    board.board(kb,rows,all_tasks,current_user,today)

elif page == "Calendar":
    heading(page, "Meetings, open deadlines and reminders.")
    S.setdefault("picked", today)

    def pick(d):
        S.picked = d

    def shift(n):
        d = S.picked
        y, mo = divmod(d.year * 12 + d.month - 1 + n, 12)
        S.picked = date(y, mo + 1, min(d.day, cal.monthrange(y, mo + 1)[1]))

    chosen = S.picked
    board.create(kb,rows,"calendar",due=chosen)
    with st.expander("Activity timeline"):
        review_flow.timeline(rows,all_tasks,events,state)
    days = (
        {day(m) for m in rows}
        | {t["due"] for t in pending}
        | {date.fromisoformat(e["event_date"]) for e in events}
    )
    left, right = st.columns([1.55, 1], gap="medium")
    with left:
        with st.container(border=True, key="panel_calendar_grid"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.button("‹", on_click=shift, args=(-1,), help="Previous month")
                st.button("Today", on_click=pick, args=(today,))
                st.button("›", on_click=shift, args=(1,), help="Next month")
                text(chosen.strftime("%B %Y"), "title")
            with st.container(key="calendargrid"):
                for c, n in zip(st.columns(7), cal.day_abbr):
                    c.caption(n)
                for week in cal.Calendar().monthdatescalendar(chosen.year, chosen.month):
                    for c, d in zip(st.columns(7), week):
                        if d.month == chosen.month:
                            c.button(
                                str(d.day)
                                + (" •" if d in days else "")
                                + (" ◦" if d == today else ""),
                                width="stretch",
                                key=d.isoformat(),
                                on_click=pick,
                                args=(d,),
                                type="primary" if d == chosen else "secondary",
                            )
            st.caption("• Scheduled activity     ◦ Today")
            st.download_button(
                "Export events", calendar.export_ics(), "events.ics", "text/calendar"
            )

    def event_form(e=None):
        e = e or {}
        with st.form("event" + str(e.get("id", chosen))):
            title = st.text_input("Title", e.get("title", ""))
            a, b = st.columns(2)
            target = a.date_input(
                "Date", date.fromisoformat(e["event_date"]) if e else chosen
            )
            clock = b.time_input(
                "Time", time.fromisoformat(e.get("event_time") or "09:00")
            )
            owner = st.text_input("Owner", e.get("assignee", current_user["name"]))
            desc = st.text_area("Notes", e.get("description", ""))
            options = {None: "None", 60: "One hour before", 1440: "One day before"}
            saved_minutes = e.get("reminder_minutes")
            if saved_minutes not in options:
                options[saved_minutes] = f"{saved_minutes} minutes before"
            minutes = st.selectbox(
                "Reminder",
                list(options),
                index=list(options).index(e.get("reminder_minutes")),
                format_func=options.get,
            )
            if st.form_submit_button("Save event", type="primary"):
                args = (title, target.isoformat(), clock.strftime("%H:%M"), desc, owner)
                if not title.strip():
                    st.error("Enter a title.")
                elif e:
                    calendar.edit_event(e["id"], *args, minutes)
                    pick(target)
                    st.rerun()
                elif any(
                    x["title"].casefold() == title.strip().casefold()
                    and x["event_date"] == args[1]
                    and x["event_time"] == args[2]
                    for x in events
                ):
                    st.warning("An event with this title and time already exists.")
                else:
                    calendar.create_event(*args, reminder_minutes=minutes)
                    pick(target)
                    st.rerun()

    with right:
        with st.container(border=True, key="panel_calendar_day"):
            panel_header(chosen.strftime("%A, %d %B"), "Meetings, due tasks, and reminders")
            if chosen not in days:
                text("Nothing scheduled for this date.", "meta")
            for m in rows:
                if day(m) == chosen:
                    link(m["title"], "Meeting Minutes", f"cal{m['id']}", m["id"])
            for t in pending:
                if t["due"] == chosen:
                    link("Open task","Action Items","cal"+wd.uid(t),t["mid"],"task-"+wd.uid(t),width="content")
                    st_label, st_tone = task_status_info(t, today)
                    st.html(
                        f"""
                        <div class="mm-task-item{' is-overdue' if st_label == 'Overdue' else ''}">
                          <div class="mm-task-top">
                            <div class="mm-task-title">{escape(t['task'])}</div>
                            {badge_html(st_label, st_tone)}
                          </div>
                          <div class="mm-task-meta">Due · {escape(t['owner'])}</div>
                        </div>
                        """
                    )
            for e in events:
                if e["event_date"] == chosen.isoformat():
                    st.html(
                        f"""
                        <div class="mm-event-item">
                          <div class="mm-task-title">{escape((e['event_time'] or '09:00') + '  ·  ' + e['title'])}</div>
                          <div class="mm-task-meta">{escape((e['assignee'] + '  ·  ' if e.get('assignee') else '') + (e.get('description') or 'No notes'))}</div>
                        </div>
                        """
                    )
                    with st.expander("Edit event"):
                        event_form(e)
                        if st.button("Delete event", key="del" + str(e["id"])):
                            calendar.delete_event(e["id"])
                            st.rerun()
            with st.expander("New event"):
                event_form()

        with st.container(border=True, key="panel_calendar_upcoming"):
            upcoming_cal = [e for e in events if e["event_date"] > today.isoformat()]
            panel_header("Upcoming", None, f"{len(upcoming_cal)} events", "info" if upcoming_cal else "neutral")
            if not upcoming_cal:
                text("No upcoming events.", "meta")
            for e in upcoming_cal[:5]:
                st.button(
                    f"{e['event_date']}  ·  {e['title']}",
                    on_click=pick,
                    args=(date.fromisoformat(e["event_date"]),),
                    key=f"up{e['id']}",
                    type="tertiary",
                )

elif page == "Meeting Insights":
    heading(page, "Review the recording, participants and potential blockers.")
    with st.container(border=True, key="panel_insights_head"):
        m = choose()
        a = m["analysis"]
        text(
            meta(byid[m["id"]])
            + f"   ·   {len(a.get('participants', []))} labeled speakers",
            "meta",
        )
        sections = ["Readiness", "Participants", "Topics", "Transcript"]
        section = st.radio(
            "View",
            sections,
            horizontal=True,
            index=sections.index(S.focus) if S.get("focus") in sections else 3 if str(S.get("focus")).startswith("seek:") else 0,
            label_visibility="collapsed",
            key=f"view{m['id']}",
        )
    if section == "Readiness":
        stats = get_meeting_readiness(a)
        if a.get("tasks") or a.get("risks") or a.get("decisions"):
            kpi_cards([
                dict(
                    label="Readiness Score",
                    value=f"{stats['score']}/100",
                    icon="done" if stats["score"] >= 70 else "overdue",
                    tone="success" if stats["score"] >= 70 else "warning",
                    hint="Execution readiness",
                ),
                dict(
                    label="Blockers",
                    value=len(stats["blockers"]),
                    icon="overdue",
                    tone="error" if stats["blockers"] else "neutral",
                    value_tone="error" if stats["blockers"] else "",
                    hint="High-risk signals",
                ),
                dict(
                    label="Dependencies",
                    value=len(stats["dependencies"]),
                    icon="actions",
                    tone="warning" if stats["dependencies"] else "neutral",
                    hint="Task handoffs",
                ),
            ])
            st.caption(
                "Rule-based estimate using detected risks and task load. Review the evidence before acting."
            )
        else:
            st.info("Insufficient evidence for a readiness estimate.")
        with st.container(border=True, key=f"panel_insights_risks_{m['id']}"):
            panel_header("Risks and dependencies")
            for idx_r, risk in enumerate(a.get("risks", [])):
                sev = str(risk.get("severity", "low")).lower()
                sev_tone = "error" if sev in ("high", "critical") else "warning" if sev == "medium" else "info"
                with st.container(border=True, key=f"subcard_risk_{m['id']}_{idx_r}"):
                    st.html(badge_html(sev.upper(), sev_tone))
                    text(risk["description"])
                    if risk.get("mitigation") and risk["mitigation"] != "Not discussed":
                        text(risk["mitigation"], "note")
            for dep in stats["dependencies"]:
                text(dep, "note")
            if not a.get("risks") and not stats["dependencies"]:
                st.caption("No risks or dependencies identified.")
    elif section == "Participants":
        with st.container(border=True, key=f"panel_insights_parts_{m['id']}"):
            panel_header("Participant breakdown", f"{len(a.get('participants', []))} labeled speakers")
            candidates=a.get("participant_name_candidates",{})
            if isinstance(candidates,list): candidates={"introductions":candidates}
            if candidates:
                st.caption("Self-introductions: " + (", ".join(candidates.get("introductions",[])) or "None detected"))
                st.caption("Mentioned people (not verified speakers): " + (", ".join(candidates.get("mentioned",[])) or "None detected"))
            if not a.get("participants"):
                st.info("No confirmed speaker labels available in this transcript.")
            for idx_p, person in enumerate(a.get("participants", [])):
                seconds = 0
                for seg in a.get("transcript_segments", []):
                    if (
                        a.get("timing") == "Speaker turn times"
                        and seg["speaker"] == person["name"]
                    ):

                        def secs(stamp):
                            h, mn, sec = map(int, stamp.split(":"))
                            return h * 3600 + mn * 60 + sec

                        seconds += max(0, secs(seg["end"]) - secs(seg["start"]))
                with st.container(border=True, key=f"subcard_part_{m['id']}_{idx_p}"):
                    text(person["name"], "title")
                    owned=[t for t in all_tasks if t["mid"]==m["id"] and normalize(t["owner"])==normalize(person["name"])]
                    if owned:
                        with st.expander(f"Assigned tasks ({len(owned)})"):
                            for item in owned:
                                link(item["task"],"Action Items",f"participant{idx_p}"+wd.uid(item),m["id"],"task-"+wd.uid(item))
                    text(
                        f"{person['word_count']} words  ·  {person['contribution_pct']}% of labeled words  ·  {person['sentiment']['label']} tone"
                        + (f"  ·  {seconds}s speaking" if seconds else ""),
                        "meta",
                    )
                    st.progress(min(1.0, person["contribution_pct"] / 100))
    elif section == "Topics":
        with st.container(border=True, key=f"panel_insights_topics_{m['id']}"):
            panel_header("Discussion topics", f"{len(a.get('topics', []))} detected themes")
            if not a.get("topics"):
                st.info("No distinct topics extracted.")
            for topic in a.get("topics", []):
                with st.expander(topic["topic"]):
                    text(" ".join(topic["sentences"]))
    else:
        with st.container(border=True, key=f"panel_insights_transcript_{m['id']}"):
            render_recording(m)
            term = st.text_input("Search transcript").casefold().strip()
            if a.get("timing"):
                text(a["timing"], "meta")
            if a.get("review_transcript") and a["review_transcript"]!=m["transcript"] and st.checkbox("Show reviewed transcript",value=True):
                lines=a["review_transcript"].splitlines()
            elif a.get("timing") and a.get("transcript_segments"):
                lines = [
                    f"{x['start']} – {x['end']}   {x['speaker']}   {x['text']}"
                    for x in a["transcript_segments"]
                ]
            else:
                lines = m["transcript"].splitlines()
            with st.container(border=True, height=410, key=f"subcard_transcript_{m['id']}"):
                text(
                    "\n".join(line for line in lines if term in line.casefold())
                    or "No matches."
                )
            if meeting_charts.segments(a) and m.get("recording_path"):
                with st.expander("Jump to a matching segment"):
                    for i,seg in enumerate(meeting_charts.segments(a)):
                        if term in (seg["speaker"]+" "+seg["text"]).casefold():
                            link(seg["start"]+" · "+seg["speaker"]+" · "+seg["text"][:60],"Meeting Insights",f"playseg{i}",m["id"],"seek:"+str(i))
            original_tab, corrected_tab = st.tabs(["Original transcript", "Corrected transcript"])
            with original_tab:
                original=a.get("original_transcript",m["transcript"])
                st.text(original)
                st.download_button("Download original transcript",original,"original-transcript.txt")
            with corrected_tab:
                corrected=a.get("review_transcript",m["transcript"])
                st.text(corrected)
                st.download_button("Download corrected transcript",corrected,"corrected-transcript.txt")
            quality_view.saved(kb,m,transcriber,llm,get_analyzer)
    link("Open meeting minutes", "Meeting Minutes", "to_minutes", m["id"], width="content")

elif page == "Knowledge Base":
    heading(page, "Your searchable meeting history and original recordings.")
    media_demos.render(kb, get_analyzer)
    repository_view.render(kb, rows, llm, render_recording)

elif page == "Memory Assistant":
    heading(page, "Find answers in your saved meetings.")
    if not rows:
        st.info("Save a meeting to start a conversation.")
        st.stop()
    with st.container(border=True, key="panel_memory_controls"):
        mid = st.selectbox("Search in", [None, *byid], format_func=label,key="memory_scope")
        semantic = st.checkbox("Semantic search", help="Rank up to 24 passages with the configured Ollama embedding service. If unavailable, rank matches locally using meeting vocabulary and text similarity.")
        history = S.setdefault("history", {}).setdefault((mid, semantic), [])
        quick = None
        with st.container(horizontal=True):
            for caption, prompt in [("Decisions", "What decisions were made?"),
                                    ("Open actions", "List open tasks"),
                                    ("Risks", "What risks were identified?")]:
                if st.button(caption, key="ask_"+caption):
                    quick = prompt
            if st.button("Clear conversation", type="tertiary"):
                history.clear()
                st.rerun()
    question = st.chat_input("Ask a question, e.g. Who will send the report?") or quick
    if question and question.strip():
        with st.spinner("Checking saved meetings…"):
            found, method = lookup(kb, question, mid, llm.base_url if semantic else None)
            history.append((question, found, method))
            del history[:-20]
    for turn, (q, matches, method) in enumerate(history):
        with st.chat_message("user"):
            text(q)
        with st.chat_message("assistant"):
            response = memory_answer(q, matches)
            text(response)
            for i, match in enumerate(matches):
                with st.expander(f"{match['title']} · {match['date'][:10]}", expanded=not i):
                    for item in match["evidence"]:
                        if item not in response or i:
                            text(item, "note")
                    link("Open minutes", "Meeting Minutes", f"source_{len(history)}_{turn}_{i}", match["id"], width="content")
            st.caption(method)

elif page == "Quality Coach":
    heading(page, "Check the follow-up work for one meeting.")
    with st.container(border=True, key="panel_coach_head"):
        m = choose()
    mid = m["id"]
    a = m["analysis"]
    ts = list(tasks([byid[mid]]))
    active, findings = review(ts, today)
    no_owner = sum(unassigned(t) for t in active)
    no_date = sum(not t["due"] for t in active)
    overdue = sum(bool(t["due"] and t["due"] < today) for t in active)
    kpi_cards([
        dict(label="Open actions", value=len(active), icon="actions"),
        dict(label="No owner", value=no_owner, icon="actions"),
        dict(label="No deadline", value=no_date, icon="events"),
        dict(label="Overdue", value=overdue, icon="overdue", tone="error" if overdue else "neutral"),
    ])
    with st.container(border=True, key="panel_review"):
        panel_header("Follow-up review", "Counts reflect open tasks. A task may need more than one change.")
        if not ts:
            text("No tasks were recorded. Check the transcript for commitments before closing the meeting.", "note")
        elif not active:
            text(f"All {len(ts)} recorded actions are complete.", "note")
        else:
            assigned = sum(bool(t["due"] and not unassigned(t)) for t in active)
            st.progress(assigned / len(active), text=f"{assigned} of {len(active)} open tasks have both an owner and a deadline.")
            if not findings:
                text("No overdue or incomplete assignments. Next deadline is " +
                     min(t["due"] for t in active).strftime("%d %b %Y") + ".", "meta")
            owners=Counter(t["owner"] for t in active if not unassigned(t))
            if owners and len(active)>=3 and max(owners.values())>len(active)/2:
                name,n=owners.most_common(1)[0]
                text(f"{name} owns {n} of {len(active)} open tasks. Check capacity.","note")
            seen=set()
            for t in active:
                key=normalize(t["task"])
                if key in seen or len(key.split())<3:
                    text(("Possible duplicate · " if key in seen else "Clarify the deliverable · ")+t["task"],"note")
                    link("Review assignment","Action Items","ambig"+wd.uid(t),mid,"task-"+wd.uid(t),width="content")
                seen.add(key)
            for t, reasons in findings:
                st.divider()
                text(t["task"], "title")
                text(t["owner"] + " · " + due_label(t), "meta")
                text(" · ".join(reasons), "note")
                link("Open task","Action Items","coach"+wd.uid(t),mid,"task-"+wd.uid(t),width="content")
        if ts:
            link("Review tasks", "Action Items", "fix", mid, width="content")
    people=a.get("participants",[])
    if len(people)>1 and max(p["contribution_pct"] for p in people)>65:
        lead=max(people,key=lambda p:p["contribution_pct"])
        text(f"{lead['name']} contributed {lead['contribution_pct']}% of labeled words. Check whether other participants had a chance to respond.","note")
        link("Check participation","Meeting Insights","balance",mid,"Participants",width="content")
    with st.container(border=True, key="panel_check_decisions"):
        ds = a.get("decisions") or []
        panel_header("Decision review", f"{len(ds)} recorded. Check that the wording reflects the final agreement.")
        if not ds:
            text("No decision detected. Confirm whether a decision was deferred or missed.", "meta")
        for d in ds[:3]:
            text(d)
        risks = a.get("risks") or []
        if risks:
            st.divider()
            panel_header("Risks to verify","Confirm whether each risk remains open and assign follow-up work where needed.")
            for risk in risks[:3]:
                text(risk.get("description", "") if isinstance(risk, dict) else risk)
            link("Review risks", "Meeting Insights", "review_risks", mid, width="content")
        link("Open meeting minutes", "Meeting Minutes", "coach_minutes", mid, width="content")

elif page == "Analytics":
    heading(page,"Explore the selected meeting and its follow-up work.")
    with st.container(border=True,key="panel_analytics_filter"):
        m=choose()
    meeting_charts.render(m,byid[m["id"]],today)

elif page == "Reports":
    heading(page, "Prepare an export for one meeting.")
    with st.container(border=True, key="panel_reports_config"):
        m = choose()
        a = m["analysis"]
        kind = st.selectbox(
            "Report type",
            [
                "Complete meeting",
                "Executive summary",
                "Action items",
                "Decisions and risks",
                "Follow-up email",
                "Calendar",
            ],
        )
        view = editions.select(a, "Original") or a
        title = m["title"]
        extension = "txt"
        mime = "text/plain"
        if kind == "Calendar":
            st.caption("Only tasks with resolved deadlines are included.")
            preview = "\n".join(
                f"{t['due']} {t['raw'].get('due_time') or ''} · {t['task']} · {t['owner']} · {t['status']}" for t in tasks([byid[m["id"]]]) if t["due"]
            )
            if not preview:
                st.info("No dated tasks to export.")
                st.stop()
            output = report_gen.generate_ics(view, title)
            extension, mime = "ics", "text/calendar"
        elif kind == "Complete meeting":
            fmt = st.radio("Format", ["Markdown", "HTML"], horizontal=True)
            preview = report_gen.generate_markdown(view, title)
            output = preview if fmt == "Markdown" else report_gen.generate_html(view, title)
            extension, mime = (
                ("md", "text/markdown") if fmt == "Markdown" else ("html", "text/html")
            )
        elif kind == "Executive summary":
            output = preview = (
                title
                + "\n\n"
                + view["short_summary"]
                + "\n\n"
                + "\n".join(view.get("bullet_points", []))
            )
        elif kind == "Action items":
            output = preview = "\n\n".join(
                f"{t['task']}\n{t['owner']} · {due_label(t)} {t['raw'].get('due_time') or ''} · {t['priority']} · {t['status']}"
                for t in tasks([byid[m["id"]]])
            )
        elif kind == "Decisions and risks":
            output = preview = (
                "Decisions\n"
                + "\n".join(view["decisions"] or ["None detected"])
                + "\n\nRisks\n"
                + "\n".join(
                    [f"{r['severity']} · {r['description']}" for r in view["risks"]]
                    or ["None detected"]
                )
            )
        else:
            enhance = st.checkbox(
                "Draft with Ollama",
            )
            output = preview = report_gen.generate_email(view, title)
            if enhance:
                draft_key = hashlib.sha256(
                    (str(m["id"]) + output).encode()
                ).hexdigest()
                if st.button("Generate draft"):
                    if llm.is_available():
                        S[draft_key] = llm.generate_email_report(view, title)
                    if not S.get(draft_key):
                        st.warning("Draft unavailable. Check the model in Settings.")
                if S.get(draft_key):
                    output = preview = S[draft_key]
                else:
                    st.info("Showing the standard email until a draft is ready.")
        if not output:
            st.info("No items to export.")
            st.stop()
        st.download_button(
            "Download report",
            output.encode("utf-8"),
            f"meeting-{m['id']}.{extension}",
            mime,
            type="primary",
            icon=":material/download:",
        )
    with st.container(border=True, height=410, key="panel_reports_preview"):
        panel_header("Preview")
        if kind == "Complete meeting":
            st.markdown(preview)
        else:
            text(preview)

elif page == "Settings":
    heading(page, "Account and preferences")
    review_flow.examples(kb,rows,get_analyzer)
    with st.container(border=True, key="panel_settings_profile"):
        panel_header("Profile")
        text(current_user["name"], "title")
        text(current_user["email"] + "   ·   " + current_user["role"], "meta")
    with st.form("preferences"):
        panel_header("New meeting defaults")
        length = st.slider("Summary sentences", 2, 12, S.length)
        ai = st.checkbox("Include AI summary", value=S.use_ai)
        if st.form_submit_button("Save preferences", type="primary"):
            S.length, S.use_ai = length, ai
            wd.personal(kb,lambda data:data.setdefault("preferences",{}).update(length=length,use_ai=ai))
            st.success("Preferences saved for your account.")
    with st.expander("Transcription"):
        st.caption("Automatic local Faster-Whisper (multilingual). A lighter model is used if memory is low. No API key or model choice is required.")
    with st.expander("AI model"):
        st.html(
            f"""
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
              <span class="mm-title" style="margin:0;">{escape(config.OLLAMA_MODEL)}</span>
              {badge_html("Available" if ollama_ok else "Unavailable", "success" if ollama_ok else "warning")}
            </div>
            """
        )
        st.caption(
            "Set OLLAMA_MODEL and OLLAMA_URL on the server. Install nomic-embed-text for semantic search."
        )
        if st.button("Check connection"):
            st.write("Available" if ollama_ok else "Model unavailable")
    with st.expander("Privacy and storage"):
        st.write(
            "Meetings are stored in SQLite. Recordings are saved on the application server. Back up both together. Deleting a meeting also removes its managed recording."
        )
        st.write(
            "Cloud transcription sends audio to OpenAI. AI summaries and optional semantic search use the configured Ollama service."
        )
