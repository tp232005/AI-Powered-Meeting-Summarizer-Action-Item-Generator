"""
Speech-to-Text Transcription Engine for MeetMind.
Supports secure audio validation, optional OpenAI transcription,
and a local Whisper fallback for the existing project workflow.
"""
import os
import gc
import threading
import importlib.util
import re
import uuid
import subprocess
from pathlib import Path

import soundfile as sf
from openai import OpenAI

try:
    from faster_whisper import WhisperModel
except ImportError:  # pragma: no cover - optional local fallback
    WhisperModel = None

# Transformers imports PyTorch; only load it when the legacy backend is actually used.
pipeline = None

import config


class TranscriptionEngine:
    """Wrapper for audio validation and transcription with a safe fallback chain."""

    def __init__(self, request_key=None):
        # Only uncached, per-request instances receive a user-provided key.
        self._request_key = request_key

    _pipeline = None
    _current_model = None
    _faster_whisper_model = None
    _faster_whisper_model_name = None
    _local_job_lock = threading.Lock()
    AUTO_MODEL = "base"
    FALLBACK_MODEL = "tiny"

    @staticmethod
    def _mime_type(file_path: str) -> str:
        ext = os.path.splitext(file_path)[1].lower()
        mime_map = {
            ".mp3": "audio/mpeg",
            ".wav": "audio/wav",
            ".m4a": "audio/mp4",
            ".mp4": "video/mp4",
            ".webm": "audio/webm",
            ".ogg": "audio/ogg",
            ".flac": "audio/flac",
            ".mov": "video/quicktime",
            ".mkv": "video/x-matroska",
            ".avi": "video/x-msvideo",
            ".flv": "video/x-flv",
            ".wmv": "video/x-ms-wmv",
        }
        return mime_map.get(ext, "application/octet-stream")

    @classmethod
    def get_pipeline(cls, model_name=None):
        """Prefer faster-whisper for local transcription; fall back to transformers only if unavailable."""
        if model_name is None:
            model_name = config.WHISPER_MODEL

        if WhisperModel is not None:
            normalized_name = model_name.replace("openai/whisper-", "")
            if cls._faster_whisper_model is None or cls._faster_whisper_model_name != normalized_name:
                print(f"Initializing faster-whisper model '{normalized_name}' on CPU...")
                cls.release_local_model()
                cls._faster_whisper_model = WhisperModel(normalized_name, device="cpu", compute_type="int8",
                    cpu_threads=1, num_workers=1)
                cls._faster_whisper_model_name = normalized_name
            return cls._faster_whisper_model

        global pipeline
        if pipeline is None:
            try:
                from transformers import pipeline as legacy_pipeline
                pipeline = legacy_pipeline
            except (ImportError, RuntimeError):
                pass
        if pipeline is None:
            raise ValueError("Local Whisper is unavailable because the 'faster-whisper' or 'transformers' package is not installed. Configure an OpenAI speech-to-text API key or install the local transcription dependency set.")

        if cls._pipeline is None or cls._current_model != model_name:
            print(f"Initializing local Whisper model '{model_name}' on CPU...")
            cls._pipeline = pipeline(
                "automatic-speech-recognition",
                model=model_name,
                device="cpu",
            )
            cls._current_model = model_name
        return cls._pipeline

    @staticmethod
    def validate_audio_file(file_path: str, max_size_bytes: int | None = None) -> bool:
        """Validate uploaded audio before transcription."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in config.SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError("Unsupported audio format. Please upload MP3, WAV, M4A, MP4, WEBM, OGG, FLAC, or similar meeting audio.")

        file_size = os.path.getsize(file_path)
        limit = max_size_bytes if max_size_bytes is not None else config.MAX_AUDIO_FILE_SIZE_BYTES
        if file_size <= 0:
            raise ValueError("The audio file is empty or corrupted. Please upload a valid recording.")
        if file_size > limit:
            size_mb = file_size / (1024 * 1024)
            raise ValueError(f"Audio file is too large ({size_mb:.1f} MB). Keep it under {config.MAX_AUDIO_FILE_SIZE_MB} MB.")

        return True

    @staticmethod
    def _get_openai_api_key() -> str:
        key = config.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY") or os.getenv("SPEECH_TO_TEXT_API_KEY")
        if not key:
            raise ValueError("Speech-to-text API key is missing. Set SPEECH_TO_TEXT_API_KEY or OPENAI_API_KEY in your environment.")
        return key

    @staticmethod
    def _has_openai_api_key() -> bool:
        return config.SPEECH_TO_TEXT_PROVIDER.strip().lower() in ("openai","auto") and bool(
            config.OPENAI_API_KEY
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("SPEECH_TO_TEXT_API_KEY")
        )

    @staticmethod
    def get_backend_preference() -> str:
        """Choose the fastest available transcription backend for this runtime."""
        if TranscriptionEngine._has_openai_api_key():
            return "openai"
        if WhisperModel is not None:
            return "faster-whisper"
        if pipeline is not None or importlib.util.find_spec("transformers") is not None:
            return "transformers"
        return "none"

    def _transcribe_with_openai(self, file_path: str) -> str:
        """Use the OpenAI transcription endpoint for reliable meeting audio conversion."""
        client = OpenAI(api_key=self._get_openai_api_key())
        with open(file_path, "rb") as audio_file:
            response = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe",
                file=(os.path.basename(file_path), audio_file, self._mime_type(file_path)),
                response_format="text",
            )
        text = response.strip() if isinstance(response, str) else getattr(response, "text", "").strip()
        if not text:
            raise ValueError("The audio file produced an empty transcript. Please check the recording quality and try again.")
        return text

    @staticmethod
    def _estimate_duration(file_path: str) -> float:
        """Read media duration so long recordings are always split before transcription."""
        ext = os.path.splitext(file_path)[1].lower()
        if ext in {".wav", ".flac", ".ogg"}:
            try:
                info = sf.info(file_path)
                if info.samplerate:
                    return info.frames / info.samplerate
            except (OSError, RuntimeError, ValueError):
                pass

        clip = None
        try:
            if ext in {".mp4", ".mov", ".mkv", ".avi", ".flv", ".wmv", ".webm"}:
                from moviepy.video.io.VideoFileClip import VideoFileClip

                clip = VideoFileClip(file_path)
                return float(clip.duration or 0)
            from moviepy.audio.io.AudioFileClip import AudioFileClip

            clip = AudioFileClip(file_path)
            return float(clip.duration or 0)
        except Exception:
            return 0.0
        finally:
            if clip is not None:
                clip.close()

    @staticmethod
    def _api_chunk_duration(file_path: str, duration: float, preferred_seconds: int) -> int:
        """Keep uncompressed audio chunks below common speech API upload limits."""
        if duration <= 0:
            return preferred_seconds
        bytes_per_second = os.path.getsize(file_path) / duration
        if bytes_per_second <= 0:
            return preferred_seconds
        safe_seconds = int((20 * 1024 * 1024) / bytes_per_second)
        return max(30, min(preferred_seconds, safe_seconds))

    def _segment_audio_file(self, file_path: str, max_duration_sec: int = 600) -> list[str]:
        """Split long recordings into manageable chunks in chronological order."""
        os.makedirs(config.TEMP_DIR, exist_ok=True)
        segment_paths: list[str] = []
        chunk_count = 0
        soundfile_error = None

        # Use soundfile directly for PCM-style formats. This avoids MoviePy's
        # external reader process and is reliable for long WAV test recordings.
        if os.path.splitext(file_path)[1].lower() in {".wav", ".flac", ".ogg"}:
            try:
                with sf.SoundFile(file_path) as source:
                    total_frames = len(source)
                    sample_rate = source.samplerate
                    frames_per_chunk = max_duration_sec * sample_rate
                    if total_frames <= frames_per_chunk:
                        return [file_path]
                    for start_frame in range(0, total_frames, frames_per_chunk):
                        source.seek(start_frame)
                        audio = source.read(frames_per_chunk, dtype="float32", always_2d=True)
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        if sample_rate != 16000:
                            from math import gcd
                            from scipy.signal import resample_poly

                            divisor = gcd(sample_rate, 16000)
                            audio = resample_poly(
                                audio,
                                16000 // divisor,
                                sample_rate // divisor,
                            )
                        segment_path = os.path.join(
                            config.TEMP_DIR,
                            f"segment_{uuid.uuid4().hex}_{chunk_count}.wav",
                        )
                        sf.write(segment_path, audio, 16000, subtype="PCM_16")
                        segment_paths.append(segment_path)
                        chunk_count += 1
                return segment_paths or [file_path]
            except Exception as exc:
                for segment_path in segment_paths:
                    try:
                        os.remove(segment_path)
                    except OSError:
                        pass
                soundfile_error = exc

        source_clip = None
        audio_clip = None
        audio_chunks = []
        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext in {".mp4", ".mov", ".mkv", ".avi", ".flv", ".wmv", ".webm"}:
                from moviepy.video.io.VideoFileClip import VideoFileClip

                source_clip = VideoFileClip(file_path)
                audio_clip = source_clip.audio
                if audio_clip is None:
                    raise ValueError("The uploaded video file has no audio channel.")
            else:
                from moviepy.audio.io.AudioFileClip import AudioFileClip

                audio_clip = AudioFileClip(file_path)

            total_duration = float(audio_clip.duration or 0)
            if total_duration <= max_duration_sec:
                return [file_path]
            segment_method = getattr(audio_clip, "subclipped", None) or getattr(audio_clip, "subclip", None)
            if segment_method is None:
                raise ValueError("The installed MoviePy version does not support audio segmentation.")

            for start in range(0, int(total_duration), max_duration_sec):
                end = min(start + max_duration_sec, total_duration)
                segment_path = os.path.join(config.TEMP_DIR, f"segment_{uuid.uuid4().hex}_{chunk_count}.wav")
                chunk = segment_method(start, end)
                chunk.write_audiofile(
                    segment_path,
                    fps=16000,
                    codec="pcm_s16le",
                    ffmpeg_params=["-ac", "1"],
                    logger=None,
                )
                audio_chunks.append(chunk)
                segment_paths.append(segment_path)
                chunk_count += 1
            if not segment_paths:
                return [file_path]
        except Exception as exc:
            for segment_path in segment_paths:
                if os.path.exists(segment_path):
                    try:
                        os.remove(segment_path)
                    except OSError:
                        pass
            detail = f"{exc}"
            if soundfile_error:
                detail = f"{detail} (PCM reader error: {soundfile_error})"
            raise ValueError(f"Unable to segment the audio file for processing: {detail}") from exc
        finally:
            if source_clip is not None:
                source_clip.close()
            elif audio_clip is not None:
                audio_clip.close()

        return segment_paths

    def _transcribe_local_whisper(self, file_path: str, model_name: str = None) -> str | list:
        """Convert audio/video to normalized WAV and transcribe with Whisper."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        os.makedirs(config.TEMP_DIR, exist_ok=True)
        temp_wav_name = f"transcribe_{uuid.uuid4().hex}.wav"
        temp_wav_path = os.path.join(config.TEMP_DIR, temp_wav_name)

        ext = os.path.splitext(file_path)[1].lower()
        is_video = ext in ['.mp4', '.mkv', '.avi', '.mov', '.flv', '.wmv', '.webm']

        try:
            if is_video:
                from moviepy.video.io.VideoFileClip import VideoFileClip

                clip = VideoFileClip(file_path)
                if clip.audio is None:
                    raise ValueError("The uploaded video file has no audio channel.")
                clip.audio.write_audiofile(temp_wav_path, fps=16000, codec='pcm_s16le', logger=None)
                clip.close()
            else:
                from moviepy.audio.io.AudioFileClip import AudioFileClip

                clip = AudioFileClip(file_path)
                clip.write_audiofile(temp_wav_path, fps=16000, codec='pcm_s16le', logger=None)
                clip.close()

            audio_data, samplerate = sf.read(temp_wav_path)
            if len(audio_data.shape) > 1:
                audio_data = audio_data.mean(axis=-1)

            pipe = self.get_pipeline(model_name)

            if WhisperModel is not None and hasattr(pipe, "transcribe"):
                segments, _ = pipe.transcribe(
                    audio_data.astype("float32"),
                    language=None,
                    task="transcribe",
                    vad_filter=True,
                    beam_size=1,
                )
                return [(seg.start,seg.end,"Unknown",seg.text.strip()) for seg in segments if seg.text.strip()]
            else:
                result = pipe(
                    {"raw": audio_data, "sampling_rate": samplerate},
                    chunk_length_s=30,
                    stride_length_s=5,
                    return_timestamps=True,
                )
                if result.get("chunks"):
                    return [(c["timestamp"][0] or 0,c["timestamp"][1] or len(audio_data)/samplerate,"Unknown",c["text"].strip()) for c in result["chunks"] if c["text"].strip()]
                transcription = result.get("text", "").strip()

            if not transcription:
                raise ValueError("The audio file produced an empty transcript. Please check the recording quality and try again.")
            return transcription
        finally:
            if os.path.exists(temp_wav_path):
                try:
                    os.remove(temp_wav_path)
                except Exception:
                    pass

    def _transcribe_with_openai_chunked(self, file_path: str) -> str:
        """Fallback for large meetings: segment audio and combine transcripts chronologically."""
        duration = self._estimate_duration(file_path)
        chunk_duration = self._api_chunk_duration(file_path, duration, 600)
        segments = self._segment_audio_file(file_path, max_duration_sec=chunk_duration)
        combined: list[str] = []

        try:
            for index, segment_path in enumerate(segments, start=1):
                transcript = self._transcribe_with_openai(segment_path)
                if transcript:
                    combined.append(transcript.strip())
        finally:
            for segment_path in segments:
                if segment_path != file_path and os.path.exists(segment_path):
                    try:
                        os.remove(segment_path)
                    except Exception:
                        pass

        combined_text = "\n\n".join(part for part in combined if part.strip())
        if not combined_text.strip():
            raise ValueError("The audio file produced an empty transcript after processing. Please ensure the recording is valid and audible.")
        return combined_text.strip()

    @staticmethod
    def detect_language(text: str) -> dict:
        from langdetect import DetectorFactory, detect_langs
        from langdetect.lang_detect_exception import LangDetectException
        DetectorFactory.seed = 0
        if sum(c.isalpha() for c in text) >= 12:
            if len(re.findall("[A-Za-z]",text)) >= 15 and len(re.findall("[\u0900-\u097F]",text)) >= 15:
                return dict(language="Mixed",code="mul",confidence="script estimate")
            try:
                top = detect_langs(text)[0]
                names = {"en":"English","hi":"Hindi","mr":"Marathi"}
                return dict(language=names.get(top.lang,top.lang),code=top.lang,confidence=f"{top.prob:.0%}")
            except (LangDetectException,IndexError):
                pass
        return dict(language="Unknown",code="und",confidence="insufficient text")

    def _diarize(self,path):
        from imageio_ffmpeg import get_ffmpeg_exe
        # Send audio only, even if a short video fits into a single chunk.
        audio = subprocess.run(
            [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path),
             "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-f", "mp3",
             "-b:a", "64k", "pipe:1"], capture_output=True, check=True
        ).stdout
        if not audio or len(audio) > 24_000_000:
            raise ValueError("Could not prepare audio. Try a shorter recording.")
        client = OpenAI(api_key=self._request_key or self._get_openai_api_key())
        response = client.audio.transcriptions.create(
            file=("meeting.mp3", audio, "audio/mpeg"), model="gpt-4o-transcribe-diarize",
            response_format="diarized_json", chunking_strategy="auto")
        turns = []
        for segment in getattr(response, "segments", None) or []:
            words = (segment.text or "").strip()
            if words and segment.speaker is not None:
                turns.append((segment.start, segment.end, str(segment.speaker), words))
        if not turns and (getattr(response, "text", "") or "").strip():
            raise RuntimeError("No speaker labels returned. Retry separation or use standard transcription.")
        return turns

    @staticmethod
    def _timestamp(seconds: float) -> str:
        total = max(0, int(seconds))
        hours, remainder = divmod(total, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    @staticmethod
    def parse_speaker_turns(text: str, fallback_speaker: str = "Unknown") -> list[dict]:
        """Parse explicit speaker labels while preserving unlabeled transcript text."""
        turns = []
        current_speaker = fallback_speaker
        current_text = []
        label_pattern = re.compile(r"^\s*(?:\[([^\]]+)\]|([A-Za-z\u0904-\u0939][\w\u0900-\u0963 .'-]{0,60}))\s*:\s*(.*)$")

        for line in (text or "").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            match = label_pattern.match(stripped)
            if match:
                if current_text:
                    turns.append({"speaker": current_speaker, "text": " ".join(current_text).strip()})
                current_speaker = (match.group(1) or match.group(2)).strip()
                current_text = [match.group(3).strip()] if match.group(3).strip() else []
            else:
                current_text.append(stripped)

        if current_text:
            turns.append({"speaker": current_speaker, "text": " ".join(current_text).strip()})
        return [turn for turn in turns if turn["text"]]

    @classmethod
    def release_local_model(cls):
        # Drop the previous cached model before allocating another one.
        cls._faster_whisper_model = None
        cls._faster_whisper_model_name = None
        cls._pipeline = None
        cls._current_model = None
        gc.collect()

    @staticmethod
    def is_memory_error(exc):
        message = str(exc).lower()
        return isinstance(exc, MemoryError) or any(term in message for term in (
            "mkl_malloc", "failed to allocate memory", "out of memory",
            "bad_alloc", "cannot allocate memory", "not enough memory",
        ))

    def transcribe_auto(self, file_path, progress=None, initial_prompt=None):
        """One local workflow; retry the entire recording once on memory pressure."""
        report = progress or (lambda fraction, message: None)
        with self._local_job_lock:
            for name in (self.AUTO_MODEL, self.FALLBACK_MODEL):
                try:
                    result = self.transcribe_local_fast(
                        file_path, model_name=name, progress=report,
                        initial_prompt=initial_prompt, clean_audio=False, balanced=True,
                    )
                    result["backend"] = f"Local Faster-Whisper ({name}, automatic)"
                    result["model_used"] = name
                    result["memory_fallback"] = name == self.FALLBACK_MODEL
                    # Do not keep Whisper in RAM while Ollama/NLP analyze the text.
                    self.release_local_model()
                    return result
                except Exception as exc:
                    if not self.is_memory_error(exc):
                        self.release_local_model()
                        raise
                # The exception traceback has left scope before releasing the model.
                self.release_local_model()
                if name == self.AUTO_MODEL:
                    report(0.0, "Low memory detected. Retrying from the start with a lighter model…")
            raise RuntimeError("Not enough memory even with the lighter model. Close unused apps "
                               "and stop idle Ollama models, then retry. No meeting was overwritten.")

    def transcribe_local_fast(self, file_path, model_name=None, progress=None, *, accurate=False, language=None, initial_prompt=None, clean_audio=False, balanced=False):
        """Decode just the audio stream once. Buffer at most one speech block."""
        import av
        import numpy as np
        self.validate_audio_file(file_path)
        if WhisperModel is None:
            raise RuntimeError("Install faster-whisper to use fast local transcription.")
        report = progress or (lambda fraction, message: None)
        name = model_name or config.WHISPER_MODEL
        rate = 16000
        block_size = rate * (30 if balanced else min(180, max(30, int(config.AUDIO_CHUNK_SECONDS))))
        segments = []
        count = offset = 0
        report(0.0, "Opening audio track…")
        with av.open(str(file_path)) as media:
            if not media.streams.audio:
                raise ValueError("This recording has no audio track.")
            stream = media.streams.audio[0]
            if balanced:
                stream.codec_context.thread_count = 1
            duration = (float(stream.duration * stream.time_base) if stream.duration
                        else (media.duration or 0) / av.time_base)
            report(0.0, f"Loading {name} model (first use may download it)…")
            model = self.get_pipeline(name)

            def update(seconds, stage):
                label = self._timestamp(seconds)
                if duration > 0:
                    label += " / " + self._timestamp(duration)
                report(min(0.99, seconds / duration) if duration > 0 else 0.0,
                       f"{stage} · {label}")

            def blocks():
                resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
                buffer = np.empty(block_size, dtype=np.float32)
                filled = 0
                from itertools import chain
                for frame in chain(media.decode(stream), [None]):
                    if frame is not None:
                        frame.pts = None
                    for out in resampler.resample(frame):
                        samples = out.to_ndarray().reshape(-1)
                        while samples.size:
                            size = min(block_size - filled, samples.size)
                            buffer[filled:filled+size] = samples[:size]
                            samples = samples[size:]
                            filled += size
                            if filled == block_size:
                                yield buffer
                                filled = 0
                if filled:
                    yield buffer[:filled]

            detected = language
            update(0, "Decoding audio")
            for audio in blocks():
                count += 1
                base = offset / rate
                update(base, f"Transcribing part {count}")
                from transcript_quality import preprocess, transcribe_options
                options = transcribe_options(accurate, detected or ("en" if name.endswith(".en") else None), initial_prompt)
                if balanced:
                    options.update(beam_size=1, best_of=1, word_timestamps=False, condition_on_previous_text=False)
                turns, info = model.transcribe(preprocess(audio, rate) if clean_audio else audio, **options)
                if balanced and not detected and getattr(info, "language_probability", 0) >= 0.8:
                    detected = getattr(info, "language", None)
                for turn in turns:
                    line = turn.text.strip()
                    if line:
                        segments.append(dict(speaker="Unknown", text=line,
                            start=self._timestamp(base+turn.start),
                            end=self._timestamp(base+turn.end)))
                    update(base+turn.end, f"Transcribing part {count}")
                offset += len(audio)
                update(offset/rate, "Reading next part")
        if not segments:
            raise ValueError("No speech detected. Check that the recording has clear speech.")
        transcript = "\n\n".join(s["text"] for s in segments)
        result = dict(transcript=transcript, segments=segments, duration_seconds=offset/rate,
                      detected_language=self.detect_language(transcript), chunk_count=count,
                      timing="Whisper segment times", backend="Local Faster-Whisper (high accuracy)" if accurate else "Local Faster-Whisper",
                      diarization={"enabled": False, "source": "unavailable"})
        report(1.0, "Transcript ready")
        return result

    def transcribe_file_detailed(self, file_path: str, model_name: str = None, diarize=False) -> dict:
        """Transcribe every chronological chunk and retain source timestamps.

        The returned transcript is the complete source transcript. Chunk metadata
        is additive, so callers that only need the old string API can still use
        ``transcribe_file`` unchanged.
        """
        self.validate_audio_file(file_path)
        temporary = diarize and bool(self._request_key) and config.SPEECH_TO_TEXT_PROVIDER.strip().lower() in ("openai", "auto")
        use_cloud = self._has_openai_api_key() or temporary
        if diarize and not use_cloud:
            raise ValueError("Speaker separation requires OpenAI transcription enabled and an API key.")
        duration = self._estimate_duration(file_path)
        chunk_duration = (
            self._api_chunk_duration(file_path, duration, config.AUDIO_CHUNK_SECONDS)
            if use_cloud
            else config.AUDIO_CHUNK_SECONDS
        )
        chunk_paths = self._segment_audio_file(file_path, chunk_duration)
        if duration <= 0:
            duration = sum(self._estimate_duration(path) for path in chunk_paths)
        chunks = []
        try:
            for index, chunk_path in enumerate(chunk_paths):
                if use_cloud:
                    try:
                        text = self._diarize(chunk_path) if diarize else self._transcribe_with_openai(chunk_path)
                    except Exception as exc:
                        if isinstance(exc, (ValueError, OSError, subprocess.CalledProcessError)):
                            raise RuntimeError("Audio preparation failed. Check the audio track or try WAV.") from exc
                        if isinstance(exc, RuntimeError) and str(exc).startswith("No speaker labels returned"):
                            raise
                        code = getattr(exc, "status_code", None)
                        message = {
                            400: "OpenAI rejected the audio or request. Check the recording and OpenAI package version.",
                            401: "OpenAI rejected the API key. Check the key and try again.",
                            403: "This API project lacks transcription access.",
                            404: "The requested transcription model is unavailable for this project.",
                            413: "The recording chunk exceeds the upload limit.",
                            429: "Check API credit and rate limits before retrying."
                        }.get(code, "OpenAI transcription failed. Check the connection and model availability.")
                        raise RuntimeError(message) from exc
                else:
                    text = self._transcribe_local_whisper(chunk_path, model_name)
                start = index * chunk_duration
                end = min(start + chunk_duration, duration) if duration else start + chunk_duration
                if isinstance(text,list):
                    for begin,finish,label,words in text:
                        if diarize:
                            # Speaker IDs from different API calls cannot safely be linked.
                            label = f"Speaker {index+1} {label}" if len(chunk_paths)>1 else f"Speaker {label}"
                        chunks.append(dict(speaker=label,start=self._timestamp(start+begin),
                            end=self._timestamp(start+finish),text=words))
                    continue
                turns = self.parse_speaker_turns(text)
                for turn in turns:
                    chunks.append({
                        "speaker": turn["speaker"],
                        "start": self._timestamp(start),
                        "end": self._timestamp(end),
                        "text": turn["text"],
                    })
        finally:
            for chunk_path in chunk_paths:
                if chunk_path != file_path and os.path.exists(chunk_path):
                    try:
                        os.remove(chunk_path)
                    except OSError:
                        pass

        segments = [chunk for chunk in chunks if chunk["text"]]
        transcript = "\n\n".join((chunk["speaker"]+": " if chunk["speaker"]!="Unknown" else "")+chunk["text"] for chunk in segments).strip()
        if not transcript:
            raise ValueError("The audio file produced an empty transcript. Please check the recording quality and try again.")
        return {
            "transcript": transcript,
            "segments": segments,
            "duration_seconds": duration,
            "detected_language": self.detect_language(transcript),
            "chunk_count": len(chunk_paths),
            "timing": ("Speaker turn times" if diarize else "Approximate chunk times" if use_cloud else "Whisper segment times"),
            "diarization": {
                "enabled": any(segment["speaker"] != "Unknown" for segment in segments),
                "source": "OpenAI speaker separation" if diarize else "explicit transcript labels" if any(segment["speaker"] != "Unknown" for segment in segments) else "unavailable",
            },
        }

    def transcribe_file(self, file_path: str, model_name: str = None) -> str:
        return self.transcribe_file_detailed(file_path,model_name)["transcript"]

    def transcribe_file_auto_tier(self, file_path: str, model_name: str = None) -> dict:
        """Return transcript plus the selected backend for visibility and future tuning."""
        backend = self.get_backend_preference()
        transcript = self.transcribe_file(file_path, model_name)
        return {
            "transcript": transcript,
            "backend": backend,
            "model": model_name or config.WHISPER_MODEL,
        }
