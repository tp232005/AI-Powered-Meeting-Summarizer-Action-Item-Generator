"""Fast, model-free tests for the automatic local transcription workflow."""
import unittest
from unittest.mock import patch
from transcription_engine import TranscriptionEngine

class AutoTranscriptionTests(unittest.TestCase):
    def test_default(self):
        engine = TranscriptionEngine()
        with patch.object(engine, "transcribe_local_fast", return_value={"transcript":"hello"}) as transcribe:
            result = engine.transcribe_auto("sample.wav", initial_prompt="Diksha")
            self.assertEqual(result["model_used"], "base")
            self.assertFalse(result["memory_fallback"])
            kwargs = transcribe.call_args.kwargs
            self.assertEqual(kwargs["model_name"], "base")
            self.assertTrue(kwargs["balanced"])
            self.assertEqual(kwargs["initial_prompt"], "Diksha")

    def test_memory_retry(self):
        engine = TranscriptionEngine()
        with patch.object(engine, "transcribe_local_fast", side_effect=[RuntimeError("mkl_malloc: failed to allocate memory"), {"transcript":"hello"}]) as transcribe:
            with patch.object(engine, "release_local_model") as release:
                result = engine.transcribe_auto("sample.mp4")
        self.assertEqual([call.kwargs["model_name"] for call in transcribe.call_args_list], ["base","tiny"])
        self.assertTrue(result["memory_fallback"])
        self.assertEqual(release.call_count, 2)

    def test_second_failure(self):
        engine = TranscriptionEngine()
        with patch.object(engine, "transcribe_local_fast", side_effect=MemoryError), patch.object(engine, "release_local_model"):
            with self.assertRaisesRegex(RuntimeError, "Not enough memory"):
                engine.transcribe_auto("sample.wav")

    def test_other_error_not_retried(self):
        engine = TranscriptionEngine()
        with patch.object(engine, "transcribe_local_fast", side_effect=ValueError("no audio")) as transcribe:
            with self.assertRaisesRegex(ValueError, "no audio"):
                engine.transcribe_auto("sample.mp4")
            transcribe.assert_called_once()

    def test_model_cache_and_thread_limit(self):
        engine = TranscriptionEngine()
        with patch("transcription_engine.WhisperModel") as model:
            try:
                engine.release_local_model()
                first = engine.get_pipeline("base")
                self.assertIs(first, engine.get_pipeline("base"))
                model.assert_called_once()
                self.assertEqual(model.call_args.kwargs["compute_type"], "int8")
                self.assertEqual(model.call_args.kwargs["cpu_threads"], 1)
                self.assertEqual(model.call_args.kwargs["num_workers"], 1)
            finally:
                engine.release_local_model()

if __name__ == "__main__":
    unittest.main()
