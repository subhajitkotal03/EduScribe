"""Unit tests for translation sentence splitting, caching, and IndicTrans2->NLLB fallback."""

from unittest.mock import patch

from eduscribe.stages.translate import split_sentences_for_translation, translate_texts


def test_split_sentences_respects_max_chars():
    long_text = "word " * 120 + "end. Short sentence."
    parts = split_sentences_for_translation(long_text, max_chars=200)
    assert len(parts) >= 3
    assert all(len(p) <= 210 for p in parts)


def test_fallback_when_indictrans2_unavailable(tmp_path):
    calls = []

    class DummyTranslator:
        def __init__(self, backend, model_name, **kwargs):
            self.backend = backend
            self.model_name = model_name

        def load(self):
            calls.append(self.backend)
            if self.backend == "indictrans2":
                raise OSError("401 Gated repo")

        def translate_batch(self, texts, max_length=256):
            return [f"বাংলা: {t}" for t in texts]

        def close(self):
            pass

    cache_file = tmp_path / "translation_cache.json"
    with patch("eduscribe.stages.translate.BatchTranslator", DummyTranslator):
        out, backend, _ = translate_texts(
            ["Hello students.", "Today we study graphs."],
            preferred_backend="auto",
            device="cpu",
            hf_token="hf_test_token",
            cache_path=cache_file,
        )
    assert calls == ["indictrans2", "nllb"]
    assert backend.startswith("nllb:")
    assert out[0].startswith("বাংলা:")
    assert cache_file.exists()

    # Second call should serve purely from cache
    calls.clear()
    with patch("eduscribe.stages.translate.BatchTranslator", DummyTranslator):
        out2, backend2, _ = translate_texts(
            ["Hello students."],
            preferred_backend="auto",
            device="cpu",
            hf_token="hf_test_token",
            cache_path=cache_file,
        )
    assert calls == []
    assert backend2 == "cache"
    assert out2 == [out[0]]