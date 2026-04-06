"""Tests for pure functions in meeting_transcriber.identify"""
import numpy as np
import pytest

from meeting_transcriber.identify import _cosine_similarity, _find_sample_quote


# ---------------------------------------------------------------------------
# _cosine_similarity()
# ---------------------------------------------------------------------------

class TestCosineSimilarity:
    def test_identical_vectors_returns_one(self):
        v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        assert _cosine_similarity(v, v) == pytest.approx(1.0)

    def test_opposite_vectors_returns_minus_one(self):
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        assert _cosine_similarity(v, -v) == pytest.approx(-1.0)

    def test_orthogonal_vectors_returns_zero(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        assert _cosine_similarity(a, b) == pytest.approx(0.0)

    def test_zero_vector_a_returns_zero(self):
        a = np.zeros(4, dtype=np.float32)
        b = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        assert _cosine_similarity(a, b) == 0.0

    def test_zero_vector_b_returns_zero(self):
        a = np.array([1.0, 2.0], dtype=np.float32)
        b = np.zeros(2, dtype=np.float32)
        assert _cosine_similarity(a, b) == 0.0

    def test_both_zero_vectors_returns_zero(self):
        z = np.zeros(3, dtype=np.float32)
        assert _cosine_similarity(z, z) == 0.0

    def test_known_value(self):
        # [1,1] vs [1,0]: cos θ = 1/√2 ≈ 0.7071
        a = np.array([1.0, 1.0], dtype=np.float32)
        b = np.array([1.0, 0.0], dtype=np.float32)
        assert _cosine_similarity(a, b) == pytest.approx(1.0 / np.sqrt(2), abs=1e-5)

    def test_returns_float(self):
        v = np.array([1.0, 0.0], dtype=np.float32)
        result = _cosine_similarity(v, v)
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# _find_sample_quote()
# ---------------------------------------------------------------------------

class TestFindSampleQuote:
    def _segs(self, items):
        return [{"speaker_label": label, "text": text} for label, text in items]

    def test_returns_first_matching_text(self):
        segs = self._segs([
            ("SPEAKER_00", "Hello world."),
            ("SPEAKER_00", "Second line."),
        ])
        assert _find_sample_quote(segs, "SPEAKER_00") == "Hello world."

    def test_skips_empty_text(self):
        segs = self._segs([
            ("SPEAKER_00", "  "),
            ("SPEAKER_00", "Real content."),
        ])
        assert _find_sample_quote(segs, "SPEAKER_00") == "Real content."

    def test_skips_other_speakers(self):
        segs = self._segs([
            ("SPEAKER_01", "Wrong speaker."),
            ("SPEAKER_00", "Right speaker."),
        ])
        assert _find_sample_quote(segs, "SPEAKER_00") == "Right speaker."

    def test_label_not_found_returns_fallback(self):
        segs = self._segs([("SPEAKER_01", "Hello.")])
        result = _find_sample_quote(segs, "SPEAKER_99")
        assert result == "(no sample available)"

    def test_empty_segment_list_returns_fallback(self):
        assert _find_sample_quote([], "SPEAKER_00") == "(no sample available)"

    def test_strips_whitespace_from_result(self):
        segs = self._segs([("SPEAKER_00", "  Hello.  ")])
        assert _find_sample_quote(segs, "SPEAKER_00") == "Hello."
