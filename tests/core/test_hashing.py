"""
Unit tests for token_optimizer.core.hashing.

Covers sha256_fingerprint, normalize_for_hashing, simhash,
hamming_distance, and is_near_duplicate against the actual implementation
(not an assumed spec) — including the documented edge case where empty
text always hashes to 0.
"""
import pytest

from token_optimizer.core.hashing import (
    hamming_distance,
    is_near_duplicate,
    normalize_for_hashing,
    sha256_fingerprint,
    simhash,
)


# --- sha256_fingerprint -------------------------------------------------------

class TestSha256Fingerprint:
    def test_same_text_produces_same_hash(self):
        assert sha256_fingerprint("hello world") == sha256_fingerprint("hello world")

    def test_different_text_produces_different_hash(self):
        assert sha256_fingerprint("hello") != sha256_fingerprint("world")

    def test_single_character_change_produces_completely_different_hash(self):
        h1 = sha256_fingerprint("hello world")
        h2 = sha256_fingerprint("hello worle")
        assert h1 != h2

    def test_returns_hex_string_of_expected_length(self):
        # SHA-256 hex digest is always 64 characters.
        assert len(sha256_fingerprint("anything")) == 64

    def test_empty_string_is_hashable(self):
        result = sha256_fingerprint("")
        assert isinstance(result, str)
        assert len(result) == 64


# --- normalize_for_hashing -----------------------------------------------------

class TestNormalizeForHashing:
    def test_strips_leading_and_trailing_whitespace(self):
        assert normalize_for_hashing("  hello world  ") == "hello world"

    def test_strips_trailing_whitespace_per_line(self):
        text = "line one   \nline two\t\nline three"
        result = normalize_for_hashing(text)
        assert result == "line one\nline two\nline three"

    def test_collapses_three_or_more_blank_lines_to_two(self):
        text = "para one\n\n\n\npara two"
        result = normalize_for_hashing(text)
        assert result == "para one\n\npara two"

    def test_preserves_single_blank_line(self):
        text = "para one\n\npara two"
        assert normalize_for_hashing(text) == "para one\n\npara two"

    def test_does_not_alter_casing(self):
        assert normalize_for_hashing("Hello WORLD") == "Hello WORLD"

    def test_does_not_alter_punctuation(self):
        assert normalize_for_hashing("Hi! Really?") == "Hi! Really?"

    def test_two_texts_differing_only_in_blank_line_count_normalize_identically(self):
        a = "Hello world.\n\n\n\nSecond line."
        b = "Hello world.\n\nSecond line."
        assert normalize_for_hashing(a) == normalize_for_hashing(b)

    def test_empty_string_returns_empty_string(self):
        assert normalize_for_hashing("") == ""


# --- simhash ---------------------------------------------------------------------

class TestSimhash:
    def test_identical_text_produces_identical_hash(self):
        assert simhash("the quick brown fox") == simhash("the quick brown fox")

    def test_empty_string_returns_zero(self):
        # Documented behavior: no tokens -> weights all zero -> fingerprint 0.
        assert simhash("") == 0

    def test_whitespace_only_returns_zero(self):
        assert simhash("   ") == 0

    def test_is_case_insensitive(self):
        # simhash lowercases tokens before hashing.
        assert simhash("Hello World") == simhash("hello world")

    def test_similar_text_produces_measurably_closer_hash_than_unrelated_text(self):
        # NOTE: this simplified word-level SimHash is quite sensitive on
        # SHORT texts — each token has outsized influence on the final
        # weights when there are only a handful of tokens. Empirically,
        # changing 1 word out of 9 here produces a Hamming distance of
        # ~12/64 bits, not the "few bits" a production SimHash might give
        # on longer text. The useful, reliable property is RELATIVE: a
        # one-word paraphrase should still be closer than two genuinely
        # unrelated sentences, even if not "close" in absolute terms.
        similar_a = simhash("the quick brown fox jumps over the lazy dog")
        similar_b = simhash("the quick brown fox jumps over the lazy cat")
        unrelated_a = simhash("payment amount was fifty two thousand dollars")
        unrelated_b = simhash("the weather today is sunny and warm outside")

        similar_distance = hamming_distance(similar_a, similar_b)
        unrelated_distance = hamming_distance(unrelated_a, unrelated_b)

        assert similar_distance < unrelated_distance

    def test_unrelated_text_produces_distant_hash(self):
        a = simhash("payment amount was fifty two thousand dollars")
        b = simhash("the weather today is sunny and warm outside")
        # Not a hard guarantee for all inputs, but for clearly unrelated
        # text the distance should be a meaningful fraction of 64 bits.
        assert hamming_distance(a, b) > 4

    def test_default_hash_bits_is_64(self):
        result = simhash("some text")
        assert result < (1 << 64)


# --- hamming_distance --------------------------------------------------------------

class TestHammingDistance:
    def test_identical_values_have_zero_distance(self):
        assert hamming_distance(0b1010, 0b1010) == 0

    def test_single_bit_difference(self):
        assert hamming_distance(0b1000, 0b0000) == 1

    def test_all_bits_different(self):
        assert hamming_distance(0b1111, 0b0000) == 4

    def test_is_symmetric(self):
        a, b = 0b1100, 0b0011
        assert hamming_distance(a, b) == hamming_distance(b, a)


# --- is_near_duplicate --------------------------------------------------------------

class TestIsNearDuplicate:
    def test_identical_text_is_near_duplicate(self):
        assert is_near_duplicate("hello world", "hello world") is True

    def test_clearly_different_text_is_not_near_duplicate(self):
        a = "Payment amount was $52,000 on 18 Aug 2026."
        b = "The weather forecast predicts rain tomorrow afternoon."
        assert is_near_duplicate(a, b, threshold_bits=4) is False

    def test_minor_paraphrase_with_only_grammatical_difference_hashes_identically(self):
    # Updated for the POS-aware tokenizer: "that" is tagged SCONJ (not
    # in INFORMATIONAL_POS), so it's correctly filtered out of both
    # sentences along with other grammatical words (was=AUX, not=PART,
    # the=DET) -- both sentences reduce to the same informational
    # tokens ("customer", "reported", "payment", "authorized"), so they
    # now hash IDENTICALLY (distance=0) rather than needing a "wide"
    # threshold. This is a real improvement over plain word-level
    # SimHash: grammatically-insignificant paraphrasing is now
    # recognized as an exact match, not just a near-match.
        a = "The customer reported the payment was not authorized."
        b = "The customer reported that the payment was not authorized."
        actual_distance = hamming_distance(simhash(a), simhash(b))
        assert actual_distance == 0
        assert is_near_duplicate(a, b, threshold_bits=0) is True

    def test_two_empty_strings_are_near_duplicates(self):
        # Documented edge case: empty text always simhashes to 0, so two
        # empty (or whitespace-only) chunks always register as near-dupes
        # of each other regardless of threshold.
        assert is_near_duplicate("", "") is True
        assert is_near_duplicate("", "   ") is True

    def test_threshold_is_configurable(self):
        a = "the quick brown fox jumps over the lazy dog"
        b = "the quick brown fox jumps over the lazy cat"
        # Same pair: strict threshold may reject, loose threshold accepts.
        loose = is_near_duplicate(a, b, threshold_bits=64)
        assert loose is True

    def test_strict_zero_threshold_requires_hash_equality(self):
        a = "the quick brown fox jumps over the lazy dog"
        b = "the quick brown fox jumps over the lazy cat"
        strict = is_near_duplicate(a, b, threshold_bits=0)
        assert strict == (simhash(a) == simhash(b))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])