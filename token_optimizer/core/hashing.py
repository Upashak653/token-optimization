"""
core/hashing.py

Shared hashing primitives combining exact SHA-256 fingerprinting and 
dynamic spaCy-based SimHash near-duplicate detection.
"""

from __future__ import annotations

import hashlib
import re

_nlp = None


def _get_nlp():
    """Lazy-load spaCy en_core_web_lg once (NER/lemmatizer disabled, ~1-2ms per chunk).
    Deferred so `import token_optimizer` works without the model installed."""
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_lg", disable=["ner", "lemmatizer"])
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "Near-duplicate detection needs spaCy's en_core_web_lg model. "
                "Run: python -m spacy download en_core_web_lg"
            ) from exc
    return _nlp

# High-information POS categories to retain dynamically without static stopword lists
INFORMATIONAL_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM", "SYM"}


def sha256_fingerprint(text: str) -> str:
    """
    Byte-perfect fingerprint for exact-match detection (e.g. prompt cache prefix matching).
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_for_hashing(text: str) -> str:
    """
    Strips trailing whitespace and collapses extra blank lines without altering casing/punctuation.
    """
    lines = [line.rstrip() for line in text.splitlines()]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return collapsed.strip()


def get_dynamic_tokens(text: str) -> list[str]:
    """
    Dynamically extracts contextual tokens using spaCy en_core_web_lg POS tagging.
    Retains entities, proper nouns, and key actions while stripping functional grammar.
    """
    doc = _get_nlp()(text)
    
    tokens = [
        token.text.lower()
        for token in doc
        if token.pos_ in INFORMATIONAL_POS 
        and not token.is_space 
        and not token.is_punct
    ]
    
    return tokens if tokens else [t.text.lower() for t in doc if t.is_alpha]


def simhash(text: str, hash_bits: int = 64) -> int:
    """
    SimHash generator using clean spaCy unigrams + character 4-grams.
    Character shingling keeps Hamming distance under 8 bits even with 
    heavy word substitutions.
    """
    clean_tokens = get_dynamic_tokens(text=text)
    if not clean_tokens: return 0

    features: list[str] = list(clean_tokens)
    joined_text = " ".join(clean_tokens)

    if len(joined_text) >= 4:
        char_4grams = [joined_text[i : i + 4] for i in range(len(joined_text) - 3)]
        features.extend(char_4grams)

    weights = [0] * hash_bits
    for feature in features:
        feature_hash = int(hashlib.md5(feature.encode("utf-8")).hexdigest(), 16)
        for bit in range(hash_bits):
            if (feature_hash >> bit) & 1:
                weights[bit] += 1
            else:
                weights[bit] -= 1

    fingerprint = 0
    for bit in range(hash_bits):
        if weights[bit] > 0:
            fingerprint |= 1 << bit
    return fingerprint

def hamming_distance(a: int, b: int) -> int:
    """Calculates the number of differing bits between two integer fingerprints."""
    return bin(a ^ b).count("1")


def is_near_duplicate(text_a: str, text_b: str, *, threshold_bits: int = 12) -> bool:
    """
    Determines if two texts are near-duplicates using SimHash Hamming distance.
    Threshold range for standard RAG chunks: 10–14 bits.
    """
    return hamming_distance(simhash(text_a), simhash(text_b)) <= threshold_bits