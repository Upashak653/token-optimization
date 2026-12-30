"""
Unit tests for token_optimizer.context_optimizer.content_type_router.

Includes a regression test pinning the bug found and fixed while
building this module: the original code-detection logic only counted
punctuation-per-line signals (braces/semicolons), which under-detects
Python -- most Python lines have neither, so a real Python function
was misclassified as prose until an indentation-based signal was added.
"""
import pytest

from token_optimizer.context_optimizer.content_type_router import (
    ContentAwareCompressor,
    ContentType,
    compress_code,
    compress_json,
    detect_content_type,
)


# --- detect_content_type --------------------------------------------------

class TestDetectContentType:
    def test_empty_string_is_prose(self):
        assert detect_content_type("") == ContentType.PROSE

    def test_plain_prose_is_detected_as_prose(self):
        text = "Hello, thank you for contacting support today. We appreciate your patience."
        assert detect_content_type(text) == ContentType.PROSE

    def test_valid_json_object_is_detected(self):
        assert detect_content_type('{"a": 1, "b": 2}') == ContentType.JSON

    def test_valid_json_array_is_detected(self):
        assert detect_content_type('[1, 2, 3]') == ContentType.JSON

    def test_json_like_but_invalid_falls_through_to_other_checks(self):
        # Starts with { but isn't valid JSON -- should not crash, and
        # should not be misreported as JSON.
        text = "{not actually valid json at all, just prose in braces"
        assert detect_content_type(text) != ContentType.JSON

    def test_python_function_is_detected_as_code(self):
        # Regression test: this exact input was misclassified as PROSE
        # before the indentation-signal fix, since Python lines rarely
        # end in braces/semicolons the way the original patterns expected.
        code = (
            "def calculate_total(items):\n"
            "    total = 0\n"
            "    for item in items:\n"
            "        total += item.price\n"
            "    return total"
        )
        assert detect_content_type(code) == ContentType.CODE

    def test_javascript_style_code_is_detected(self):
        code = (
            "function add(a, b) {\n"
            "    return a + b;\n"
            "}"
        )
        assert detect_content_type(code) == ContentType.CODE

    def test_prose_with_occasional_punctuation_is_not_misdetected_as_code(self):
        # A single semicolon or brace-like character in prose shouldn't
        # be enough to trigger CODE classification.
        text = "The meeting; scheduled for 3pm, was moved. Please plan accordingly for this change."
        assert detect_content_type(text) == ContentType.PROSE

    def test_multiline_prose_paragraph_is_not_misdetected_as_code(self):
        text = (
            "This is the first line of a paragraph.\n"
            "This is the second line, continuing the thought.\n"
            "And a third line to wrap up the point being made."
        )
        assert detect_content_type(text) == ContentType.PROSE


# --- compress_json -----------------------------------------------------------

class TestCompressJson:
    def test_minifies_whitespace(self):
        text = '{\n  "a": 1,\n  "b": 2\n}'
        result = compress_json(text, token_budget=1000)
        assert result.compressed_text == '{"a":1,"b":2}'

    def test_minification_alone_satisfies_budget_when_sufficient(self):
        text = '{\n  "a": 1\n}'
        result = compress_json(text, token_budget=1000)
        assert result.compressed_tokens <= result.original_tokens

    def test_truncates_long_arrays_when_over_budget(self):
        items = [{"id": i, "name": f"item{i}"} for i in range(20)]
        text = __import__("json").dumps({"items": items}, indent=2)
        result = compress_json(text, token_budget=20, max_array_items=3)
        parsed = __import__("json").loads(result.compressed_text)
        # 3 real items + 1 "more items" marker string = 4 entries
        assert len(parsed["items"]) == 4
        assert "more items" in parsed["items"][-1]

    def test_invalid_json_falls_back_to_original_unchanged(self):
        text = "not valid json { at all"
        result = compress_json(text, token_budget=5)
        assert result.compressed_text == text

    def test_nested_arrays_are_truncated_too(self):
        text = __import__("json").dumps(
            {"outer": {"inner_list": list(range(10))}}
        )
        result = compress_json(text, token_budget=5, max_array_items=2)
        parsed = __import__("json").loads(result.compressed_text)
        assert len(parsed["outer"]["inner_list"]) == 3  # 2 items + marker

    def test_original_tokens_reflects_pre_compression_size(self):
        text = '{\n  "a": 1,\n  "b": 2,\n  "c": 3\n}'
        result = compress_json(text, token_budget=1)
        assert result.original_tokens == max(len(text) // 4, 1)


# --- compress_code -----------------------------------------------------------

class TestCompressCode:
    def test_strips_python_comments(self):
        code = "x = 1  # this is a comment\ny = 2"
        result = compress_code(code, token_budget=1000)
        assert "#" not in result.compressed_text

    def test_strips_javascript_comments(self):
        code = "let x = 1; // this is a comment\nlet y = 2;"
        result = compress_code(code, token_budget=1000)
        assert "//" not in result.compressed_text

    def test_removes_blank_lines(self):
        code = "x = 1\n\n\ny = 2"
        result = compress_code(code, token_budget=1000)
        assert "\n\n" not in result.compressed_text

    def test_preserves_functional_code_lines(self):
        code = "def foo():\n    # comment\n    return 42"
        result = compress_code(code, token_budget=1000)
        assert "def foo():" in result.compressed_text
        assert "return 42" in result.compressed_text

    def test_does_not_strip_hash_inside_string_literal_incorrectly_documented_limitation(self):
        # KNOWN LIMITATION, not silently hidden: this is a naive
        # regex-based stripper, not a real parser -- a "#" inside a
        # string literal WILL be incorrectly treated as a comment start.
        # Documented here so this behavior is a known tradeoff, not a
        # surprise discovered later.
        code = 'x = "value # not a comment"'
        result = compress_code(code, token_budget=1000)
        assert "not a comment" not in result.compressed_text  # demonstrates the limitation

    def test_empty_code_returns_empty_result(self):
        result = compress_code("", token_budget=100)
        assert result.compressed_text == ""


# --- ContentAwareCompressor (dispatch) ------------------------------------------

class TestContentAwareCompressor:
    def setup_method(self):
        self.cac = ContentAwareCompressor()

    def test_routes_prose_to_prose_compressor(self):
        text = "Hello, thank you for contacting support today. Payment amount was $52,000."
        content_type, result = self.cac.compress(text, token_budget=10)
        assert content_type == ContentType.PROSE

    def test_routes_json_to_json_compressor(self):
        text = '{"a": 1, "b": 2}'
        content_type, result = self.cac.compress(text, token_budget=1000)
        assert content_type == ContentType.JSON
        assert result.compressed_text == '{"a":1,"b":2}'

    def test_routes_code_to_code_compressor(self):
        code = "def foo():\n    # comment\n    return 1"
        content_type, result = self.cac.compress(code, token_budget=1000)
        assert content_type == ContentType.CODE
        assert "#" not in result.compressed_text

    def test_returns_tuple_of_content_type_and_result(self):
        result = self.cac.compress("Some prose text here.", token_budget=100)
        assert isinstance(result, tuple)
        assert len(result) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])