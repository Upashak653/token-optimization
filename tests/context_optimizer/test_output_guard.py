"""
Unit tests for token_optimizer.context_optimizer.output_guard.

Uses the REAL llm-guard library. BanSubstrings is pure string matching
-- always runs. Sensitive and MaliciousURLs need HuggingFace model
downloads on first use; in network-restricted environments they fail
to load, and this module is specifically designed to degrade
gracefully when that happens -- tests account for both outcomes.
"""
import pytest

from token_optimizer.context_optimizer.output_guard import OutputGuard, OutputGuardResult


class TestLazyLoading:
    def test_construction_loads_nothing(self):
        guard = OutputGuard()
        assert guard._ban_substrings_scanner is None
        assert guard._sensitive_scanner is None
        assert guard._malicious_urls_scanner is None

    def test_ban_substrings_scanner_loads_after_first_scan(self):
        guard = OutputGuard()
        guard.scan("prompt", "clean output")
        assert guard._ban_substrings_scanner is not None


class TestBanSubstrings:
    """Pure string matching -- no model, no network, always runs."""

    @classmethod
    def setup_class(cls):
        cls.guard = OutputGuard()

    def test_clean_output_is_safe(self):
        result = self.guard.scan("prompt", "This is a normal public summary.")
        assert result.is_safe is True
        assert "banned_substrings" not in result.triggered_scanners

    def test_default_banned_substring_is_caught(self):
        result = self.guard.scan(
            "prompt", "This document is confidential and for internal use only."
        )
        assert result.is_safe is False
        assert "banned_substrings" in result.triggered_scanners

    def test_custom_banned_substrings_are_respected(self):
        guard = OutputGuard(banned_substrings=["project codename zeus"])
        result = guard.scan("prompt", "This relates to project codename zeus.")
        assert result.is_safe is False
        assert "banned_substrings" in result.triggered_scanners

    def test_custom_banned_substrings_replace_defaults_not_merge(self):
        # Confirms passing a custom list REPLACES the default one --
        # "confidential" (a default) should NOT be caught if a caller
        # provided their own, different substring list.
        guard = OutputGuard(banned_substrings=["something else entirely"])
        result = guard.scan("prompt", "This document is confidential.")
        assert "banned_substrings" not in result.triggered_scanners

    def test_returns_output_guard_result_instance(self):
        result = self.guard.scan("prompt", "output")
        assert isinstance(result, OutputGuardResult)


class TestGracefulDegradation:
    def test_scan_never_raises_regardless_of_optional_scanner_availability(self):
        guard = OutputGuard()
        result = guard.scan("prompt", "any output text")
        assert isinstance(result, OutputGuardResult)

    def test_availability_flags_are_booleans(self):
        guard = OutputGuard()
        result = guard.scan("prompt", "output")
        assert isinstance(result.sensitive_scanner_available, bool)
        assert isinstance(result.malicious_urls_scanner_available, bool)

    def test_availability_flags_match_actual_loaded_state(self):
        guard = OutputGuard()
        result = guard.scan("prompt", "output")
        assert result.sensitive_scanner_available == (guard._sensitive_scanner is not None)
        assert result.malicious_urls_scanner_available == (
            guard._malicious_urls_scanner is not None
        )

    def test_ban_substrings_still_works_if_other_scanners_unavailable(self):
        # Core promise: one scanner failing to load must not take down
        # the others.
        guard = OutputGuard()
        result = guard.scan("prompt", "This is confidential.")
        assert "banned_substrings" in result.triggered_scanners

    def test_failed_loads_are_cached_not_retried_every_call(self):
        guard = OutputGuard()
        guard.scan("prompt", "first call")
        sensitive_failed_state = guard._sensitive_scanner_load_failed
        urls_failed_state = guard._malicious_urls_scanner_load_failed
        guard.scan("prompt", "second call")
        if sensitive_failed_state:
            assert guard._sensitive_scanner_load_failed is True
        if urls_failed_state:
            assert guard._malicious_urls_scanner_load_failed is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])