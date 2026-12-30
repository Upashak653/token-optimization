"""
Unit tests for token_optimizer.router.escalation_policy.
"""
import pytest

from token_optimizer.router.escalation_policy import (
    EscalationPolicy,
    EscalationStep,
    ThrottleAction,
)


class TestBackoffDelay:
    def test_first_attempt_uses_base_delay(self):
        policy = EscalationPolicy(backoff_base_seconds=1.0)
        assert policy.backoff_delay(1) == 1.0

    def test_delay_doubles_each_attempt(self):
        policy = EscalationPolicy(backoff_base_seconds=1.0)
        assert policy.backoff_delay(2) == 2.0
        assert policy.backoff_delay(3) == 4.0
        assert policy.backoff_delay(4) == 8.0

    def test_custom_base_seconds_scales_correctly(self):
        policy = EscalationPolicy(backoff_base_seconds=0.5)
        assert policy.backoff_delay(1) == 0.5
        assert policy.backoff_delay(2) == 1.0


class TestNextStep:
    def test_attempt_one_returns_first_ladder_action(self):
        policy = EscalationPolicy()
        step = policy.next_step(1)
        assert step.action == ThrottleAction.RETRY_WITH_BACKOFF

    def test_attempt_two_returns_second_ladder_action(self):
        policy = EscalationPolicy()
        step = policy.next_step(2)
        assert step.action == ThrottleAction.SLICE_CONTEXT

    def test_attempt_matching_ladder_length_returns_fail(self):
        policy = EscalationPolicy()  # default ladder has 5 entries
        step = policy.next_step(5)
        assert step.action == ThrottleAction.FAIL

    def test_attempt_beyond_ladder_length_stays_at_fail(self):
        # Should clamp to the last rung, not raise an IndexError.
        policy = EscalationPolicy()
        step = policy.next_step(100)
        assert step.action == ThrottleAction.FAIL

    def test_attempt_zero_raises_value_error(self):
        policy = EscalationPolicy()
        with pytest.raises(ValueError):
            policy.next_step(0)

    def test_negative_attempt_raises_value_error(self):
        policy = EscalationPolicy()
        with pytest.raises(ValueError):
            policy.next_step(-1)

    def test_retry_with_backoff_detail_includes_wait_time(self):
        policy = EscalationPolicy(backoff_base_seconds=1.0)
        step = policy.next_step(1)
        assert "1.0s" in step.detail

    def test_fallback_model_detail_includes_configured_model(self):
        policy = EscalationPolicy(fallback_model="gemini-2.5-flash")
        step = policy.next_step(4)  # 4th rung = ROUTE_TO_FALLBACK_MODEL
        assert "gemini-2.5-flash" in step.detail

    def test_fallback_model_detail_when_not_configured(self):
        policy = EscalationPolicy(fallback_model=None)
        step = policy.next_step(4)
        assert "not configured" in step.detail

    def test_fail_detail_mentions_max_attempts(self):
        policy = EscalationPolicy(max_attempts=4)
        step = policy.next_step(5)
        assert "4" in step.detail

    def test_returns_escalation_step_instance(self):
        policy = EscalationPolicy()
        step = policy.next_step(1)
        assert isinstance(step, EscalationStep)

    def test_custom_ladder_is_respected(self):
        custom_ladder = [ThrottleAction.APPLY_COMPRESSION, ThrottleAction.FAIL]
        policy = EscalationPolicy(ladder=custom_ladder)
        assert policy.next_step(1).action == ThrottleAction.APPLY_COMPRESSION
        assert policy.next_step(2).action == ThrottleAction.FAIL
        assert policy.next_step(3).action == ThrottleAction.FAIL  # clamped


class TestShouldContinue:
    def test_attempt_within_max_returns_true(self):
        policy = EscalationPolicy(max_attempts=4)
        assert policy.should_continue(3) is True

    def test_attempt_at_max_returns_true(self):
        policy = EscalationPolicy(max_attempts=4)
        assert policy.should_continue(4) is True

    def test_attempt_beyond_max_returns_false(self):
        policy = EscalationPolicy(max_attempts=4)
        assert policy.should_continue(5) is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])