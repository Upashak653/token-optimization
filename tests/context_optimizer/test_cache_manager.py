"""
Unit tests for token_optimizer.context_optimizer.cache_manager.

Expiry tests construct CacheHandle with a manually-set created_at in the
past rather than sleeping — deterministic and fast, avoids flaky
time-based tests.
"""
from datetime import datetime, timedelta, timezone

import pytest

from token_optimizer.context_optimizer.cache_manager import (
    MIN_CACHEABLE_TOKENS,
    CacheHandle,
    CacheLifecycleManager,
)


def make_past_handle(
    cache_key: str = "key1",
    provider_cache_name: str | None = "provider-cache-1",
    minutes_ago: float = 90,
    ttl_minutes: int = 60,
) -> CacheHandle:
    """Build a handle whose created_at is `minutes_ago` in the past, so
    is_expired can be tested deterministically without sleeping."""
    return CacheHandle(
        cache_key=cache_key,
        provider_cache_name=provider_cache_name,
        token_count=40_000,
        created_at=datetime.now(timezone.utc) - timedelta(minutes=minutes_ago),
        ttl_minutes=ttl_minutes,
    )


# --- CacheHandle ---------------------------------------------------------------

class TestCacheHandle:
    def test_expires_at_is_created_at_plus_ttl(self):
        now = datetime.now(timezone.utc)
        handle = CacheHandle(cache_key="k", created_at=now, ttl_minutes=60)
        assert handle.expires_at == now + timedelta(minutes=60)

    def test_fresh_handle_is_not_expired(self):
        handle = CacheHandle(cache_key="k", ttl_minutes=60)
        assert handle.is_expired is False

    def test_handle_past_ttl_is_expired(self):
        handle = make_past_handle(minutes_ago=90, ttl_minutes=60)
        assert handle.is_expired is True

    def test_handle_within_ttl_is_not_expired(self):
        handle = make_past_handle(minutes_ago=30, ttl_minutes=60)
        assert handle.is_expired is False

    def test_is_active_requires_provider_cache_name(self):
        handle = CacheHandle(cache_key="k", provider_cache_name=None, ttl_minutes=60)
        assert handle.is_active is False

    def test_is_active_requires_not_expired(self):
        handle = make_past_handle(minutes_ago=90, ttl_minutes=60)
        assert handle.is_active is False

    def test_is_active_true_when_both_conditions_met(self):
        handle = CacheHandle(
            cache_key="k", provider_cache_name="provider-name", ttl_minutes=60
        )
        assert handle.is_active is True

    def test_default_ttl_is_sixty_minutes(self):
        handle = CacheHandle(cache_key="k")
        assert handle.ttl_minutes == 60


# --- CacheLifecycleManager.fingerprint_context -------------------------------

class TestFingerprintContext:
    def test_same_content_produces_same_fingerprint(self):
        a = CacheLifecycleManager.fingerprint_context("Some static context block.")
        b = CacheLifecycleManager.fingerprint_context("Some static context block.")
        assert a == b

    def test_different_content_produces_different_fingerprint(self):
        a = CacheLifecycleManager.fingerprint_context("Context A.")
        b = CacheLifecycleManager.fingerprint_context("Context B.")
        assert a != b

    def test_normalization_makes_whitespace_variants_match(self):
        a = CacheLifecycleManager.fingerprint_context("Context block.   ")
        b = CacheLifecycleManager.fingerprint_context("Context block.")
        assert a == b


# --- CacheLifecycleManager.should_cache ---------------------------------------

class TestShouldCache:
    def setup_method(self):
        self.manager = CacheLifecycleManager()

    def test_below_minimum_returns_false(self):
        assert self.manager.should_cache(MIN_CACHEABLE_TOKENS - 1) is False

    def test_at_minimum_returns_true(self):
        assert self.manager.should_cache(MIN_CACHEABLE_TOKENS) is True

    def test_above_minimum_returns_true(self):
        assert self.manager.should_cache(MIN_CACHEABLE_TOKENS + 10_000) is True

    def test_zero_tokens_returns_false(self):
        assert self.manager.should_cache(0) is False


# --- CacheLifecycleManager registry behavior -----------------------------------

class TestCacheLifecycleManagerRegistry:
    def setup_method(self):
        self.manager = CacheLifecycleManager()

    def test_get_active_handle_returns_none_when_absent(self):
        assert self.manager.get_active_handle("nonexistent") is None

    def test_register_then_get_active_handle_returns_it(self):
        self.manager.register("key1", "provider-cache-1", token_count=40_000)
        handle = self.manager.get_active_handle("key1")
        assert handle is not None
        assert handle.provider_cache_name == "provider-cache-1"

    def test_register_stores_token_count(self):
        self.manager.register("key1", "provider-cache-1", token_count=50_000)
        handle = self.manager.get_active_handle("key1")
        assert handle.token_count == 50_000

    def test_register_respects_custom_ttl(self):
        self.manager.register("key1", "provider-cache-1", token_count=40_000, ttl_minutes=15)
        handle = self.manager.get_active_handle("key1")
        assert handle.ttl_minutes == 15

    def test_evict_removes_handle(self):
        self.manager.register("key1", "provider-cache-1", token_count=40_000)
        self.manager.evict("key1")
        assert self.manager.get_active_handle("key1") is None

    def test_evict_nonexistent_key_does_not_raise(self):
        self.manager.evict("never-registered")  # should not raise

    def test_get_active_handle_auto_evicts_expired_handle(self):
        # Manually inject an expired handle to bypass register()'s
        # always-fresh created_at.
        expired = make_past_handle(cache_key="key1", minutes_ago=90, ttl_minutes=60)
        self.manager._handles["key1"] = expired

        result = self.manager.get_active_handle("key1")
        assert result is None
        # Confirm it was actually removed from the registry, not just
        # reported as None while still present.
        assert "key1" not in self.manager._handles

    def test_sweep_expired_removes_only_expired_handles(self):
        fresh = CacheHandle(cache_key="fresh", provider_cache_name="p1", ttl_minutes=60)
        expired = make_past_handle(cache_key="stale", minutes_ago=90, ttl_minutes=60)
        self.manager._handles["fresh"] = fresh
        self.manager._handles["stale"] = expired

        removed_count = self.manager.sweep_expired()

        assert removed_count == 1
        assert "stale" not in self.manager._handles
        assert "fresh" in self.manager._handles

    def test_sweep_expired_returns_zero_when_nothing_expired(self):
        self.manager.register("key1", "provider-cache-1", token_count=40_000)
        assert self.manager.sweep_expired() == 0

    def test_sweep_expired_on_empty_registry_returns_zero(self):
        assert self.manager.sweep_expired() == 0

    def test_multiple_keys_are_independent(self):
        self.manager.register("key1", "provider-cache-1", token_count=40_000)
        self.manager.register("key2", "provider-cache-2", token_count=50_000)
        assert self.manager.get_active_handle("key1").provider_cache_name == "provider-cache-1"
        assert self.manager.get_active_handle("key2").provider_cache_name == "provider-cache-2"

    def test_re_registering_same_key_overwrites_previous_handle(self):
        self.manager.register("key1", "provider-cache-old", token_count=40_000)
        self.manager.register("key1", "provider-cache-new", token_count=45_000)
        handle = self.manager.get_active_handle("key1")
        assert handle.provider_cache_name == "provider-cache-new"
        assert handle.token_count == 45_000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])