"""
Unit tests for token_optimizer.context_optimizer.persistent_cache_manager.

Mirrors the test structure of the original CacheLifecycleManager tests,
plus a dedicated TestSurvivesRestart class proving the actual property
this module exists for -- entries registered by one instance are
readable by a completely different instance pointed at the same db file.
"""
from datetime import datetime, timedelta, timezone

import pytest

from token_optimizer.context_optimizer.persistent_cache_manager import (
    MIN_CACHEABLE_TOKENS,
    CacheHandle,
    PersistentCacheLifecycleManager,
)


class TestCacheHandle:
    def test_expires_at_is_created_at_plus_ttl(self):
        now = datetime.now(timezone.utc)
        handle = CacheHandle(cache_key="k", created_at=now, ttl_minutes=60)
        assert handle.expires_at == now + timedelta(minutes=60)

    def test_fresh_handle_is_not_expired(self):
        handle = CacheHandle(cache_key="k", ttl_minutes=60)
        assert handle.is_expired is False

    def test_is_active_requires_provider_cache_name(self):
        handle = CacheHandle(cache_key="k", provider_cache_name=None, ttl_minutes=60)
        assert handle.is_active is False

    def test_is_active_true_when_conditions_met(self):
        handle = CacheHandle(cache_key="k", provider_cache_name="p1", ttl_minutes=60)
        assert handle.is_active is True

    def test_default_created_at_is_set_automatically(self):
        handle = CacheHandle(cache_key="k")
        assert handle.created_at is not None


class TestFingerprintContext:
    def test_same_content_produces_same_fingerprint(self):
        a = PersistentCacheLifecycleManager.fingerprint_context("Some static context.")
        b = PersistentCacheLifecycleManager.fingerprint_context("Some static context.")
        assert a == b

    def test_different_content_produces_different_fingerprint(self):
        a = PersistentCacheLifecycleManager.fingerprint_context("Context A.")
        b = PersistentCacheLifecycleManager.fingerprint_context("Context B.")
        assert a != b


class TestShouldCache:
    def test_below_minimum_returns_false(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        assert mgr.should_cache(MIN_CACHEABLE_TOKENS - 1) is False

    def test_at_minimum_returns_true(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        assert mgr.should_cache(MIN_CACHEABLE_TOKENS) is True


class TestRegistryBehavior:
    def test_get_active_handle_returns_none_when_absent(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        assert mgr.get_active_handle("nonexistent") is None

    def test_register_then_get_active_handle_returns_it(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        mgr.register("key1", "provider-cache-1", token_count=40_000)
        handle = mgr.get_active_handle("key1")
        assert handle is not None
        assert handle.provider_cache_name == "provider-cache-1"

    def test_register_stores_token_count_and_ttl(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        mgr.register("key1", "provider-cache-1", token_count=50_000, ttl_minutes=15)
        handle = mgr.get_active_handle("key1")
        assert handle.token_count == 50_000
        assert handle.ttl_minutes == 15

    def test_evict_removes_handle(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        mgr.register("key1", "provider-cache-1", token_count=40_000)
        mgr.evict("key1")
        assert mgr.get_active_handle("key1") is None

    def test_evict_nonexistent_key_does_not_raise(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        mgr.evict("never-registered")

    def test_get_active_handle_auto_evicts_expired(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        mgr.register("key1", "provider-cache-1", token_count=40_000, ttl_minutes=0)
        import time

        time.sleep(0.05)
        assert mgr.get_active_handle("key1") is None

    def test_sweep_expired_removes_only_expired(self, tmp_path):
        import time

        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        mgr.register("fresh", "p1", token_count=40_000, ttl_minutes=60)
        mgr.register("stale", "p2", token_count=40_000, ttl_minutes=0)
        time.sleep(0.05)

        removed = mgr.sweep_expired()

        assert removed == 1
        assert mgr.get_active_handle("stale") is None
        assert mgr.get_active_handle("fresh") is not None

    def test_sweep_on_empty_registry_returns_zero(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        assert mgr.sweep_expired() == 0

    def test_re_registering_same_key_overwrites(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        mgr.register("key1", "old-name", token_count=40_000)
        mgr.register("key1", "new-name", token_count=45_000)
        handle = mgr.get_active_handle("key1")
        assert handle.provider_cache_name == "new-name"
        assert handle.token_count == 45_000

    def test_multiple_keys_independent(self, tmp_path):
        mgr = PersistentCacheLifecycleManager(db_path=tmp_path / "c.db")
        mgr.register("key1", "p1", token_count=40_000)
        mgr.register("key2", "p2", token_count=50_000)
        assert mgr.get_active_handle("key1").provider_cache_name == "p1"
        assert mgr.get_active_handle("key2").provider_cache_name == "p2"


class TestSurvivesRestart:
    """The core property this module exists for."""

    def test_registered_handle_survives_new_instance(self, tmp_path):
        db_path = tmp_path / "shared.db"
        mgr1 = PersistentCacheLifecycleManager(db_path=db_path)
        mgr1.register("key1", "provider-cache-1", token_count=40_000, ttl_minutes=60)

        mgr2 = PersistentCacheLifecycleManager(db_path=db_path)
        handle = mgr2.get_active_handle("key1")

        assert handle is not None
        assert handle.provider_cache_name == "provider-cache-1"
        assert handle.is_active is True

    def test_eviction_persists_across_restart(self, tmp_path):
        db_path = tmp_path / "shared.db"
        mgr1 = PersistentCacheLifecycleManager(db_path=db_path)
        mgr1.register("key1", "provider-cache-1", token_count=40_000)
        mgr1.evict("key1")

        mgr2 = PersistentCacheLifecycleManager(db_path=db_path)
        assert mgr2.get_active_handle("key1") is None

    def test_ttl_and_expiry_computed_correctly_after_restart(self, tmp_path):
        import time

        db_path = tmp_path / "shared.db"
        mgr1 = PersistentCacheLifecycleManager(db_path=db_path)
        mgr1.register("key1", "provider-cache-1", token_count=40_000, ttl_minutes=0)
        time.sleep(0.05)

        # A new instance must independently recompute expiry from the
        # stored created_at/ttl_minutes, not rely on any in-memory state.
        mgr2 = PersistentCacheLifecycleManager(db_path=db_path)
        assert mgr2.get_active_handle("key1") is None

    def test_multiple_restarts_accumulate_correctly(self, tmp_path):
        db_path = tmp_path / "shared.db"
        PersistentCacheLifecycleManager(db_path=db_path).register("a", "pa", token_count=40_000)
        PersistentCacheLifecycleManager(db_path=db_path).register("b", "pb", token_count=40_000)
        final = PersistentCacheLifecycleManager(db_path=db_path)
        final.register("c", "pc", token_count=40_000)

        assert final.get_active_handle("a") is not None
        assert final.get_active_handle("b") is not None
        assert final.get_active_handle("c") is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])