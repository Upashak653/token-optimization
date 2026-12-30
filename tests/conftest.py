import pytest

@pytest.fixture
def tmp_sink_path(tmp_path):
    return tmp_path / "test_usage.db"