import pytest

from src import database


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test-history.db")
    database.init_db()
    return database


def test_save_and_load_messages(isolated_db):
    isolated_db.save_message("user", "Hello")
    isolated_db.save_message("assistant", "Hi")
    assert isolated_db.load_messages() == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]


def test_clear_messages(isolated_db):
    isolated_db.save_message("user", "Delete this")
    isolated_db.clear_messages()
    assert isolated_db.load_messages() == []


def test_reject_invalid_role(isolated_db):
    with pytest.raises(ValueError):
        isolated_db.save_message("system", "not allowed")


def test_limit_is_bounded(isolated_db):
    for number in range(5):
        isolated_db.save_message("user", str(number))
    assert len(isolated_db.load_messages(limit=2)) == 2
