import pytest

from src import database


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test-aster.db")
    database.init_db()
    return database


def test_legacy_chat_history_still_works(isolated_db):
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


def test_document_persistence_and_space_filter(isolated_db):
    spaces = isolated_db.list_spaces()
    general_id = spaces[0]["id"]
    research_id = isolated_db.create_space("Research", "Papers and notes")
    chunks = [{"chunk": 1, "text": "Neural networks learn representations."}]
    isolated_db.store_document("paper.md", "md", "Neural networks learn representations.",
                               chunks, "hash-a", research_id, ["neural", "networks"])
    assert isolated_db.list_documents(research_id)[0]["title"] == "paper.md"
    assert isolated_db.load_document_chunks(research_id)[0]["text"] == chunks[0]["text"]
    assert isolated_db.list_documents(general_id) == []


def test_duplicate_document_updates_instead_of_duplicating(isolated_db):
    space_id = isolated_db.list_spaces()[0]["id"]
    isolated_db.store_document("notes.txt", "txt", "first", [{"chunk": 1, "text": "first"}],
                               "same-hash", space_id, ["first"])
    isolated_db.store_document("notes.txt", "txt", "updated", [{"chunk": 1, "text": "updated"}],
                               "same-hash", space_id, ["updated"])
    assert len(isolated_db.list_documents()) == 1
    assert isolated_db.load_document_chunks()[0]["text"] == "updated"


def test_delete_document_cascades_chunks(isolated_db):
    space_id = isolated_db.list_spaces()[0]["id"]
    doc_id = isolated_db.store_document("notes.txt", "txt", "hello",
                                        [{"chunk": 1, "text": "hello"}], "hash-b", space_id)
    isolated_db.delete_document(doc_id)
    assert isolated_db.list_documents() == []
    assert isolated_db.load_document_chunks() == []
