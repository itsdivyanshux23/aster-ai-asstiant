import pytest

from src.documents import extract_text, search_chunks, split_text


def test_split_empty_text():
    assert split_text("") == []


def test_split_creates_overlapping_chunks():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, source="notes.txt", chunk_words=100, overlap=10)
    assert len(chunks) > 1
    assert chunks[0]["source"] == "notes.txt"
    assert set(chunks[0]["text"].split()) & set(chunks[1]["text"].split())


@pytest.mark.parametrize(
    "kwargs",
    [{"chunk_words": 0}, {"chunk_words": 10, "overlap": 10}, {"chunk_words": 10, "overlap": -1}],
)
def test_split_rejects_invalid_sizes(kwargs):
    with pytest.raises(ValueError):
        split_text("some text", **kwargs)


def test_search_returns_relevant_chunk():
    chunks = [
        {"source": "os.txt", "chunk": 1, "text": "Process synchronization uses locks and semaphores."},
        {"source": "db.txt", "chunk": 1, "text": "SQL databases store records in tables."},
    ]
    results = search_chunks("semaphores synchronization", chunks)
    assert results
    assert results[0]["source"] == "os.txt"


def test_search_handles_empty_and_nonmatching_queries():
    chunks = [{"source": "a.txt", "chunk": 1, "text": "database indexes"}]
    assert search_chunks("", chunks) == []
    assert search_chunks("volcanoes", chunks) == []


def test_search_rejects_invalid_top_k():
    with pytest.raises(ValueError):
        search_chunks("database", [], top_k=0)


def test_extract_txt():
    assert extract_text("notes.txt", b"hello world") == "hello world"


def test_extract_rejects_unknown_extension():
    with pytest.raises(ValueError):
        extract_text("notes.docx", b"not a docx")
