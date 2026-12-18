import pytest

from src.documents import (
    content_digest, extract_concepts, extract_text, search_chunks, split_text,
)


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


@pytest.mark.parametrize("filename", ["notes.docx", "image.png", "archive.zip"])
def test_extract_rejects_unsupported_extension(filename):
    with pytest.raises(ValueError):
        extract_text(filename, b"not supported")


def test_extract_markdown_and_source_files():
    assert extract_text("notes.md", b"# Aster\nknowledge graph") == "# Aster\nknowledge graph"
    assert extract_text("app.py", b"print('hello')") == "print('hello')"


def test_concept_extraction_is_deterministic_and_filters_common_words():
    concepts = extract_concepts("Neural networks learn patterns. Neural networks support learning.")
    assert concepts[:2] == ["neural", "networks"]
    assert "the" not in concepts


def test_content_digest_is_stable_and_content_sensitive():
    assert content_digest(b"same") == content_digest(b"same")
    assert content_digest(b"same") != content_digest(b"different")
