"""Persistent local SQLite store for Aster 2.0."""
import os
import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "aster_history.db"
DB_PATH = Path(os.getenv("ASTER_DB_PATH", str(DEFAULT_DB_PATH))).expanduser()


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def init_db():
    with _connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS knowledge_spaces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            content_hash TEXT NOT NULL UNIQUE,
            file_type TEXT NOT NULL,
            content TEXT NOT NULL,
            space_id INTEGER REFERENCES knowledge_spaces(id) ON DELETE SET NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS document_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            chunk_number INTEGER NOT NULL,
            content TEXT NOT NULL,
            UNIQUE(document_id, chunk_number))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS concepts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE COLLATE NOCASE)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS document_concepts (
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            concept_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
            weight REAL NOT NULL DEFAULT 1,
            PRIMARY KEY(document_id, concept_id))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS concept_links (
            source_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
            target_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
            weight INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY(source_id, target_id),
            CHECK(source_id < target_id))""")
        conn.execute("INSERT OR IGNORE INTO knowledge_spaces(name, description) VALUES (?, ?)",
                     ("General", "Your default knowledge space."))


def save_message(role, content):
    if role not in ("user", "assistant"):
        raise ValueError("role must be user or assistant")
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    with _connect() as conn:
        conn.execute("INSERT INTO messages (role, content) VALUES (?, ?)", (role, content))


def load_messages(limit=100):
    limit = max(1, min(int(limit), 1000))
    with _connect() as conn:
        rows = conn.execute("SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]


def clear_messages():
    with _connect() as conn:
        conn.execute("DELETE FROM messages")


def list_spaces():
    with _connect() as conn:
        return [dict(row) for row in conn.execute(
            "SELECT id, name, description FROM knowledge_spaces ORDER BY name").fetchall()]


def create_space(name, description=""):
    name = (name or "").strip()
    if not name:
        raise ValueError("Space name cannot be empty.")
    with _connect() as conn:
        cursor = conn.execute("INSERT INTO knowledge_spaces(name, description) VALUES (?, ?)",
                              (name, (description or "").strip()))
        return cursor.lastrowid


def store_document(title, file_type, content, chunks, content_hash, space_id=None, concepts=None):
    if not title or not isinstance(content, str) or not content.strip():
        raise ValueError("A document needs a title and readable text.")
    with _connect() as conn:
        existing = conn.execute("SELECT id FROM documents WHERE content_hash=?", (content_hash,)).fetchone()
        if existing:
            doc_id = existing["id"]
            conn.execute("""UPDATE documents SET title=?, file_type=?, content=?, space_id=?,
                         updated_at=CURRENT_TIMESTAMP WHERE id=?""",
                         (title, file_type, content, space_id, doc_id))
            conn.execute("DELETE FROM document_chunks WHERE document_id=?", (doc_id,))
            conn.execute("DELETE FROM document_concepts WHERE document_id=?", (doc_id,))
        else:
            cursor = conn.execute("""INSERT INTO documents(title, content_hash, file_type, content, space_id)
                                  VALUES (?, ?, ?, ?, ?)""",
                                  (title, content_hash, file_type, content, space_id))
            doc_id = cursor.lastrowid
        conn.executemany("""INSERT INTO document_chunks(document_id, chunk_number, content)
                         VALUES (?, ?, ?)""",
                         [(doc_id, int(c.get("chunk", i + 1)), c["text"])
                          for i, c in enumerate(chunks)])
        concept_ids = []
        for concept in (concepts or []):
            name = str(concept).strip()
            if not name:
                continue
            conn.execute("INSERT OR IGNORE INTO concepts(name) VALUES (?)", (name,))
            row = conn.execute("SELECT id FROM concepts WHERE name=?", (name,)).fetchone()
            conn.execute("INSERT OR IGNORE INTO document_concepts(document_id, concept_id) VALUES (?, ?)",
                         (doc_id, row["id"]))
            concept_ids.append(row["id"])
        # Links are derived from documents at read time so updates/deletes cannot
        # leave stale relationships behind.
        return doc_id


def list_documents(space_id=None):
    query = """SELECT d.id, d.title, d.file_type, d.created_at, d.updated_at,
                      d.space_id, COALESCE(s.name, 'Unassigned') AS space,
                      (SELECT COUNT(*) FROM document_chunks c WHERE c.document_id=d.id) AS chunks
               FROM documents d LEFT JOIN knowledge_spaces s ON s.id=d.space_id"""
    params = ()
    if space_id is not None:
        query += " WHERE d.space_id=?"
        params = (space_id,)
    query += " ORDER BY d.updated_at DESC"
    with _connect() as conn:
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def load_document_chunks(space_id=None):
    query = """SELECT d.title AS source, c.chunk_number AS chunk, c.content AS text,
                      d.id AS document_id
               FROM document_chunks c JOIN documents d ON d.id=c.document_id"""
    params = ()
    if space_id is not None:
        query += " WHERE d.space_id=?"
        params = (space_id,)
    query += " ORDER BY d.id, c.chunk_number"
    with _connect() as conn:
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def delete_document(document_id):
    with _connect() as conn:
        conn.execute("DELETE FROM documents WHERE id=?", (int(document_id),))


def knowledge_graph(space_id=None, limit=80):
    query = """SELECT DISTINCT c.id, c.name FROM concepts c
               JOIN document_concepts dc ON dc.concept_id=c.id
               JOIN documents d ON d.id=dc.document_id"""
    params = ()
    if space_id is not None:
        query += " WHERE d.space_id=?"
        params = (space_id,)
    query += " ORDER BY c.name LIMIT ?"
    with _connect() as conn:
        nodes = [dict(row) for row in conn.execute(query, params + (int(limit),)).fetchall()]
        ids = [node["id"] for node in nodes]
        if len(ids) < 2:
            return {"nodes": nodes, "edges": []}
        marks = ",".join("?" for _ in ids)
        edge_query = f"""SELECT a.concept_id AS source_id, b.concept_id AS target_id,
                                 COUNT(DISTINCT a.document_id) AS weight
                          FROM document_concepts a
                          JOIN document_concepts b
                            ON b.document_id=a.document_id AND a.concept_id < b.concept_id
                          JOIN documents d ON d.id=a.document_id
                          WHERE a.concept_id IN ({marks}) AND b.concept_id IN ({marks})"""
        edge_params = ids + ids
        if space_id is not None:
            edge_query += " AND d.space_id=?"
            edge_params += [space_id]
        edge_query += " GROUP BY a.concept_id, b.concept_id ORDER BY weight DESC LIMIT 160"
        edges = [dict(row) for row in conn.execute(edge_query, edge_params).fetchall()]
    return {"nodes": nodes, "edges": edges}
