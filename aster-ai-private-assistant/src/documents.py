"""Document extraction, chunking, and lightweight retrieval."""
import hashlib
import math
import re
from collections import Counter

SUPPORTED_TYPES = {"pdf", "txt", "md", "markdown", "py", "js", "ts", "tsx", "jsx", "json", "html", "css", "sql", "java", "c", "cpp", "cs", "yaml", "yml"}
STOP_WORDS = set("about after again against all also and any are because been before being between both but can could did does doing down during each few for from further had has have having here how into its itself just more most other our out over own same she should some such than that the their them then there these they this those through too under until very was were what when where which while who why will with would your you".split())


def file_extension(filename):
    return filename.lower().rsplit(".", 1)[-1] if "." in filename else ""


def extract_text(filename, content):
    suffix = file_extension(filename)
    if suffix not in SUPPORTED_TYPES:
        raise ValueError("Unsupported file type. Use PDF, TXT, Markdown, or supported source files.")
    if suffix == "pdf":
        try:
            import fitz
        except ImportError as exc:
            raise RuntimeError("PyMuPDF is missing. Install requirements.txt.") from exc
        with fitz.open(stream=content, filetype="pdf") as doc:
            pages = [f"\n[Page {i + 1}]\n{page.get_text('text')}" for i, page in enumerate(doc)]
        return "\n".join(pages).strip()
    return content.decode("utf-8-sig", errors="replace").strip()


def split_text(text, source="document", chunk_words=180, overlap=35):
    if not isinstance(chunk_words, int) or isinstance(chunk_words, bool) or chunk_words <= 0:
        raise ValueError("chunk_words must be a positive integer")
    if not isinstance(overlap, int) or isinstance(overlap, bool) or overlap < 0:
        raise ValueError("overlap must be a non-negative integer")
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")
    words = text.split()
    chunks, start, number = [], 0, 1
    while start < len(words):
        end = min(start + chunk_words, len(words))
        piece = " ".join(words[start:end]).strip()
        if piece:
            page_match = re.search(r"\[Page (\d+)\]", piece)
            chunks.append({"source": source, "chunk": number, "text": piece,
                           "page": int(page_match.group(1)) if page_match else None})
            number += 1
        if end == len(words):
            break
        start = end - overlap
    return chunks


def index_chunks(text, source="document"):
    return split_text(text, source=source)


def _tokens(text):
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def search_chunks(query, chunks, top_k=4):
    """Rank chunks with TF-IDF cosine similarity."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not chunks:
        return []
    query_tokens = _tokens(query)
    if not query_tokens:
        return []
    docs = [_tokens(chunk["text"]) for chunk in chunks]
    df = Counter()
    for tokens in docs:
        df.update(set(tokens))
    n = len(docs)

    def vector(tokens):
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        return {term: (count / total) * math.log(1 + n / (1 + df[term]))
                for term, count in counts.items()}

    qv = vector(query_tokens)
    qnorm = math.sqrt(sum(value * value for value in qv.values())) or 1.0
    scored = []
    for chunk, tokens in zip(chunks, docs):
        dv = vector(tokens)
        dot = sum(value * dv.get(term, 0.0) for term, value in qv.items())
        dnorm = math.sqrt(sum(value * value for value in dv.values())) or 1.0
        score = dot / (qnorm * dnorm)
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [dict(chunk, score=round(score, 4)) for score, chunk in scored[:top_k]]


def extract_concepts(text, limit=18):
    """Extract candidate terms using a transparent frequency heuristic, not an LLM."""
    words = [w for w in _tokens(text) if len(w) > 3 and w not in STOP_WORDS and not w.isdigit()]
    counts = Counter(words)
    return [word for word, _ in counts.most_common(limit)]


def content_digest(content):
    return hashlib.sha256(content).hexdigest()
