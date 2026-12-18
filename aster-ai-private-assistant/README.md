# ASTER 2.0 — Personal Knowledge Intelligence

**Your knowledge, connected. Your intelligence, continuously growing.**

Aster is a private, local-first knowledge workspace. Import your documents and source code, organize them into knowledge spaces, search across saved material, inspect candidate concept connections, and ask questions with evidence using a local Ollama model.

Aster 2.0 upgrades the original study assistant while preserving its local Ollama chat and SQLite conversation history.

## What Aster 2.0 includes

- **Local AI chat:** Uses Ollama's local HTTP API. Default model: `llama3.2:1b`.
- **Persistent knowledge library:** Documents and extracted chunks are saved in SQLite and remain available across app restarts.
- **Knowledge spaces:** Keep college, research, programming, and other material organized separately.
- **Multi-format ingestion:** PDF, TXT, Markdown, and common source/config formats including Python, JavaScript/TypeScript, Java, C/C++, C#, SQL, JSON, HTML, CSS, and YAML.
- **Evidence-oriented retrieval:** Lightweight TF-IDF ranking selects relevant saved excerpts and displays the source labels.
- **Concept map:** Extracts candidate terms locally and connects terms that occur in the same document.
- **Privacy controls:** Local database, local inference, and no required cloud API key.
- **Existing chat history:** The original SQLite chat-history feature remains supported.

## Free by design

Aster's software is free and open source. Local inference uses Ollama and a model downloaded by each user. There are no required subscriptions, paid API keys, or hosted AI inference costs.

The trade-off is important: users need a computer capable of running their chosen local model. The GitHub Pages site is a static project website, not a hosted AI service. Aster does not send local documents to a shared cloud server.

## Requirements

- Windows, macOS, or Linux
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running
- A local model (default: `llama3.2:1b`)

## Windows setup (PowerShell)

From the repository root:

```powershell
cd aster-ai-private-assistant
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
ollama pull llama3.2:1b
```

Start the Ollama desktop application, or run `ollama serve` in a separate terminal. Then:

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

If PowerShell blocks virtual-environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2:1b` | Installed local model name |
| `OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |
| `ASTER_DB_PATH` | `aster_history.db` in app folder | Local SQLite database |

Example PowerShell configuration:

```powershell
$env:OLLAMA_MODEL = "llama3.2:1b"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
```

## Tests

```powershell
python -m pytest -q
```

GitHub Actions runs the automated test suite on pushes and pull requests.

## How the knowledge pipeline works

1. Extract text from supported files. PDF pages are marked where text extraction provides page content.
2. Split text into overlapping sections.
3. Save the original extracted text and chunks in the local SQLite database.
4. Rank saved sections with TF-IDF cosine similarity for each question.
5. Send the question and selected excerpts to the local Ollama model.
6. Display the response alongside the retrieved source labels.

The concept map is intentionally transparent: candidate terms are identified using a lightweight frequency heuristic, and connections mean terms appeared in the same document. They are not verified semantic, causal, or factual relationships.

## Current limitations

- Retrieval is lexical TF-IDF, not embedding-based semantic search. Questions using different vocabulary may miss relevant passages.
- Concept extraction is heuristic, not a trained entity-recognition model.
- Scanned PDFs need OCR; OCR is not included.
- PDF page markers are best-effort text markers; source section labels are always shown, but exact page attribution may not be available for every chunk.
- The local model can make mistakes. Verify important answers against original sources.
- Aster is a local desktop-style app. The public GitHub Pages site is only the landing page and documentation.

## Privacy and security

- Ollama is called through the configured local endpoint.
- Chat history, document text, chunks, spaces, and concept data are stored in the local SQLite database.
- Do not commit your SQLite database, private documents, model files, or secrets.
- If sensitive information was previously committed to a public repository, deleting it in a later commit does not remove it from Git history. Treat it as exposed and rotate affected credentials.

## Contributing

Issues, bug reports, and focused pull requests are welcome. Please include reproduction steps and tests for behavior changes. See [CONTRIBUTING.md](../CONTRIBUTING.md).

## License

See the repository's license file.
