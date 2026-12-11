# Aster AI

Aster AI is a private, local-first study assistant. It runs a local language model through [Ollama](https://ollama.com/) and can answer questions using uploaded PDF and TXT documents.

**No cloud AI API, paid key, or internet connection is required for normal local use.** Internet is needed initially to install Python packages and download an Ollama model.

## Features

- Local chat using Ollama's HTTP API.
- PDF and TXT upload, text extraction, chunking, and lightweight TF-IDF retrieval.
- Answers grounded in retrieved excerpts, with source labels.
- Chat history stored in a local SQLite database.
- Clear local chat history and indexed document controls.
- Automated tests for document processing and retrieval.

## Requirements

- Python 3.10+
- Ollama installed and running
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

Start Ollama from its desktop app, or run `ollama serve` in a separate terminal. Then start Aster AI:

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Configuration

Environment variables are optional:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2:1b` | Installed local model name |
| `OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |
| `ASTER_DB_PATH` | `aster_history.db` in app folder | Local SQLite file location |

Example PowerShell configuration:

```powershell
$env:OLLAMA_MODEL = "llama3.2:1b"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
```

## Tests

```powershell
python -m pytest -q
```

## How document Q&A works

1. Extract text from uploaded PDFs or TXT files.
2. Split the text into overlapping chunks.
3. Rank chunks with TF-IDF cosine similarity.
4. Send the question and selected excerpts to the local Ollama model.
5. Ask the model to cite excerpt labels and acknowledge missing evidence.

This is lexical retrieval, not embedding-based semantic search. Scanned PDFs need OCR, which is not included.

## Privacy and security

- Ollama runs on the configured local endpoint; the application has no Gemini or other cloud AI integration.
- Chat history is stored locally in SQLite.
- Uploaded documents are held in Streamlit session memory; they are not automatically persisted.
- Keep databases, personal documents, model files, and secrets out of Git.
- If a database or secret was previously committed to a public repository, deleting it in a later commit does not erase its Git history. Treat any sensitive contents as exposed and rotate affected credentials.

## Limitations

- Model quality and response speed depend on your hardware and selected Ollama model.
- TF-IDF retrieval can miss passages that use different words from the question.
- The model can still make mistakes; verify important answers against the cited source.
