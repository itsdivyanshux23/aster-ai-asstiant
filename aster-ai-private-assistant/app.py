import streamlit as st

from src.assistant import MODEL, answer_question, check_ollama, list_models
from src.database import clear_messages, init_db, load_messages, save_message
from src.documents import extract_text, search_chunks, split_text

st.set_page_config(page_title="Aster AI", page_icon="✨", layout="wide")
init_db()

st.title("✨ Aster AI")
st.caption("Your private, local-first study assistant powered by Ollama.")

with st.sidebar:
    st.header("Settings")
    st.subheader("Local AI engine")
    available, status = check_ollama()
    if available:
        st.success(status)
        installed = list_models()
        st.caption("Configured model: " + MODEL)
        if installed:
            st.caption("Installed models: " + ", ".join(installed))
        if MODEL not in installed:
            st.warning(f"Configured model '{MODEL}' is not installed.")
            st.code("ollama pull " + MODEL, language="powershell")
    else:
        st.error(status)
        st.code("ollama pull " + MODEL + "\nollama serve", language="powershell")

    st.divider()
    st.subheader("Your documents")
    uploads = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if st.button("Index uploaded documents", use_container_width=True):
        if not uploads:
            st.warning("Choose at least one PDF or TXT file first.")
        else:
            chunks = []
            errors = []
            indexed_files = []
            for uploaded in uploads:
                try:
                    raw_text = extract_text(uploaded.name, uploaded.getvalue())
                    file_chunks = split_text(raw_text, source=uploaded.name)
                    if file_chunks:
                        chunks.extend(file_chunks)
                        indexed_files.append(uploaded.name)
                    else:
                        errors.append(f"{uploaded.name}: no readable text found.")
                except Exception as exc:
                    errors.append(f"{uploaded.name}: {exc}")

            st.session_state["chunks"] = chunks
            st.session_state["indexed_files"] = indexed_files
            if chunks:
                st.success(f"Indexed {len(chunks)} sections from {len(indexed_files)} file(s).")
            else:
                st.warning("No readable text was indexed. Scanned PDFs need OCR.")
            for error in errors:
                st.error(error)

    if st.session_state.get("indexed_files"):
        st.caption("Indexed: " + ", ".join(st.session_state["indexed_files"]))
        if st.button("Clear indexed documents", use_container_width=True):
            st.session_state.pop("chunks", None)
            st.session_state.pop("indexed_files", None)
            st.rerun()

    st.divider()
    if st.button("Clear chat history", use_container_width=True):
        clear_messages()
        st.session_state["chat_messages"] = []
        st.rerun()

    st.caption(
        "Privacy: prompts, chat history and document excerpts stay on this "
        "computer when Ollama is configured to use its local endpoint. "
        "Do not commit your SQLite database or private documents to GitHub."
    )

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = load_messages(limit=100)

for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a question about your notes...")
if prompt:
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    save_message("user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    retrieved = search_chunks(
        prompt, st.session_state.get("chunks", []), top_k=4
    )
    with st.chat_message("assistant"):
        with st.spinner("Aster AI is thinking locally..."):
            result = answer_question(
                question=prompt,
                context_chunks=retrieved,
                history=st.session_state.chat_messages[-9:-1],
                model=MODEL,
            )
        st.markdown(result["answer"])
        if result.get("sources"):
            with st.expander("Sources used"):
                for source in result["sources"]:
                    st.markdown(
                        f"- **{source['source']}**, section {source['chunk']}: "
                        f"{source['preview']}"
                    )
        if result.get("error"):
            with st.expander("Technical details"):
                st.code(result["error"])

    st.session_state.chat_messages.append(
        {"role": "assistant", "content": result["answer"]}
    )
    save_message("assistant", result["answer"])
