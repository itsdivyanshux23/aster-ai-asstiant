import streamlit as st

from src.assistant import MODEL, answer_question, check_ollama, list_models
from src.database import (
    clear_messages, create_space, delete_document, init_db, knowledge_graph,
    list_documents, list_spaces, load_document_chunks, load_messages,
    save_message, store_document,
)
from src.documents import (
    content_digest, extract_concepts, extract_text, file_extension,
    search_chunks, split_text,
)

st.set_page_config(page_title="ASTER 2.0", page_icon="✦", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root { --aster-bg:#080b14; --aster-panel:#101727; --aster-line:#26344c; --aster-cyan:#62e6f5; --aster-violet:#9a82ff; }
.stApp { background: radial-gradient(ellipse at 80% -10%, #20264b 0, transparent 42%), var(--aster-bg); }
html, body, [class*="css"] { font-family:'Space Grotesk',sans-serif; }
.block-container { max-width:1440px; padding-top:2rem; }
[data-testid="stSidebar"] { background:#0b1120; border-right:1px solid var(--aster-line); }
.aster-kicker { color:var(--aster-cyan); font:500 11px 'DM Mono',monospace; letter-spacing:.22em; }
.aster-title { font-size:clamp(2.2rem,5vw,4rem); font-weight:700; letter-spacing:-.06em; line-height:1; margin:.35rem 0; }
.aster-sub { color:#9eabc3; font-size:1rem; }
.aster-panel { background:linear-gradient(145deg,rgba(20,30,51,.96),rgba(12,18,32,.96)); border:1px solid var(--aster-line); border-radius:16px; padding:18px; }
.aster-stat { color:#9eabc3; font:11px 'DM Mono',monospace; text-transform:uppercase; letter-spacing:.12em; }
.aster-glow { color:var(--aster-cyan); }
div[data-testid="stMetric"] { background:#101727; border:1px solid #26344c; padding:14px; border-radius:14px; }
.stButton>button { border:1px solid #344a69; border-radius:10px; }
</style>
""", unsafe_allow_html=True)

init_db()
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = load_messages(limit=100)

spaces = list_spaces()
space_names = [item["name"] for item in spaces]
space_by_name = {item["name"]: item for item in spaces}

with st.sidebar:
    st.markdown('<div class="aster-kicker">ASTER / KNOWLEDGE SYSTEM</div>', unsafe_allow_html=True)
    st.title("✦ Aster 2.0")
    st.caption("Personal Knowledge Intelligence")
    st.divider()
    st.subheader("Knowledge space")
    selected_space_name = st.selectbox("Active space", space_names, label_visibility="collapsed")
    selected_space = space_by_name[selected_space_name]
    with st.expander("＋ Create a knowledge space"):
        new_space_name = st.text_input("Space name")
        new_space_description = st.text_input("Description")
        if st.button("Create space", use_container_width=True):
            try:
                create_space(new_space_name, new_space_description)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    st.divider()
    st.subheader("Local AI engine")
    available, status = check_ollama()
    if available:
        st.success(status)
        installed = list_models()
        st.caption(f"Model: {MODEL}")
        if MODEL not in installed:
            st.warning(f"Install the configured model: ollama pull {MODEL}")
    else:
        st.error("Ollama is offline")
        st.caption(status)
        st.code(f"ollama pull {MODEL}\nollama serve", language="powershell")
    st.divider()
    st.subheader("Add knowledge")
    uploads = st.file_uploader(
        "PDF, text, Markdown, or source code",
        type=["pdf", "txt", "md", "markdown", "py", "js", "ts", "tsx", "jsx",
              "json", "html", "css", "sql", "java", "c", "cpp", "cs", "yaml", "yml"],
        accept_multiple_files=True,
    )
    if st.button("＋ Index documents", use_container_width=True, type="primary"):
        if not uploads:
            st.warning("Choose at least one file.")
        else:
            indexed, failures = 0, []
            progress = st.progress(0)
            for index, uploaded in enumerate(uploads):
                try:
                    raw = uploaded.getvalue()
                    text = extract_text(uploaded.name, raw)
                    chunks = split_text(text, source=uploaded.name)
                    if not chunks:
                        raise ValueError("No readable text found. Scanned PDFs need OCR.")
                    store_document(
                        title=uploaded.name,
                        file_type=file_extension(uploaded.name),
                        content=text,
                        chunks=chunks,
                        content_hash=content_digest(raw),
                        space_id=selected_space["id"],
                        concepts=extract_concepts(text),
                    )
                    indexed += 1
                except Exception as exc:
                    failures.append(f"{uploaded.name}: {exc}")
                progress.progress((index + 1) / len(uploads))
            if indexed:
                st.success(f"Saved {indexed} document(s) permanently.")
            for failure in failures:
                st.error(failure)
            st.rerun()
    st.caption("Files and chat history stay in your local SQLite database.")
    st.divider()
    if st.button("Clear chat history", use_container_width=True):
        clear_messages()
        st.session_state.chat_messages = []
        st.rerun()

documents = list_documents(selected_space["id"])
chunks = load_document_chunks(selected_space["id"])
graph = knowledge_graph(selected_space["id"])

st.markdown('<div class="aster-kicker">PERSONAL KNOWLEDGE INTELLIGENCE / 02.0</div>', unsafe_allow_html=True)
st.markdown('<div class="aster-title">Your knowledge, <span style="color:#62e6f5">connected.</span></div>', unsafe_allow_html=True)
st.markdown('<div class="aster-sub">A private intelligence workspace. Search your sources, connect concepts, and ask questions grounded in your own material.</div>', unsafe_allow_html=True)
st.write("")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Documents", len(documents))
m2.metric("Indexed sections", len(chunks))
m3.metric("Extracted concepts", len(graph["nodes"]))
m4.metric("Knowledge space", selected_space_name)

chat_tab, library_tab, graph_tab = st.tabs(["◈ Intelligence chat", "▤ Knowledge library", "⌘ Concept map"])

with chat_tab:
    left, right = st.columns([1.65, 1])
    with left:
        st.subheader("Ask your knowledge")
        st.caption("Answers use retrieved excerpts from the active knowledge space. Verify important claims against the source.")
        for message in st.session_state.chat_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        prompt = st.chat_input("Ask about your documents, notes, or code...")
        if prompt:
            st.session_state.chat_messages.append({"role": "user", "content": prompt})
            save_message("user", prompt)
            with st.chat_message("user"):
                st.markdown(prompt)
            retrieved = search_chunks(prompt, chunks, top_k=5)
            with st.chat_message("assistant"):
                with st.spinner("Aster is reasoning with your local model..."):
                    result = answer_question(
                        question=prompt,
                        context_chunks=retrieved,
                        history=st.session_state.chat_messages[-9:-1],
                        model=MODEL,
                    )
                st.markdown(result["answer"])
                if result.get("sources"):
                    with st.expander("Evidence / retrieved sources"):
                        for source in result["sources"]:
                            st.markdown(f"- **{source['source']}**, section {source['chunk']}: {source['preview']}")
                if result.get("error"):
                    with st.expander("Technical details"):
                        st.code(result["error"])
            st.session_state.chat_messages.append({"role": "assistant", "content": result["answer"]})
            save_message("assistant", result["answer"])
    with right:
        st.markdown('<div class="aster-panel"><div class="aster-kicker">SYSTEM STATUS</div><h3>Local-first runtime</h3><p style="color:#9eabc3">Your model runs through Ollama on this machine. Aster does not require a paid AI API.</p></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="aster-panel"><div class="aster-kicker">RETRIEVAL PIPELINE</div><p>01 · Persistent document store</p><p>02 · TF-IDF evidence ranking</p><p>03 · Local Ollama generation</p><p>04 · Source-aware response</p></div>', unsafe_allow_html=True)

with library_tab:
    st.subheader(f"Knowledge library / {selected_space_name}")
    if not documents:
        st.info("This space is empty. Add PDFs, notes, Markdown, or source files from the sidebar.")
    else:
        for document in documents:
            with st.container(border=True):
                c1, c2, c3 = st.columns([4, 1, 1])
                c1.markdown(f"**{document['title']}**")
                c1.caption(f"{document['file_type'].upper()} · {document['chunks']} sections · added {document['created_at']}")
                c2.metric("Sections", document["chunks"])
                if c3.button("Delete", key=f"delete-{document['id']}"):
                    delete_document(document["id"])
                    st.rerun()

with graph_tab:
    st.subheader("Concept map")
    st.caption("Candidate concepts are extracted locally using a lightweight frequency heuristic. Connections indicate concepts found in the same document; they are not claims of causal relationships.")
    if not graph["nodes"]:
        st.info("Index documents to start building your concept map.")
    else:
        connected = {node["id"]: [] for node in graph["nodes"]}
        for edge in graph["edges"]:
            connected.setdefault(edge["source_id"], []).append(edge["target_id"])
            connected.setdefault(edge["target_id"], []).append(edge["source_id"])
        node_names = {node["id"]: node["name"] for node in graph["nodes"]}
        for node in graph["nodes"]:
            neighbors = [node_names[item] for item in connected.get(node["id"], []) if item in node_names]
            with st.container(border=True):
                st.markdown(f"**✦ {node['name']}**")
                st.caption("Connected concepts: " + (", ".join(neighbors[:8]) if neighbors else "No shared-document links yet"))
