# -*- coding: utf-8 -*-
import os
import shutil
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DOCS_FOLDER  = "./docs"
CHROMA_DIR   = "./chroma_db"

st.set_page_config(page_title="ShopMaroc AI", page_icon="🛍️", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@300;400;500&display=swap');
:root {
    --gold: #C9A84C;
    --gold-light: #E8C96A;
    --dark: #0A0A0A;
    --dark2: #111111;
    --dark3: #1A1A1A;
    --dark4: #222222;
    --text: #F0EDE8;
    --text-muted: #888880;
}
* { font-family: 'DM Sans', sans-serif !important; box-sizing: border-box; }
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--dark) !important;
    color: var(--text) !important;
}
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 10% 20%, rgba(201,168,76,0.07) 0%, transparent 50%),
        radial-gradient(ellipse at 90% 80%, rgba(201,168,76,0.04) 0%, transparent 50%),
        var(--dark) !important;
}
[data-testid="stSidebar"] {
    background: var(--dark2) !important;
    border-right: 1px solid rgba(201,168,76,0.2) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }
.sidebar-logo {
    font-family: 'Playfair Display', serif;
    font-size: 1.4rem;
    font-weight: 900;
    color: var(--gold) !important;
    margin-bottom: 0.25rem;
    letter-spacing: -0.5px;
}
.sidebar-sub {
    font-size: 0.72rem;
    color: var(--text-muted) !important;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
}
.divider { height: 1px; background: linear-gradient(90deg, transparent, rgba(201,168,76,0.35), transparent); margin: 1.2rem 0; }
.section-label { font-size: 0.7rem; letter-spacing: 2px; text-transform: uppercase; color: var(--text-muted) !important; margin-bottom: 0.6rem; }
.stButton > button {
    background: linear-gradient(135deg, var(--gold), var(--gold-light)) !important;
    color: #0A0A0A !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.3px !important;
    transition: all 0.25s ease !important;
    padding: 0.5rem 1rem !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 18px rgba(201,168,76,0.35) !important;
}
.chip-btn > button {
    background: rgba(201,168,76,0.08) !important;
    color: var(--gold) !important;
    border: 1px solid rgba(201,168,76,0.25) !important;
    border-radius: 20px !important;
    font-size: 0.78rem !important;
    font-weight: 400 !important;
    padding: 0.3rem 0.8rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
}
.chip-btn > button:hover {
    background: rgba(201,168,76,0.16) !important;
    border-color: var(--gold) !important;
    transform: none !important;
    box-shadow: none !important;
}
.main-header {
    text-align: center;
    padding: 2rem 0 1.2rem;
    border-bottom: 1px solid rgba(201,168,76,0.18);
    margin-bottom: 1.5rem;
}
.main-header h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: 2.6rem !important;
    font-weight: 900 !important;
    background: linear-gradient(135deg, var(--gold), var(--gold-light), var(--gold));
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    margin: 0 0 0.4rem 0 !important;
    letter-spacing: -1px;
}
.main-header p {
    color: var(--text-muted) !important;
    font-size: 0.78rem !important;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    margin: 0 !important;
}
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(201,168,76,0.08);
    border: 1px solid rgba(201,168,76,0.25);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.72rem;
    color: var(--gold) !important;
    margin-bottom: 1.5rem;
    letter-spacing: 0.5px;
}
[data-testid="stChatMessage"] {
    background: var(--dark3) !important;
    border: 1px solid rgba(201,168,76,0.12) !important;
    border-radius: 14px !important;
    padding: 1rem 1.2rem !important;
    margin-bottom: 0.8rem !important;
    transition: border-color 0.25s ease !important;
}
[data-testid="stChatMessage"]:hover { border-color: rgba(201,168,76,0.3) !important; }
[data-testid="stChatMessageContent"] * { color: var(--text) !important; }
[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li { color: var(--text) !important; line-height: 1.75 !important; }
[data-testid="stChatInput"] {
    background: var(--dark3) !important;
    border: 1px solid rgba(201,168,76,0.28) !important;
    border-radius: 50px !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--gold) !important;
    box-shadow: 0 0 18px rgba(201,168,76,0.12) !important;
}
[data-testid="stChatInputTextArea"] { color: var(--text) !important; background: transparent !important; }
[data-testid="stExpander"] {
    background: var(--dark4) !important;
    border: 1px solid rgba(201,168,76,0.12) !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] * { color: var(--text-muted) !important; }
.empty-state { text-align: center; padding: 4rem 2rem; }
.empty-state .icon { font-size: 3rem; margin-bottom: 1rem; opacity: 0.6; }
.empty-state .text { font-size: 0.95rem; color: var(--text-muted) !important; }
footer, #MainMenu, header { display: none !important; }
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: var(--dark) !important; }
.element-container:has(#chips-start) ~ .element-container .stButton > button {
    background: rgba(201,168,76,0.08) !important;
    color: var(--gold) !important;
    border: 1px solid rgba(201,168,76,0.22) !important;
    border-radius: 20px !important;
    font-size: 0.78rem !important;
    font-weight: 400 !important;
    letter-spacing: 0 !important;
    padding: 0.35rem 0.9rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    box-shadow: none !important;
    transform: none !important;
}
.element-container:has(#chips-start) ~ .element-container .stButton > button:hover {
    background: rgba(201,168,76,0.16) !important;
    border-color: var(--gold) !important;
    box-shadow: none !important;
    transform: none !important;
}
</style>""", unsafe_allow_html=True)


# ── Cached resources ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", model_kwargs={"device": "cpu"})

@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)


# ── RAG functions ─────────────────────────────────────────────────────────────

def index_documents():
    if not os.path.exists(DOCS_FOLDER):
        st.error(f"Dossier '{DOCS_FOLDER}' introuvable.")
        return 0
    docs = []
    for filename in os.listdir(DOCS_FOLDER):
        filepath = os.path.join(DOCS_FOLDER, filename)
        try:
            if filename.endswith(".pdf"):
                docs.extend(PyPDFLoader(filepath).load())
            elif filename.endswith(".txt"):
                docs.extend(TextLoader(filepath, encoding="utf-8").load())
        except Exception as e:
            st.warning(f"Ignoré — {filename} : {e}")
    if not docs:
        return 0
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(docs)
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
    Chroma.from_documents(documents=chunks, embedding=get_embeddings(), persist_directory=CHROMA_DIR)
    return len(chunks)


def get_answer(question, chat_history):
    if not os.path.exists(CHROMA_DIR):
        raise RuntimeError("Documents non indexés — cliquez sur 'Indexer les documents' d'abord.")
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=get_embeddings())
    retrieved = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.7}).invoke(question)
    context = "\n\n".join([d.page_content for d in retrieved])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant premium pour ShopMaroc. Réponds uniquement à partir du contexte fourni. Sois précis et professionnel.\n\nContexte :\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    history = []
    for h, a in chat_history:
        history.append(HumanMessage(content=h))
        history.append(AIMessage(content=a))
    response = (prompt | get_llm()).invoke({"context": context, "chat_history": history, "question": question})
    return response.content, retrieved


# ── Session state ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="sidebar-logo">🛍️ ShopMaroc</div><div class="sidebar-sub">Assistant IA</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Base de connaissances</div>', unsafe_allow_html=True)
    if st.button("📂 Indexer les documents", use_container_width=True):
        with st.spinner("Indexation en cours..."):
            try:
                nb = index_documents()
                st.success(f"✅ {nb} segments indexés !")
            except Exception as e:
                st.error(f"Erreur : {e}")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Conversation</div>', unsafe_allow_html=True)
    if st.button("🗑️ Effacer l'historique", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Questions fréquentes</div><span id="chips-start"></span>', unsafe_allow_html=True)
    example_questions = [
        "Délais de livraison ?",
        "Comment retourner un article ?",
        "Moyens de paiement ?",
        "Annuler une commande ?",
        "Programme fidélité ?",
    ]
    for q in example_questions:
        if st.button(f"› {q}", key=f"chip_{q}", use_container_width=True):
            st.session_state.pending_question = q


# ── Header ────────────────────────────────────────────────────────────────────

st.markdown('<div class="main-header"><h1>ShopMaroc Assistant</h1><p>Intelligent RAG Chatbot · Malak Drissi & Saidi Majd</p></div>', unsafe_allow_html=True)
st.markdown('<div class="status-badge">🟢 Intelligence Artificielle Active</div>', unsafe_allow_html=True)


# ── Chat ──────────────────────────────────────────────────────────────────────

if not st.session_state.messages:
    st.markdown('<div class="empty-state"><div class="icon">💬</div><div class="text">Posez votre première question sur ShopMaroc</div></div>', unsafe_allow_html=True)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Posez votre question sur ShopMaroc...") or st.session_state.pop("pending_question", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans la base de connaissances..."):
            try:
                answer, sources = get_answer(question, st.session_state.chat_history)
                st.markdown(answer)
                if sources:
                    with st.expander("📚 Sources consultées"):
                        for i, doc in enumerate(sources):
                            name = os.path.basename(doc.metadata.get("source", "Inconnu"))
                            page = doc.metadata.get("page", "—")
                            st.markdown(f"**Source {i+1} :** `{name}`  —  page {page}")
                            st.caption(doc.page_content[:180] + "…")
                st.session_state.chat_history.append((question, answer))
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Erreur : {e}")
