import streamlit as st
import os
import shutil
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

GROQ_API_KEY = "GROQ_API_KEY_HERE"
DOCS_FOLDER  = "./docs"
CHROMA_DIR   = "./chroma_db"

st.set_page_config(page_title="ShopMaroc AI", page_icon="???", layout="wide")

st.markdown("""
<style>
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
    --accent: #C9A84C;
}

* { font-family: 'DM Sans', sans-serif !important; }

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--dark) !important;
    color: var(--text) !important;
}

[data-testid="stAppViewContainer"] {
    background: 
        radial-gradient(ellipse at 10% 20%, rgba(201,168,76,0.08) 0%, transparent 50%),
        radial-gradient(ellipse at 90% 80%, rgba(201,168,76,0.05) 0%, transparent 50%),
        var(--dark) !important;
}

[data-testid="stSidebar"] {
    background: var(--dark2) !important;
    border-right: 1px solid rgba(201,168,76,0.2) !important;
}

[data-testid="stSidebar"] * { color: var(--text) !important; }

.main-header {
    text-align: center;
    padding: 2rem 0 1rem;
    border-bottom: 1px solid rgba(201,168,76,0.2);
    margin-bottom: 2rem;
}

.main-header h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: 2.8rem !important;
    font-weight: 900 !important;
    background: linear-gradient(135deg, var(--gold), var(--gold-light), var(--gold));
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    margin: 0 !important;
    letter-spacing: -1px;
}

.main-header p {
    color: var(--text-muted) !important;
    font-size: 0.9rem !important;
    margin-top: 0.5rem !important;
    letter-spacing: 2px;
    text-transform: uppercase;
}

[data-testid="stChatMessage"] {
    background: var(--dark3) !important;
    border: 1px solid rgba(201,168,76,0.15) !important;
    border-radius: 16px !important;
    padding: 1rem 1.2rem !important;
    margin-bottom: 1rem !important;
}

[data-testid="stChatMessage"]:hover {
    border-color: rgba(201,168,76,0.35) !important;
    transition: border-color 0.3s ease;
}

[data-testid="stChatMessageContent"] * {
    color: var(--text) !important;
}

[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li,
[data-testid="stChatMessageContent"] ol,
[data-testid="stChatMessageContent"] ul {
    color: var(--text) !important;
    line-height: 1.8 !important;
}

[data-testid="stChatInput"] {
    background: var(--dark3) !important;
    border: 1px solid rgba(201,168,76,0.3) !important;
    border-radius: 50px !important;
    color: var(--text) !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: var(--gold) !important;
    box-shadow: 0 0 20px rgba(201,168,76,0.15) !important;
}

[data-testid="stChatInputTextArea"] {
    color: var(--text) !important;
    background: transparent !important;
}

.stButton button {
    background: linear-gradient(135deg, var(--gold), var(--gold-light)) !important;
    color: var(--dark) !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    transition: all 0.3s ease !important;
}

.stButton button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(201,168,76,0.3) !important;
}

.sidebar-title {
    font-family: 'Playfair Display', serif !important;
    font-size: 1.3rem !important;
    color: var(--gold) !important;
    margin-bottom: 1rem;
    font-weight: 700;
}

.question-chip {
    background: rgba(201,168,76,0.1);
    border: 1px solid rgba(201,168,76,0.25);
    border-radius: 20px;
    padding: 0.4rem 0.8rem;
    font-size: 0.8rem;
    color: var(--gold) !important;
    margin: 0.2rem 0;
    display: inline-block;
}

.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(201,168,76,0.1);
    border: 1px solid rgba(201,168,76,0.3);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.75rem;
    color: var(--gold) !important;
    margin-bottom: 1.5rem;
}

.divider-gold {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--gold), transparent);
    margin: 1.5rem 0;
    opacity: 0.4;
}

[data-testid="stExpander"] {
    background: var(--dark4) !important;
    border: 1px solid rgba(201,168,76,0.15) !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] * { color: var(--text-muted) !important; }

.stSuccess { background: rgba(201,168,76,0.1) !important; border: 1px solid var(--gold) !important; }
.stError { background: rgba(255,80,80,0.1) !important; }

footer { display: none !important; }
#MainMenu { display: none !important; }
header { display: none !important; }
</style>
""", unsafe_allow_html=True)


def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", model_kwargs={"device": "cpu"})

def index_documents():
    docs = []
    for filename in os.listdir(DOCS_FOLDER):
        filepath = os.path.join(DOCS_FOLDER, filename)
        try:
            if filename.endswith(".pdf"):
                docs.extend(PyPDFLoader(filepath).load())
            elif filename.endswith(".txt"):
                docs.extend(TextLoader(filepath, encoding="utf-8").load())
        except Exception as e:
            st.error(f"Erreur {filename} : {e}")
    if not docs:
        return 0
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(docs)
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
    Chroma.from_documents(documents=chunks, embedding=get_embeddings(), persist_directory=CHROMA_DIR)
    return len(chunks)

def get_answer(question, chat_history):
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=get_embeddings())
    docs = vectorstore.as_retriever(search_kwargs={"k": 3}).invoke(question)
    context = "\n\n".join([d.page_content for d in docs])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant premium pour ShopMaroc. Réponds uniquement avec le contexte fourni. Sois précis et professionnel.\n\nContexte :\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)
    history = []
    for h, a in chat_history:
        history.append(HumanMessage(content=h))
        history.append(AIMessage(content=a))
    response = (prompt | llm).invoke({"context": context, "chat_history": history, "question": question})
    return response.content, docs


# SIDEBAR
with st.sidebar:
    st.markdown('<div class="sidebar-title">?? Administration</div>', unsafe_allow_html=True)
    
    if st.button("?? Indexer les documents", use_container_width=True):
        with st.spinner("Indexation en cours..."):
            try:
                nb = index_documents()
                st.success(f"? {nb} segments indexés !")
            except Exception as e:
                st.error(f"Erreur : {e}")
    
    st.markdown('<div class="divider-gold"></div>', unsafe_allow_html=True)
    
    if st.button("??? Effacer l'historique", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()
    
    st.markdown('<div class="divider-gold"></div>', unsafe_allow_html=True)
    
    st.markdown("**?? Questions exemples**", unsafe_allow_html=True)
    questions = [
        "Délais de livraison ?",
        "Comment retourner un article ?",
        "Moyens de paiement ?",
        "Annuler une commande ?",
        "Programme fidélité ?"
    ]
    for q in questions:
        st.markdown(f'<div class="question-chip">? {q}</div>', unsafe_allow_html=True)


# HEADER
st.markdown("""
<div class="main-header">
    <h1>??? ShopMaroc Assistant</h1>
    <p>Intelligent RAG Chatbot · Malak Drissi & Saidi Majd</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="status-badge">?? Intelligence Artificielle Active</div>', unsafe_allow_html=True)

# CHAT
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if not st.session_state.messages:
    st.markdown("""
    <div style="text-align:center; padding: 3rem; color: #555550;">
        <div style="font-size: 3rem; margin-bottom: 1rem;">??</div>
        <div style="font-size: 1rem; color: #888880;">Posez votre première question sur ShopMaroc</div>
    </div>
    """, unsafe_allow_html=True)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Posez votre question sur ShopMaroc..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans la base de connaissances..."):
            try:
                answer, sources = get_answer(question, st.session_state.chat_history)
                st.markdown(answer)
                if sources:
                    with st.expander("?? Sources consultées"):
                        for i, doc in enumerate(sources):
                            name = os.path.basename(doc.metadata.get("source", "Inconnu"))
                            page = doc.metadata.get("page", "-")
                            st.markdown(f"**Source {i+1}:** `{name}` — Page {page}")
                            st.caption(f"{doc.page_content[:150]}...")
                st.session_state.chat_history.append((question, answer))
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Erreur : {e}")
