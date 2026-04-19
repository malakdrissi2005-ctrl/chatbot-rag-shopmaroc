# -*- coding: utf-8 -*-
import os
import shutil
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

DOCS_FOLDER   = "./docs"
CHROMA_DIR    = "./chroma_db"
CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 100

def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", model_kwargs={"device": "cpu"})

def load_and_split_documents():
    docs = []
    if not os.path.exists(DOCS_FOLDER):
        os.makedirs(DOCS_FOLDER)
        return []
    for filename in os.listdir(DOCS_FOLDER):
        filepath = os.path.join(DOCS_FOLDER, filename)
        try:
            if filename.endswith(".pdf"):
                docs.extend(PyPDFLoader(filepath).load())
            elif filename.endswith(".txt"):
                docs.extend(TextLoader(filepath, encoding="utf-8").load())
        except Exception as e:
            print(f"Erreur {filename} : {e}")
    if not docs:
        print("Aucun document trouvé !")
        return []
    chunks = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP).split_documents(docs)
    print(f"{len(docs)} docs charges -> {len(chunks)} chunks crees")
    return chunks

def index_documents():
    chunks = load_and_split_documents()
    if not chunks:
        return None
    print("Création des embeddings locaux...")
    vectorstore = Chroma.from_documents(documents=chunks, embedding=get_embeddings(), persist_directory=CHROMA_DIR)
    print("Base vectorielle créée !")
    return vectorstore

def load_vectorstore():
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=get_embeddings())

def ask_question(question, chat_history, vectorstore, llm):
    docs = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.7}).invoke(question)
    context = "\n\n".join([d.page_content for d in docs])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant pour ShopMaroc. Réponds uniquement avec le contexte fourni.\n\nContexte :\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    history = []
    for h, a in chat_history:
        history.append(HumanMessage(content=h))
        history.append(AIMessage(content=a))
    response = (prompt | llm).invoke({"context": context, "chat_history": history, "question": question})
    return response.content, docs

if __name__ == "__main__":
    if os.path.exists(CHROMA_DIR):
        print("Suppression de l'ancienne base...")
        shutil.rmtree(CHROMA_DIR)
    print("Indexation en cours...")
    index_documents()
    print("\nChatbot ShopMaroc prêt ! (tapez 'exit' pour quitter)")
    vectorstore = load_vectorstore()
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)
    chat_history = []
    while True:
        query = input("\nVous : ")
        if query.lower() in ["exit", "quit"]:
            print("Au revoir !")
            break
        answer, sources = ask_question(query, chat_history, vectorstore, llm)
        chat_history.append((query, answer))
        print(f"\nAssistant : {answer}")
        if sources:
            print("Sources :")
            for doc in sources:
                print(f"   - {doc.metadata.get('source', 'Inconnu')}")
