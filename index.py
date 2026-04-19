from rag_pipeline import index_documents

if __name__ == "__main__":
    print("Démarrage de l'indexation...")
    nb_chunks = index_documents()
    print(f"Terminé ! {nb_chunks} chunks stockés dans chroma_db/")

