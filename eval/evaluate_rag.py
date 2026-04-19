# -*- coding: utf-8 -*-
"""
Évaluation automatique du pipeline RAG - ShopMaroc
Métriques : Faithfulness, Answer Relevancy, Context Recall, Context Precision
Standard académique : RAGAS (https://docs.ragas.io)
"""

import os
import sys
import json
import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

sys.path.append(str(Path(__file__).parent.parent))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from rag_pipeline import load_vectorstore, ask_question, get_embeddings

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DATASET_PATH = Path(__file__).parent / "test_dataset.json"
RESULTS_DIR  = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def build_ragas_dataset(test_data: list, vectorstore, llm) -> dict:
    """Exécute le pipeline RAG sur chaque question et collecte les données pour RAGAS."""
    questions, answers, contexts, ground_truths = [], [], [], []

    print(f"\n{'='*60}")
    print(f"  Exécution du pipeline RAG sur {len(test_data)} questions")
    print(f"{'='*60}\n")

    for i, item in enumerate(test_data, 1):
        q = item["question"]
        print(f"[{i:02d}/{len(test_data)}] {item['categorie']}")
        print(f"       Q: {q[:70]}...")

        answer, docs = ask_question(q, [], vectorstore, llm)
        retrieved_contexts = [d.page_content for d in docs]

        print(f"       Sources: {[os.path.basename(d.metadata.get('source','?')) for d in docs]}")
        print(f"       Réponse: {answer[:80]}...\n")

        questions.append(q)
        answers.append(answer)
        contexts.append(retrieved_contexts)
        ground_truths.append(item["ground_truth"])

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }


def run_evaluation():
    print("\n" + "="*60)
    print("   ÉVALUATION RAG - ShopMaroc")
    print("   Métriques RAGAS | Standard académique")
    print("="*60)

    # Chargement du dataset de test
    with open(DATASET_PATH, encoding="utf-8") as f:
        test_data = json.load(f)
    print(f"\n Dataset chargé : {len(test_data)} questions réparties en 3 catégories")

    # Initialisation du pipeline RAG
    print(" Chargement du vectorstore et du LLM...")
    vectorstore = load_vectorstore()
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)

    # Exécution du RAG sur toutes les questions
    raw_data = build_ragas_dataset(test_data, vectorstore, llm)

    # Configuration des évaluateurs RAGAS (LLM + embeddings locaux)
    print("\n Configuration des évaluateurs RAGAS...")
    evaluator_llm = LangchainLLMWrapper(
        ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", model_kwargs={"device": "cpu"})
    )

    # Évaluation RAGAS
    print("\n Calcul des métriques RAGAS (peut prendre 2-3 minutes)...\n")
    dataset = Dataset.from_dict(raw_data)
    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    # Résultats globaux
    scores = {
        "faithfulness":        round(float(results["faithfulness"]), 4),
        "answer_relevancy":    round(float(results["answer_relevancy"]), 4),
        "context_recall":      round(float(results["context_recall"]), 4),
        "context_precision":   round(float(results["context_precision"]), 4),
    }
    scores["ragas_score"] = round(sum(scores.values()) / len(scores), 4)

    # Résultats par question
    details = results.to_pandas()
    details["categorie"] = [item["categorie"] for item in test_data]
    details["source_attendue"] = [item["source_attendue"] for item in test_data]

    # Affichage console
    print("\n" + "="*60)
    print("   RÉSULTATS GLOBAUX")
    print("="*60)
    print(f"  Faithfulness      (fidélité aux docs)   : {scores['faithfulness']:.2%}")
    print(f"  Answer Relevancy  (pertinence réponse)  : {scores['answer_relevancy']:.2%}")
    print(f"  Context Recall    (rappel du contexte)  : {scores['context_recall']:.2%}")
    print(f"  Context Precision (précision contexte)  : {scores['context_precision']:.2%}")
    print(f"  {'─'*45}")
    print(f"  RAGAS Score (moyenne)                   : {scores['ragas_score']:.2%}")
    print("="*60)

    # Résultats par catégorie
    print("\n RÉSULTATS PAR CATÉGORIE\n")
    for cat in details["categorie"].unique():
        cat_df = details[details["categorie"] == cat]
        print(f"  {cat}")
        for metric in ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]:
            val = cat_df[metric].mean()
            bar = "█" * int(val * 10) + "░" * (10 - int(val * 10))
            print(f"    {metric:<22} [{bar}] {val:.2%}")
        print()

    # Sauvegarde JSON
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = RESULTS_DIR / f"eval_{timestamp}.json"
    output = {
        "timestamp": timestamp,
        "nb_questions": len(test_data),
        "scores_globaux": scores,
        "details_par_question": details[
            ["question", "categorie", "answer", "faithfulness",
             "answer_relevancy", "context_recall", "context_precision", "source_attendue"]
        ].to_dict(orient="records"),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # Sauvegarde rapport HTML
    html_path = RESULTS_DIR / f"rapport_{timestamp}.html"
    _generate_html_report(output, html_path)

    print(f"\n Résultats sauvegardés :")
    print(f"   JSON  → {json_path}")
    print(f"   HTML  → {html_path}")
    print("\n Ouvrez le rapport HTML dans votre navigateur pour une vue complète.\n")

    return scores


def _generate_html_report(data: dict, path: Path):
    scores = data["scores_globaux"]
    details = data["details_par_question"]

    def score_color(v):
        if v >= 0.8: return "#4CAF50"
        if v >= 0.6: return "#FF9800"
        return "#F44336"

    def score_bar(v):
        pct = int(v * 100)
        color = score_color(v)
        return f'<div style="background:#eee;border-radius:4px;height:10px;width:100%"><div style="background:{color};height:10px;border-radius:4px;width:{pct}%"></div></div><small>{v:.2%}</small>'

    rows = ""
    for d in details:
        rows += f"""<tr>
            <td style="font-size:0.8rem">{d['categorie']}</td>
            <td>{d['question']}</td>
            <td style="font-size:0.8rem;color:#555">{d['answer'][:150]}...</td>
            <td>{score_bar(d['faithfulness'])}</td>
            <td>{score_bar(d['answer_relevancy'])}</td>
            <td>{score_bar(d['context_recall'])}</td>
            <td>{score_bar(d['context_precision'])}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Rapport RAGAS - ShopMaroc RAG</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; margin: 2rem; color: #222; background: #f9f9f9; }}
  h1 {{ color: #C9A84C; }} h2 {{ color: #444; border-bottom: 2px solid #C9A84C; padding-bottom: 4px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5,1fr); gap: 1rem; margin: 1.5rem 0; }}
  .kpi {{ background: white; border-radius: 10px; padding: 1.2rem; text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  .kpi-value {{ font-size: 2rem; font-weight: bold; }}
  .kpi-label {{ font-size: 0.8rem; color: #777; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  th {{ background: #1A1A1A; color: #C9A84C; padding: 10px; font-size: 0.85rem; }}
  td {{ padding: 10px; border-bottom: 1px solid #eee; vertical-align: top; font-size: 0.9rem; }}
  tr:hover {{ background: #fffbf0; }}
  .footer {{ margin-top: 2rem; color: #aaa; font-size: 0.8rem; text-align: center; }}
</style>
</head>
<body>
<h1>Rapport d'évaluation RAG — ShopMaroc</h1>
<p>Généré le {data['timestamp'][:4]}-{data['timestamp'][4:6]}-{data['timestamp'][6:8]} à {data['timestamp'][9:11]}:{data['timestamp'][11:13]} | {data['nb_questions']} questions testées</p>

<h2>Scores globaux</h2>
<div class="kpi-grid">
  <div class="kpi"><div class="kpi-value" style="color:{score_color(scores['ragas_score'])}">{scores['ragas_score']:.0%}</div><div class="kpi-label">RAGAS Score</div></div>
  <div class="kpi"><div class="kpi-value" style="color:{score_color(scores['faithfulness'])}">{scores['faithfulness']:.0%}</div><div class="kpi-label">Faithfulness</div></div>
  <div class="kpi"><div class="kpi-value" style="color:{score_color(scores['answer_relevancy'])}">{scores['answer_relevancy']:.0%}</div><div class="kpi-label">Answer Relevancy</div></div>
  <div class="kpi"><div class="kpi-value" style="color:{score_color(scores['context_recall'])}">{scores['context_recall']:.0%}</div><div class="kpi-label">Context Recall</div></div>
  <div class="kpi"><div class="kpi-value" style="color:{score_color(scores['context_precision'])}">{scores['context_precision']:.0%}</div><div class="kpi-label">Context Precision</div></div>
</div>

<h2>Résultats par question</h2>
<table>
<thead><tr>
  <th>Catégorie</th><th>Question</th><th>Réponse (extrait)</th>
  <th>Faithfulness</th><th>Ans. Relevancy</th><th>Ctx. Recall</th><th>Ctx. Precision</th>
</tr></thead>
<tbody>{rows}</tbody>
</table>

<div class="footer">
  <p>Évaluation réalisée avec <strong>RAGAS</strong> | LLM évaluateur : llama-3.3-70b-versatile (Groq) | Embeddings : all-MiniLM-L6-v2</p>
  <p>Projet académique — Formation Ingénierie IA & Data Science | Malak Drissi & Saidi Majd</p>
</div>
</body></html>"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    run_evaluation()
