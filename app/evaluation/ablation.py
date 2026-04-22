import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from app.llm import generate_text
from app.rag import search_patient_index

MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

PATIENT_ID = "SID-101"
QUERY = "Summarize the patient's uric acid and glucose levels."

def embed(text):
    return MODEL.encode(text).reshape(1, -1)

def build_rag_prompt(patient_id, query):
    results = search_patient_index(patient_id, query, top_k=5)
    context = ""

    for r in results:
        context += r.get("text", "") + "\n"

    return context + "\n\nQuestion:\n" + query

if __name__ == "__main__":

    print("\nAblation study: \n")

    # -------- WITHOUT RAG --------
    response_no_rag = generate_text(
        system_prompt="You are a medical assistant.",
        user_prompt=QUERY,
        temperature=0.1
    )

    # -------- WITH RAG --------
    rag_prompt = build_rag_prompt(PATIENT_ID, QUERY)

    response_with_rag = generate_text(
        system_prompt="You are a medical assistant. Use the provided context.",
        user_prompt=rag_prompt,
        temperature=0.1
    )

    print("\n--- WITHOUT RAG ---\n")
    print(response_no_rag)

    print("\n--- WITH RAG ---\n")
    print(response_with_rag)

    # -------- FAITHFULNESS COMPARISON --------
    rag_context = rag_prompt

    sim_no_rag = cosine_similarity(
        embed(rag_context),
        embed(response_no_rag)
    )[0][0]

    sim_with_rag = cosine_similarity(
        embed(rag_context),
        embed(response_with_rag)
    )[0][0]

    print("Faithfulness withOUT RAG:", round(sim_no_rag, 4))
    print("Faithfulness with RAG:", round(sim_with_rag, 4))

# Faithfulness WITHOUT RAG: 0.6147
# Faithfulness WITH RAG: 0.6358