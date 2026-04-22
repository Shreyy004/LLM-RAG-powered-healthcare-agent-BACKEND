# >python -m app.evaluation.summary
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from app.llm import generate_text

MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

SYSTEM_PROMPT = "You are a medical assistant. Generate a concise clinical summary."

USER_PROMPT = """
Patient lab findings:
Hemoglobin: 11.2 g/dL
Uric Acid: 8.5 mg/dL
Glucose: 110 mg/dL
Provide a clinical summary.
"""

def embed(text):
    return MODEL.encode(text).reshape(1, -1)

def compute_similarity_matrix(texts):
    embeddings = [embed(t) for t in texts]
    similarities = []

    for i in range(len(embeddings)):
        for j in range(i+1, len(embeddings)):
            sim = cosine_similarity(embeddings[i], embeddings[j])[0][0]
            similarities.append(sim)

    return np.mean(similarities)

if __name__ == "__main__":

    summaries = []

    print("\nGenerating summaries...\n")

    for i in range(10):
        summary = generate_text(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=USER_PROMPT,
            temperature=0.1
        )
        summaries.append(summary)
        print(f"\nSummary {i+1} \n{summary}\n")

    mean_similarity = compute_similarity_matrix(summaries)

    print("Mean Cosine Similarity:", round(mean_similarity, 4))


    # result: Mean Cosine Similarity: 0.9958