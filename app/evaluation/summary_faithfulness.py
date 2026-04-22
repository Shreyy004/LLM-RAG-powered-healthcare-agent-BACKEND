import numpy as np
import os
import sys
# Add project root to Python path
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from app.llm import generate_text

MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

SYSTEM_PROMPT = "You are a medical assistant. Generate a concise clinical summary."

SOURCE_TEXT = """
Patient lab findings:
Hemoglobin: 11.2 g/dL
Uric Acid: 8.5 mg/dL
Glucose: 110 mg/dL
"""

def embed(text):
    return MODEL.encode(text).reshape(1, -1)

if __name__ == "__main__":

    summary = generate_text(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=SOURCE_TEXT,
        temperature=0.1
    )

    print("\nGEGenerated summary:\n")
    print(summary)

    source_emb = embed(SOURCE_TEXT)
    summary_emb = embed(summary)

    similarity = cosine_similarity(source_emb, summary_emb)[0][0]

    print("Faithfulness (Cosine Similarity):", round(similarity, 4))

# Faithfulness (Cosine Similarity): 0.8361