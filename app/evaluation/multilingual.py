import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from app.llm import generate_text

MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

SYSTEM_PROMPT = "You are a medical assistant."

QUESTIONS = {
    "English": "What does elevated uric acid indicate?",
    "Hindi": "उच्च यूरिक एसिड क्या दर्शाता है?",
    "Tamil": "அதிக யூரிக் அமிலம் என்ன குறிக்கிறது?"
}

def embed(text):
    return MODEL.encode(text).reshape(1, -1)

if __name__ == "__main__":

    responses = {}

    print("\nGenerated summaries:\n")

    for lang, question in QUESTIONS.items():
        response = generate_text(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=question,
            temperature=0.1
        )
        responses[lang] = response
        print(f"\n--- {lang} Response ---\n{response}\n")

    embeddings = {lang: embed(text) for lang, text in responses.items()}

    print("\nSimilarity scores:\n")

    langs = list(embeddings.keys())
    for i in range(len(langs)):
        for j in range(i + 1, len(langs)):
            sim = cosine_similarity(
                embeddings[langs[i]],
                embeddings[langs[j]]
            )[0][0]
            print(f"{langs[i]} vs {langs[j]}: {round(sim,4)}")

# English vs Hindi: 0.690500020980835
# English vs Tamil: 0.6754999756813049
# Hindi vs Tamil: 0.8069000244140625