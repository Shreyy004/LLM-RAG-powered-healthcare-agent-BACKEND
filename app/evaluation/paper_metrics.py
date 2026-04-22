import time
import os
import sys
# Add project root to Python path
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
from app.rag import search_patient_index
from app.llm import generate_text


PATIENT_ID = "59"
QUERY = "Explain the patient's imaging findings and clinical condition."


def measure_retrieval(patient_id, query):
    start = time.time()

    chunks = search_patient_index(patient_id, query=query, top_k=8)

    end = time.time()

    retrieval_time = end - start

    context = "\n".join([c["text"] for c in chunks if "text" in c])

    return retrieval_time, context


def measure_generation(context, query):

    system_prompt = "You are a clinical assistant."

    user_prompt = f"""
    Patient record snippets:
    {context}

    Question:
    {query}
    """

    start = time.time()

    response = generate_text(
        system_prompt,
        user_prompt,
        max_tokens=300,
        temperature=0.1
    )

    end = time.time()

    generation_time = end - start

    return generation_time, response


def main():

    print("Running Paper Evaluation...\n")

    # Retrieval
    retrieval_time, context = measure_retrieval(PATIENT_ID, QUERY)

    # Generation
    generation_time, response = measure_generation(context, QUERY)

    total_time = retrieval_time + generation_time

    print("Retrieval Time:", retrieval_time, "seconds")
    print("Generation Time:", generation_time, "seconds")
    print("Total Pipeline Time:", total_time, "seconds")

    print("\n--- Generated Summary Example ---\n")
    print(response)


if __name__ == "__main__":
    main()