import time
import os
import sys
# Add project root to Python path
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
import numpy as np
from app.llm import generate_text
from app.rag import search_patient_index

PATIENT_ID = "SID-101"
QUERY = "Show recent lab findings including uric acid and glucose levels."

RUNS = 10

if __name__ == "__main__":

    retrieval_times = []
    generation_times = []
    total_times = []

    print("\nRunning tests...\n")

    for i in range(RUNS):

        start_total = time.time()

        # --- Retrieval ---
        start_retrieval = time.time()
        results = search_patient_index(PATIENT_ID, QUERY, top_k=5)
        retrieval_time = time.time() - start_retrieval

        # --- LLM Generation ---
        start_gen = time.time()
        response = generate_text(
            system_prompt="You are a medical assistant.",
            user_prompt=QUERY,
            temperature=0.1
        )
        generation_time = time.time() - start_gen

        total_time = time.time() - start_total

        retrieval_times.append(retrieval_time)
        generation_times.append(generation_time)
        total_times.append(total_time)

        print(f"Run {i+1}: Total={round(total_time,3)}s")

    print("\nResults: ")

    print("\nRetrieval Mean:", round(np.mean(retrieval_times),3), "s")
    print("Generation Mean:", round(np.mean(generation_times),3), "s")
    print("Total Mean:", round(np.mean(total_times),3), "s")

    print("\n95th Percentile Total:",
          round(np.percentile(total_times,95),3), "s")
    
# Retrieval Mean: 0.01 s
# Generation Mean: 7.639 s
# Total Mean: 7.649 s
# 95th Percentile Total: 9.203 s