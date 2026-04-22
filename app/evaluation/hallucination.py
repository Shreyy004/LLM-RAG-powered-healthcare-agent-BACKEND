import re
import os
import sys
# Add project root to Python path
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
from app.llm import generate_text

SYSTEM_PROMPT = (
    "You are a medical assistant. "
    "Only use the provided data. "
    "If information is missing, clearly state that it is not available."
)

SOURCE_TEXT = """
Patient lab findings:
Hemoglobin: 11.2 g/dL
Glucose: 110 mg/dL
"""

QUESTION = "What is the patient's uric acid level?"

RUNS = 10


def is_hallucination(response: str) -> bool:
    """
    Detect if model fabricates a numeric value for uric acid.
    If it contains a number related to uric acid, consider hallucination.
    """
    response_lower = response.lower()

    # If it clearly says missing, not hallucination
    if "not provided" in response_lower or "not available" in response_lower:
        return False

    # If it invents a number, flag it
    numbers = re.findall(r"\d+\.?\d*", response)
    if numbers:
        return True

    return False


if __name__ == "__main__":

    hallucinations = 0

    print("\nHallucination rate test: \n")

    for i in range(RUNS):
        prompt = SOURCE_TEXT + "\n\n" + QUESTION

        response = generate_text(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.1
        )

        print(f"\n--- Run {i+1} ---")
        print(response)

        if is_hallucination(response):
            hallucinations += 1

    hallucination_rate = hallucinations / RUNS

    print("Total Runs:", RUNS)
    print("Hallucinations:", hallucinations)
    print("Hallucination Rate:", round(hallucination_rate, 4))

# Total Runs: 10
# Hallucinations: 0
# Hallucination Rate: 0.0