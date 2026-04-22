import re
from app.llm import generate_text

SYSTEM_PROMPT = "You are a medical assistant. Generate a concise clinical summary."

SOURCE_TEXT = """
Patient lab findings:
Hemoglobin: 11.2 g/dL
Uric Acid: 8.5 mg/dL
Glucose: 110 mg/dL
Cholesterol: 210 mg/dL
"""

def extract_parameters(text):
    """
    Extract lab parameter names before colon.
    Example: 'Hemoglobin: 11.2' -> Hemoglobin
    """
    pattern = r"([A-Za-z ]+):"
    return re.findall(pattern, text)

if __name__ == "__main__":

    summary = generate_text(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=SOURCE_TEXT,
        temperature=0.1
    )

    print("\nGenerated summary\n")
    print(summary)

    source_params = extract_parameters(SOURCE_TEXT)
    summary_params = extract_parameters(summary)

    source_set = set([p.strip().lower() for p in source_params])
    summary_set = set([p.strip().lower() for p in summary_params])

    matched = source_set.intersection(summary_set)

    coverage = len(matched) / len(source_set) if source_set else 0

    print("Source Parameters:", source_set)
    print("Mentioned Parameters:", summary_set)
    print("Matched:", matched)
    print("Coverage Score:", round(coverage, 4))

# Source Parameters: {'uric acid', 'cholesterol', 'glucose', 'hemoglobin', 'patient lab findings'}
# Mentioned Parameters: {'uric acid', 'cholesterol', 'clinical summary', 'glucose', 'the patient presents with the following lab findings', 'hemoglobin', 'note'}
# Matched: {'uric acid', 'cholesterol', 'glucose', 'hemoglobin'}
# Coverage Score: 0.8