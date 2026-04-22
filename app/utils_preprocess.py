import re
import unicodedata


def clean_medical_text(text: str) -> str:
    """
    Perform healthcare-specific preprocessing on extracted text
    BEFORE generating embeddings for RAG.
    """

    if not text or not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("•", "- ").replace("", "- ")

    text = re.sub(r"[^\x20-\x7E\n\t]", "", text)

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    text = re.sub(
        r"([A-Za-z][A-Za-z0-9 %/()-]{3,})\n([0-9].{0,12})",
        r"\1: \2",
        text
    )

    unit_map = {
        "mg/dl": "mg/dL",
        "mg / dl": "mg/dL",
        "mmol/l": "mmol/L",
        "mmol / l": "mmol/L",
        "iu/l": "IU/L",
        "iu / l": "IU/L",
        "g/dl": "g/dL",
        "g / dl": "g/dL"
    }

    for k, v in unit_map.items():
        text = re.sub(k, v, text, flags=re.IGNORECASE)

    text = re.sub(r"(\d)O(\d)", r"\1 0 \2", text)
    text = re.sub(r"O(?=\d)", "0", text)
    text = re.sub(r"(?<=\d)O", "0", text)

    abbrev = {
        r"\bBP\b": "Blood Pressure",
        r"\bHR\b": "Heart Rate",
        r"\bRR\b": "Respiratory Rate",
        r"\bTemp\b": "Temperature",
        r"\bDx\b": "Diagnosis",
        r"\bRx\b": "Prescription",
        r"\bHx\b": "History",
        r"\bTx\b": "Treatment",
    }

    for pattern, expanded in abbrev.items():
        text = re.sub(pattern, expanded, text)

    lines = text.split("\n")
    cleaned_lines = []
    seen = set()

    for line in lines:
        stripped = line.strip()
        if stripped not in seen:
            cleaned_lines.append(line)
            seen.add(stripped)

    text = "\n".join(cleaned_lines)

    return text.strip()


# ======================================================
# ✅ ANALYTICS NORMALIZATION (NEW – DO NOT USE FOR RAG)
# ======================================================

def extract_number(value):
    """
    Extract numeric value from strings like:
    '8.5%', '182 mg/dL', '165 mmHg'
    """
    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        match = re.search(r"[\d.]+", value)
        return float(match.group()) if match else None

    return None


import re

IGNORE_KEYS = {
    "age",
    "patient_id",
    "name",
    "description"
}

UNIT_REGEX = r"(mg/dl|mmol/l|mmhg|%|iu/l|g/dl|ng/ml)"

def normalize_key(key: str) -> str:
    key = key.lower().strip()
    key = re.sub(rf"\b{UNIT_REGEX}\b", "", key)
    key = re.sub(r"[^a-z0-9]+", "_", key)
    return key.strip("_")


def extract_number(value):
    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        match = re.search(r"[-+]?\d*\.?\d+", value)
        return float(match.group()) if match else None

    return None


def normalize_analytics_payload(data: dict) -> dict:
    normalized = {}

    if not isinstance(data, dict):
        return normalized

    for key, value in data.items():
        norm_key = normalize_key(key)

        # Ignore metadata
        if norm_key in IGNORE_KEYS:
            continue

        val = extract_number(value)
        if val is None:
            continue

        # ✅ Preserve EVERY numeric metric
        normalized[norm_key] = val

    return normalized

