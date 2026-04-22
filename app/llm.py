import requests
import json

# Ollama server + model name
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "translategemma:4b" 

def generate_text(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 600,
    temperature: float = 0.1
) -> str:
    """
    Calls local Ollama with configurable decoding parameters.
    """

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature,   
            "top_p": 0.9,
            "stop": [
                "User:", "Question:", "Medical Agent:",
                "Answer:", "[USER]", "[SYSTEM]"
            ]
        },
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "").strip()

    except Exception as e:
        print("Ollama generation error:", repr(e))
        return "I encountered an error. Please try again."
    
def build_medical_prompt(findings):
    findings_text = "\n".join(
        [f"- {f['label']} (confidence {f['confidence']:.2f})" for f in findings]
    )

    return f"""
    You are a clinical assistant.

    A medical image was analyzed using a vision-language model.

    Probable findings:
    {findings_text}

    Tasks:
    1. Identify what type of medical image this is.
    2. Explain the possible abnormal findings in simple clinical language.
    3. Clearly state that this is NOT a medical diagnosis.
    4. Provide a concise clinical summary.
    """
