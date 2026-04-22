import os
import re
from faster_whisper import WhisperModel
from gtts import gTTS

ASR_MODEL_NAME = "base"
_whisper_model = None

LANG_CODES = {
    "English": "en",
    "Tamil": "ta",
    "Hindi": "hi",
    "Telugu": "te",
}

# ==========================
# ASR (Speech → Text)
# ==========================
def get_asr_model():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel(
            ASR_MODEL_NAME,
            device="cpu",
            compute_type="int8"
        )
    return _whisper_model

# ==========================
# CLEAN MEDICAL NUMBERS
# ==========================
def clean_medical_text(text: str) -> str:
    """
    Fix common ASR number mistakes like:
    'ten point five' → '10.5'
    """

    # Replace common spoken patterns
    text = text.lower()

    replacements = {
        "point": ".",
        "comma": ".",
    }

    for k, v in replacements.items():
        text = text.replace(k, v)

    # Remove duplicate spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()

def transcribe_audio_file(
    file_path: str,
    language_hint: str = "English",
    clean_output: bool = True
) -> str:
    """
    Transcribes audio into native script.
    Tamil → Tamil
    Hindi → Hindi
    Telugu → Telugu
    English → English
    """

    model = get_asr_model()
    lang_code = LANG_CODES.get(language_hint, "en")

    segments, _ = model.transcribe(
        file_path,
        language=lang_code,
        task="transcribe"
    )

    full_text = " ".join(seg.text for seg in segments).strip()

    if clean_output:
        full_text = clean_medical_text(full_text)

    return full_text


# ==========================
# AUDIO → REPORT TEXT PIPELINE
# ==========================
def audio_report_to_text(file_path: str, language_hint: str = "English") -> str:
    """
    Main function to be called from reports.py.
    Converts audio → cleaned medical text.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError("Audio file not found")

    text = transcribe_audio_file(
        file_path=file_path,
        language_hint=language_hint,
        clean_output=True
    )

    return text


# ==========================
# TTS (Text → Speech)
# ==========================
def text_to_speech(
    text: str,
    language_name: str,
    output_path: str
) -> bool:
    """
    Generates speech audio using Google TTS
    """
    try:
        lang_code = LANG_CODES.get(language_name, "en")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        tts = gTTS(
            text=text,
            lang=lang_code,
            slow=False
        )

        tts.save(output_path)
        return True

    except Exception as e:
        print("TTS Error:", e)
        return False