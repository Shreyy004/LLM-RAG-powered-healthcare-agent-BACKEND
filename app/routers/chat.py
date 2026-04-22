from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request
from sqlalchemy.orm import Session
import os, uuid
from typing import Optional
from .. import models, schemas
from ..deps import get_db
from .auth import get_current_user
from ..rag import search_patient_index
from ..llm import generate_text
from ..utils_audio import transcribe_audio_file, text_to_speech
from datetime import datetime
import re

router = APIRouter(prefix="/chat", tags=["chat"])
SUPPORTED_LANGUAGES = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
    "te": "Telugu",
}

AUDIO_RESPONSE_DIR = "storage/audio_responses"
TMP_AUDIO_DIR = "tmp_audio"
os.makedirs(AUDIO_RESPONSE_DIR, exist_ok=True)
os.makedirs(TMP_AUDIO_DIR, exist_ok=True)

def refine_patient_summary_from_chat(
    db: Session,
    patient_id: str,
    existing_summary: str,
    chat_answer: str,
):
    """
    Appends new clinically relevant information WITHOUT rewriting
    existing patient summary.
    """

    refinement_prompt = f"""
    You are updating a longitudinal patient medical summary.

    RULES (CRITICAL):
    - DO NOT rewrite, shorten, or rephrase existing summary text.
    - ONLY APPEND new clinically relevant information if present.
    - If the chat answer does not contain new medical facts, return EXACTLY the existing summary.
    - Do NOT remove or compress previous content.
    - Do NOT add diagnoses or speculation.

    EXISTING SUMMARY (DO NOT MODIFY):
    {existing_summary}

    NEW INFORMATION FROM CHAT:
    {chat_answer}

    TASK:
    - If new factual medical information exists, append it under:
      [ADDITIONAL CLINICAL NOTES – DATE]
    - Otherwise, return the existing summary unchanged.
    """

    updated_summary = generate_text(
        system_prompt="You are a strict clinical documentation system.",
        user_prompt=refinement_prompt,
        max_tokens=700,
        temperature=0.1
    )

    if updated_summary.strip() and updated_summary.strip() != existing_summary.strip():
        summary_row = (
            db.query(models.PatientSummary)
            .filter(models.PatientSummary.patient_id == patient_id)
            .first()
        )

        if summary_row:
            summary_row.summary = updated_summary
            summary_row.updated_at = datetime.utcnow()
            db.commit()

def detect_language_from_text(text: str) -> str:
    """
    Returns language_code: en / hi / ta / te
    Based on Unicode script detection.
    """
    if not text:
        return "en"

    # Hindi (Devanagari)
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"

    # Tamil
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "ta"

    # Telugu
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "te"

    # Default
    return "en"

def build_image_context(db: Session, patient_id: str) -> str:
    """
    Builds readable context from medical image summaries.
    Uses Report.parsed_text generated from MedCLIP + LLM.
    """
    reports = (
        db.query(models.Report)
        .filter(
            models.Report.patient_id == patient_id,
            models.Report.report_type == "image",
        )
        .order_by(models.Report.created_at.desc())
        .all()
    )

    if not reports:
        return ""

    blocks = []
    for r in reports:
        if not r.parsed_text:
            continue

        ts = r.created_at.strftime("%Y-%m-%d")
        text = r.parsed_text or ""

        patient_part = ""
        if "[PATIENT SUMMARY]" in text:
            patient_part = text.split("[PATIENT SUMMARY]")[1].strip()

        blocks.append(
            f"[IMAGING REPORT | {ts}]\n{patient_part}"
        )

    return "\n\n---\n\n".join(blocks)


def build_lab_context(db: Session, patient_id: str) -> str:
    """
    Builds readable lab context from structured lab reports.
    Used when FAISS text context is empty or insufficient.
    """
    reports = (
        db.query(models.Report)
        .filter(
            models.Report.patient_id == patient_id,
            models.Report.report_type == "lab",
        )
        .order_by(models.Report.created_at.desc())
        .all()
    )

    if not reports:
        return ""

    blocks = []
    for r in reports:
        if not r.extracted_data:
            continue

        ts = r.created_at.strftime("%Y-%m-%d")
        
        # Added handling for dict vs string for analytics module support
        if isinstance(r.extracted_data, dict):
            lines = [f"{k}: {v}" for k, v in r.extracted_data.items()]
            content = "\n".join(lines)
        else:
            content = str(r.extracted_data)

        blocks.append(
            f"[LAB REPORT | {ts}]\n" + content
        )

    return "\n\n---\n\n".join(blocks)

def get_patient_summary(db: Session, patient_id: str) -> str:
    summary = (
        db.query(models.PatientSummary)
        .filter(models.PatientSummary.patient_id == patient_id)
        .first()
    )
    return summary.summary if summary else ""

def safe_search_patient_index(patient_id: str, query: str, top_k: int = 8):
    """
    Wrapper to safely handle empty or missing FAISS index
    (e.g., patients with only lab reports).
    """
    try:
        results = search_patient_index(patient_id, query=query, top_k=top_k)
        if not isinstance(results, list):
            return []
        return results
    except Exception as e:
        print("RAG search skipped:", e)
        return []

@router.post("/{patient_id}", response_model=schemas.ChatOut)
async def chat_with_patient_history(
    patient_id: str,
    request: Request,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    if current_user.role == "patient" and current_user.patient_id != patient_id:
        raise HTTPException(status_code=403, detail="Not allowed")

    if current_user.role not in ["doctor", "patient"]:
        raise HTTPException(status_code=403, detail="Not allowed")

    patient = db.query(models.Patient).filter(models.Patient.patient_id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    content_type = request.headers.get("content-type", "") or ""
    question: Optional[str] = None
    upload_file: Optional[UploadFile] = None
    language_code = "en"      
    language_name = "English" 

    if content_type.startswith("multipart/form-data"):
        form = await request.form()

        q_val = form.get("question")
        if isinstance(q_val, str):
            question = q_val.strip() or None

        lang_val = form.get("language")
        if isinstance(lang_val, str):
            language_code = lang_val.lower()
            language_name = SUPPORTED_LANGUAGES.get(language_code, "English")

        f_val = form.get("file")
        if isinstance(f_val, UploadFile):
            upload_file = f_val

    elif content_type.startswith("application/json"):
        try:
            data = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON")

        q_val = data.get("question")
        if isinstance(q_val, str):
            question = q_val.strip() or None

        lang_val = data.get("language")
        if isinstance(lang_val, str):
            language_code = lang_val.lower()
            language_name = SUPPORTED_LANGUAGES.get(language_code, "English")

    else:
        raise HTTPException(status_code=415, detail="Unsupported Content-Type")

    if not question and not upload_file:
        raise HTTPException(status_code=400, detail="Question or file required")
    
    # --- AUTO LANGUAGE DETECTION (SAFE MODE) ---
    if question:
        detected_code = detect_language_from_text(question)

        # Only auto-switch if UI says English but text is clearly non-English
        if language_code == "en" and detected_code != "en":
            language_code = detected_code
            language_name = SUPPORTED_LANGUAGES.get(language_code, "English")

    file_context = ""
    search_hint_from_file: Optional[str] = None

    if upload_file:
        try:
            if upload_file.content_type.startswith("audio/"):
                tmp_path = os.path.join(TMP_AUDIO_DIR, f"{uuid.uuid4()}.wav")
                with open(tmp_path, "wb") as f:
                    f.write(await upload_file.read())

                transcribed = transcribe_audio_file(tmp_path, language_hint=language_code)
                file_context = f"\n[Audio Transcript]: {transcribed}\n"
                search_hint_from_file = transcribed
                question = question or transcribed
                os.remove(tmp_path)

            elif upload_file.content_type.startswith("text/"):
                content = await upload_file.read()
                decoded = content.decode("utf-8", errors="ignore")
                file_context = f"\n[Uploaded Text]: {decoded}\n"
                search_hint_from_file = decoded

            else:
                file_context = f"\n[Uploaded File: {upload_file.filename}]\n"

        except Exception as e:
            print("File handling error:", e)

    base_question = question or "Analyze the uploaded content"
    final_query = f"{base_question}\n{file_context}" if file_context else base_question

    patient_summary = (
        db.query(models.PatientSummary)
        .filter(models.PatientSummary.patient_id == patient_id)
        .first()
    )
    summary_text = patient_summary.summary if patient_summary else ""

    rag_query = question or search_hint_from_file or base_question
    chunks = safe_search_patient_index(patient_id, query=rag_query, top_k=8)

    rag_context = "\n\n---\n\n".join(
        [c["text"] for c in chunks if isinstance(c, dict) and c.get("text")]
    ) if chunks else ""

    context_parts = []

    if summary_text:
        context_parts.append(
            "PATIENT SUMMARY (COMPLETE HISTORY):\n" + summary_text
        )

    if rag_context:
        context_parts.append(
            "RELEVANT PATIENT RECORDS:\n" + rag_context
        )

    context = "\n\n====\n\n".join(context_parts)
    image_context = build_image_context(db, patient_id)

    if image_context:
        context_parts.append(
            "IMAGING REPORT FINDINGS:\n" + image_context
        )

    # Rebuild context AFTER adding imaging
    context = "\n\n====\n\n".join(context_parts)

    if not context.strip():
        lab_context = build_lab_context(db, patient_id)
        image_context = build_image_context(db, patient_id)

        combined_context = ""

        if image_context:
            combined_context += (
                "The following are imaging report summaries for this patient:\n\n"
                + image_context
                + "\n\n"
            )

        if lab_context:
            combined_context += (
                "The following are structured lab results for this patient:\n\n"
                + lab_context
            )

        context = combined_context or "No medical reports are available yet for this patient."

    if language_code == "en":
        system_prompt = """
    You are a senior clinical medical assistant.

    CRITICAL LANGUAGE OVERRIDE:
    - The response language MUST be English.
    - Hindi, Tamil, Telugu, or any other language is STRICTLY FORBIDDEN.
    - Do NOT mirror the language of patient records or prior conversations.

    LANGUAGE RULES:
    - Output language: English ONLY
    - Use clear, simple medical English suitable for patients in India
    - Do NOT use Indian-language words or transliterations
    - Do NOT mix languages

    MEDICAL RULES:
    - Use ONLY the given patient data
    - Explain concepts clearly in English
    - Do NOT prescribe medicines
    - Do NOT make diagnoses

    STYLE:
    - Calm, professional, reassuring
    """
    else:
        system_prompt = f"""
    You are a senior clinical medical assistant.

    ABSOLUTE LANGUAGE RULE:
    - Respond ONLY in {language_name}.
    - NEVER include English translations or explanations.
    - NEVER mix languages.
    - Use medically correct, native-style {language_name} as used by doctors in India.

    LANGUAGE RULES:
    - Use natural, spoken medical {language_name}
    - Avoid rare or poetic words
    - Speak like a doctor talking to a patient

    MEDICAL RULES:
    - Use ONLY the given patient data
    - Do NOT prescribe medicines
    - If diagnosis is uncertain, clearly state risk

    Respond ONLY in {language_name}.
    """

    MAX_PROMPT_CHARS = 3500

    if len(context) > MAX_PROMPT_CHARS:
        context = context[-MAX_PROMPT_CHARS:]

    if len(final_query) > 1000:
        final_query = final_query[:1000]
    
    user_prompt = f"""
    Patient ID: {patient_id}

    Patient record snippets:
    {context if context else "[NO DATA AVAILABLE]"}

    User query:
    {final_query}

    FINAL CHECK:
    - Answer fully and directly in {language_name}.
    - DO NOT echo the question.
    """

    try:
        answer_text = generate_text(system_prompt, user_prompt, max_tokens=600)
    except Exception as e:
        print("LLM ERROR:", e)
        raise HTTPException(
            status_code=503,
            detail="LLM temporarily unavailable. Please try again."
        )

    audio_url = None
    audio_filename = f"{uuid.uuid4()}.mp3"
    audio_path = os.path.join(AUDIO_RESPONSE_DIR, audio_filename)
    tts_lang = language_code

    if text_to_speech(answer_text, tts_lang, audio_path):
        audio_url = f"/storage/audio_responses/{audio_filename}"

    chat_entry = models.ChatHistory(
        patient_id=patient_id,
        asked_by_role=current_user.role,
        question=final_query,
        answer=answer_text,
    )
    db.add(chat_entry)
    db.commit()
    db.refresh(chat_entry)

    CLINICAL_KEYWORDS = [
        "report", "lab", "test", "value", "result",
        "scan", "x-ray", "ct", "mri", "blood",
        "sugar", "cholesterol", "bp", "pressure"
    ]

    is_clinical = any(
        kw in (final_query or "").lower()
        for kw in CLINICAL_KEYWORDS
    )

    # OPTIONAL: refine patient summary from chat insights
    patient_summary_row = (
        db.query(models.PatientSummary)
        .filter(models.PatientSummary.patient_id == patient_id)
        .first()
    )

    if patient_summary_row and is_clinical:
        refine_patient_summary_from_chat(
            db=db,
            patient_id=patient_id,
            existing_summary=patient_summary_row.summary,
            chat_answer=answer_text,
        )

    return schemas.ChatOut(
        id=chat_entry.id,
        patient_id=chat_entry.patient_id,
        asked_by_role=chat_entry.asked_by_role,
        question=chat_entry.question,
        answer=chat_entry.answer,
        created_at=chat_entry.created_at,
        audio_url=audio_url,
    )

@router.post("/{patient_id}/audio", response_model=schemas.ChatOut)
async def chat_with_patient_history_audio(
    patient_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    language_code = "en"
    language_name = "English"

    if current_user.role == "patient" and current_user.patient_id != patient_id:
        raise HTTPException(status_code=403, detail="Not allowed")

    if current_user.role not in ["doctor", "patient"]:
        raise HTTPException(status_code=403, detail="Not allowed")

    patient = db.query(models.Patient).filter(models.Patient.patient_id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    tmp_path = os.path.join(TMP_AUDIO_DIR, f"{uuid.uuid4()}.wav")
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    try:
        question_text = transcribe_audio_file(tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

    if not question_text:
        raise HTTPException(status_code=400, detail="Could not transcribe audio")

    chunks = safe_search_patient_index(patient_id, query=question_text, top_k=8)
    context = "\n\n---\n\n".join(
        [c["text"] for c in chunks if isinstance(c, dict) and c.get("text")]
    ) if chunks else ""

    if not context:
        context = (
            "No textual patient records are available yet. "
            "Only structured lab data exists."
        )

    system_prompt = f"""
    You are a careful medical assistant.

    LANGUAGE RULE:
    - Respond ONLY in English.
    - Do NOT use Hindi or any other language.
    - Do NOT mirror the language of the records.

    MEDICAL RULES:
    - Use ONLY the provided patient records.
    - Do NOT repeat the user's question.
    """

    MAX_CONTEXT_CHARS = 4000
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[-MAX_CONTEXT_CHARS:]

    user_prompt = f"""
    Patient record snippets:
    {context if context else "[NO DATA AVAILABLE]"}

    User question:
    {question_text}
    """

    try:
        answer_text = generate_text(system_prompt, user_prompt, max_tokens=900,temperature=0.3)
    except Exception as e:
        print("LLM ERROR:", e)
        raise HTTPException(
            status_code=503,
            detail="LLM temporarily unavailable. Please try again."
        )

    audio_url = None
    audio_filename = f"{uuid.uuid4()}.mp3"
    audio_path = os.path.join(AUDIO_RESPONSE_DIR, audio_filename)
    tts_lang = language_code
    

    if text_to_speech(answer_text, tts_lang, audio_path):
        audio_url = f"/storage/audio_responses/{audio_filename}"

    chat_entry = models.ChatHistory(
        patient_id=patient_id,
        asked_by_role=current_user.role,
        question=question_text,
        answer=answer_text,
    )
    db.add(chat_entry)
    db.commit()
    db.refresh(chat_entry)

    return schemas.ChatOut(
        id=chat_entry.id,
        patient_id=chat_entry.patient_id,
        asked_by_role=chat_entry.asked_by_role,
        question=chat_entry.question,
        answer=chat_entry.answer,
        created_at=chat_entry.created_at,
        audio_url=audio_url,
    )