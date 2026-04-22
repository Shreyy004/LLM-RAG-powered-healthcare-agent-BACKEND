import os
import csv
import io
import json
from datetime import datetime
from typing import List

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from ..utils_preprocess import normalize_analytics_payload
from .. import models, schemas
from ..deps import get_db
from .auth import get_current_user, get_password_hash

from ..utils_text import extract_text_from_file, calculate_content_hash
from ..utils_preprocess import clean_medical_text,normalize_analytics_payload
from ..utils_image import extract_image_embedding, generate_image_caption
from ..utils_audio import audio_report_to_text

from ..rag import (
    add_text_to_index,
    add_image_to_index,
    search_patient_index,
    search_by_vector,
    get_patient_index_stats
)

from ..llm import generate_text

router = APIRouter(prefix="/reports", tags=["reports"])

REPORTS_DIR = os.path.join("storage", "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)
def build_full_patient_context(db: Session, patient_id: str) -> str:
    reports = (
        db.query(models.Report)
        .filter(models.Report.patient_id == patient_id)
        .order_by(models.Report.created_at.asc())
        .all()
    )

    sections = []
    for r in reports:
        header = f"[{r.report_type.upper()} | {r.created_at.isoformat()}]"
        sections.append(f"{header}\n{r.parsed_text}")

    return "\n\n".join(sections)


def upsert_patient_summary(db: Session, patient_id: str, summary_text: str):
    existing = (
        db.query(models.PatientSummary)
        .filter(models.PatientSummary.patient_id == patient_id)
        .first()
    )

    if existing:
        existing.summary = summary_text
        existing.updated_at = datetime.utcnow()
    else:
        db.add(
            models.PatientSummary(
                patient_id=patient_id,
                summary=summary_text,
            )
        )

    db.commit()

# =========================================================
# SINGLE REPORT UPLOAD (UNCHANGED)
# =========================================================
@router.post("/upload", response_model=schemas.ReportOut)
async def upload_report(
    patient_id: str = Form(...),
    report_type: str = Form("text"),
    extracted_data: str | None = Form(None),
    file: UploadFile | None = File(None),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    patient = (
        db.query(models.Patient)
        .filter(models.Patient.patient_id == patient_id)
        .first()
    )
    if not patient:
        patient = models.Patient(
            patient_id=patient_id,
            name=f"Patient {patient_id}",
            dob="01/01/2000",
            gender="Unknown",
        )
        db.add(patient)
        db.commit()
        db.refresh(patient)

    if report_type == "lab":
        try:
            parsed = json.loads(extracted_data or "{}")
            normalized = normalize_analytics_payload(parsed)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid lab JSON")

        db_report = models.Report(
            patient_id=patient_id,
            uploaded_by=current_user.id,
            uploader_role=current_user.role,
            report_type="lab",
            extracted_data=normalized,
            parsed_text=f"Structured lab report\n\n{json.dumps(parsed, indent=2)}",
            file_path=f"lab://{patient_id}/{datetime.utcnow().isoformat()}",
        )

        db.add(db_report)
        db.commit()
        db.refresh(db_report)
        add_text_to_index(patient_id, db_report.id, db_report.parsed_text)

        full_context = build_full_patient_context(db, patient_id)

        return db_report

    if not file:
        raise HTTPException(status_code=400, detail="File required")

    file_bytes = await file.read()
    content_hash = calculate_content_hash(file_bytes)

    duplicate = (
        db.query(models.Report)
        .filter(
            models.Report.patient_id == patient_id,
            models.Report.content_hash == content_hash,
        )
        .first()
    )
    if duplicate:
        raise HTTPException(status_code=400, detail="Duplicate report")

    ext = os.path.splitext(file.filename)[1].lower()
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    filename = f"{patient_id}_{timestamp}{ext}"

    patient_dir = os.path.join(REPORTS_DIR, patient_id)
    os.makedirs(patient_dir, exist_ok=True)

    file_path = os.path.join(patient_dir, filename)
    with open(file_path, "wb") as f:
        f.write(file_bytes)

    is_audio = ext in [".wav", ".mp3", ".m4a", ".ogg"]

    if is_audio:
        try:
            raw_text = audio_report_to_text(file_path, language_hint="English")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Audio transcription failed: {str(e)}")

        parsed_text = clean_medical_text(raw_text)

        db_report = models.Report(
            patient_id=patient_id,
            uploaded_by=current_user.id,
            uploader_role=current_user.role,
            file_path=file_path,
            content_hash=content_hash,
            parsed_text=parsed_text,
            report_type="audio",   # 🔥 NEW TYPE
        )

        db.add(db_report)
        db.commit()
        db.refresh(db_report)

        add_text_to_index(patient_id, db_report.id, parsed_text)

        return db_report
    
    raw_text = extract_text_from_file(file_path)

    if ext in [".json"]:
        try:
            parsed_json = json.loads(raw_text)
        except Exception:
            parsed_json = {}

        normalized = normalize_analytics_payload(parsed_json)

        db_report = models.Report(
            patient_id=patient_id,
            uploaded_by=current_user.id,
            uploader_role=current_user.role,
            report_type="lab",
            extracted_data=normalized,
            parsed_text=(
            "Structured lab report\n\n"
            + json.dumps(normalized, indent=2)
            ),
            file_path=file_path,
            content_hash=content_hash,
        )

        db.add(db_report)
        db.commit()
        db.refresh(db_report)
        add_text_to_index(patient_id, db_report.id, db_report.parsed_text)

        full_context = build_full_patient_context(db, patient_id)

        return db_report

    parsed_text = clean_medical_text(raw_text)
    is_image = ext in [".png", ".jpg", ".jpeg"]
    if is_image:
        raise HTTPException(
            status_code=400,
            detail="Image uploads must use /analytics/image/upload"
        )

    db_report = models.Report(
        patient_id=patient_id,
        uploaded_by=current_user.id,
        uploader_role=current_user.role,
        file_path=file_path,
        content_hash=content_hash,
        parsed_text=parsed_text,
        report_type="image" if is_image else "text",
    )

    db.add(db_report)
    db.commit()
    db.refresh(db_report)

    add_text_to_index(patient_id, db_report.id, parsed_text)
    full_context = build_full_patient_context(db, patient_id)


    return db_report

# =========================================================
# CSV BULK PATIENT CREATION + SUMMARY (FINAL FIX)
# =========================================================
@router.post("/upload-csv")
async def upload_bulk_patients_csv(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    if current_user.role != "lab_tech":
        raise HTTPException(status_code=403, detail="Lab tech access required")

    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files supported")

    decoded = (await file.read()).decode("utf-8")
    reader = csv.DictReader(io.StringIO(decoded))

    required_columns = {"patient_id", "Name"}
    if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
        raise HTTPException(
            status_code=400,
            detail=f"CSV must contain columns: {required_columns}",
        )

    created = 0
    skipped = []

    for idx, row in enumerate(reader, start=1):
        try:
            patient_id = row.get("patient_id", "").strip()
            name = row.get("Name", "").strip()

            if not patient_id or not name:
                skipped.append({"row": idx, "reason": "Missing patient_id or Name"})
                continue

            patient = db.query(models.Patient).filter(
                models.Patient.patient_id == patient_id
            ).first()
            if not patient:
                patient = models.Patient(
                    patient_id=patient_id,
                    name=name,
                    gender=row.get("Gender"),
                    dob="01/01/2000",
                )
                db.add(patient)
                db.flush()

            user = db.query(models.User).filter(
                models.User.username == patient_id
            ).first()
            if not user:
                user = models.User(
                    username=patient_id,
                    role="patient",
                    patient_id=patient_id,
                    password_hash=get_password_hash(f"patient@{patient_id}"),
                    force_password_reset=True,
                )
                db.add(user)

            csv_text = "\n".join(f"{k}: {v}" for k, v in row.items() if v)

            doctor_summary = generate_text(
                "Generate a concise clinical summary from the data below. Do not diagnose.",
                csv_text,
                max_tokens=250,
            )

            patient_summary = generate_text(
                "Explain the health information below in simple language.",
                csv_text,
                max_tokens=200,
            )

            # 🔥 IMPORTANT FIX: report_type = "text"
            csv_report = models.Report(
                patient_id=patient_id,
                uploaded_by=current_user.id,
                uploader_role=current_user.role,
                report_type="text",
                source_label="bulk_patient_upload",
                extracted_data=row,
                parsed_text=(
                    f"[DOCTOR SUMMARY]\n{doctor_summary}\n\n"
                    f"[PATIENT SUMMARY]\n{patient_summary}"
                ),
            )

            db.add(csv_report)
            db.commit()
            add_text_to_index(patient_id, csv_report.id, csv_report.parsed_text)
            full_context = build_full_patient_context(db, patient_id)

            created += 1

        except Exception as e:
            db.rollback()
            skipped.append({"row": idx, "reason": str(e)})

    return {
        "message": "CSV processed successfully",
        "patients_processed": created,
        "rows_skipped": skipped,
    }

# =========================================================
# EXISTING ENDPOINTS (UNCHANGED)
# =========================================================
@router.get("/by-patient/{patient_id}", response_model=List[schemas.ReportOut])
def get_reports_for_patient(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    return (
        db.query(models.Report)
        .filter(models.Report.patient_id == patient_id)
        .order_by(models.Report.created_at.desc())
        .all()
    )


@router.get("/search/{patient_id}")
def search_reports_for_patient(
    patient_id: str,
    query: str,
    top_k: int = 5,
    current_user: models.User = Depends(get_current_user),
):
    return {
        "patient_id": patient_id,
        "results": search_patient_index(patient_id, query, top_k),
    }


@router.get("/debug-index/{patient_id}")
def debug_patient_index(
    patient_id: str,
    current_user: models.User = Depends(get_current_user),
):
    return get_patient_index_stats(patient_id)


@router.delete("/{report_id}")
def delete_report(
    report_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    if current_user.role != "doctor":
        raise HTTPException(status_code=403, detail="Only doctors can delete reports")

    report = db.query(models.Report).filter(
        models.Report.id == report_id
    ).first()

    if not report:
        raise HTTPException(status_code=404, detail="Report not found")

    db.delete(report)
    db.commit()
    return {"message": "Report deleted successfully"}