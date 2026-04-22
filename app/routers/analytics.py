from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from collections import defaultdict
import os
import uuid

from ..utils_image import extract_medclip_embedding, analyze_medical_image_semantically
from ..deps import get_db
from ..models import ImageEmbedding

from app.utils_analytics import safe_dict, safe_list
from app.utils_preprocess import normalize_analytics_payload
from app import models
from app.routers.auth import get_current_user
from ..utils_analytics import summarize_image_embeddings
from app.analytics.registry import ANALYTICS_REGISTRY
import app.analytics.register  # ensures registry is populated

from ..llm import build_medical_prompt, generate_text
from app.models_imaging import ImagingAnalyticsEngine
from PIL import Image
import cv2

router = APIRouter(prefix="/analytics", tags=["analytics"])

# --------------------------------------------------
# Utility helpers (SAFE)
# --------------------------------------------------

def detect_modalities(reports):
    modalities = set()
    for r in reports:
        if r.report_type:
            modalities.add(r.report_type)
    return modalities

def compute_lab_trends(reports):
    trends = defaultdict(list)
    for r in reports:
        raw = safe_dict(r.extracted_data)
        extracted = normalize_analytics_payload(raw)

        for k, v in extracted.items():
            if isinstance(v, (int, float)):
                trends[k].append(v)

    return dict(trends)

def compute_uncertainty(activation_percent, severity):
    """
    Compute confidence and uncertainty level
    based on GradCAM activation strength and severity.
    """

    if activation_percent is None:
        return 0.0, "High"

    # Normalize activation to 0–1 scale (assuming max realistic ~50%)
    activation_score = min(activation_percent / 50.0, 1.0)

    severity_weights = {
        "Minimal": 0.3,
        "Moderate": 0.6,
        "Extensive": 1.0
    }

    severity_score = severity_weights.get(severity, 0.5)

    confidence = (activation_score * 0.6) + (severity_score * 0.4)

    if confidence > 0.7:
        uncertainty = "Low"
    elif confidence > 0.4:
        uncertainty = "Moderate"
    else:
        uncertainty = "High"

    return round(confidence, 2), uncertainty


def compute_simple_risk(trends):
    risk = "low"

    hba1c_vals = safe_list(trends.get("hba1c"))
    if hba1c_vals:
        try:
            max_val = max(hba1c_vals)
            if max_val >= 8:
                risk = "high"
            elif max_val >= 6.5:
                risk = "medium"
        except Exception:
            pass

    return risk


def compute_risk_distribution(db: Session):
    """
    Population-level risk distribution across all patients
    """
    patients = db.query(models.Patient).all()
    dist = {"low": 0, "medium": 0, "high": 0}

    for p in patients:
        reports = (
            db.query(models.Report)
            .filter(models.Report.patient_id == p.patient_id)
            .all()
        )

        lab_trends = compute_lab_trends(reports)
        risk = compute_simple_risk(lab_trends)
        dist[risk] += 1

    return dist

def run_registry_analytics(modalities, reports):
    results = {}
    patient_data = {
        "reports": reports,
        "modalities": modalities,
    }

    for name, entry in ANALYTICS_REGISTRY.items():
        if any(req in modalities for req in entry["requires"]):
            results[name] = entry["func"](patient_data)

    return results

# --------------------------------------------------
# PATIENT ANALYTICS
# --------------------------------------------------
@router.get("/patient/{patient_id}")
def patient_analytics(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    if current_user.role == "patient" and current_user.patient_id != patient_id:
        raise HTTPException(status_code=403, detail="Access denied")

    reports = (
        db.query(models.Report)
        .filter(models.Report.patient_id == patient_id)
        .all()
    )

    if not reports:
        return {
            "patient_id": patient_id,
            "available_data": [],
            "lab_trends": {},
            "risk_level": "unknown",
            "total_reports": 0,
            "report_distribution": {},
            "message": "No reports uploaded yet",
        }

    modalities = detect_modalities(reports)
    lab_trends = compute_lab_trends(reports) if "lab" in modalities else {}
    adaptive_analytics = run_registry_analytics(modalities, reports)

    report_distribution = defaultdict(int)
    for r in reports:
        if r.report_type:
            report_distribution[r.report_type] += 1

    return {
        "patient_id": patient_id,
        "available_data": list(modalities),
        "lab_trends": lab_trends,
        "risk_level": compute_simple_risk(lab_trends),
        "total_reports": len(reports),
        "adaptive_analytics": adaptive_analytics,
        "report_distribution": dict(report_distribution),
        "message": "Analytics shown only for available data",
    }


# --------------------------------------------------
# DOCTOR ANALYTICS (PER PATIENT)
# --------------------------------------------------
@router.get("/doctor/{patient_id}")
def doctor_analytics_patient(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    # ---------------- AUTH ----------------
    if current_user.role not in ["doctor", "admin"]:
        raise HTTPException(status_code=403, detail="Doctor access required")

    reports = (
        db.query(models.Report)
        .filter(models.Report.patient_id == patient_id)
        .order_by(models.Report.created_at.asc())
        .all()
    )

    # ---------------- EMPTY STATE ----------------
    if not reports:
        return {
            "patient_id": patient_id,
            "total_reports": 0,
            "last_report": None,
            "health_score": 0,
            "risk_level": "Unknown",
            "report_distribution": {},
            "lab_aggregates": {},
            "clinical_observations": "No reports available for this patient.",
            "next_steps": "Upload diagnostic reports to enable analytics.",
        }

    # ---------------- BASIC STATS ----------------
    total_reports = len(reports)
    last_report = max(r.created_at for r in reports).date().isoformat()

    # ---------------- NUMERICAL REPORTS (FOR DELTA / % CHANGE) ----------------
    numerical_reports = []

    for r in reports:
        raw_extracted = safe_dict(r.extracted_data)
        extracted = normalize_analytics_payload(raw_extracted)

        numeric_fields = {
            k: v for k, v in extracted.items()
            if isinstance(v, (int, float))
            and k not in ["embedding_id"]
        }

        if numeric_fields:
            numeric_fields["date"] = r.created_at.date().isoformat()
            numerical_reports.append(numeric_fields)
    
    print("NUMERICAL REPORTS:", numerical_reports)



    # ---------------- REPORT DISTRIBUTION ----------------
    report_distribution = defaultdict(int)
    for r in reports:
        if r.report_type:
            report_distribution[r.report_type] += 1

    image_analytics = []

    for r in reports:
        if r.report_type == "image":

            imaging_data = None
            if r.extracted_data and isinstance(r.extracted_data, dict):
                imaging_data = r.extracted_data.get("imaging_analysis")

            activation = imaging_data.get("activation_area_percent") if imaging_data else None
            severity = imaging_data.get("severity") if imaging_data else None

            confidence_score, uncertainty_level = compute_uncertainty(activation, severity)

            image_analytics.append({
                "summary": r.parsed_text,
                "modality": r.extracted_data.get("modality"),
                "original_path": r.file_path,
                "visualization_path": imaging_data.get("visualization_path") if imaging_data else None,
                "activation_area_percent": activation,
                "severity": severity,
                "bounding_box": imaging_data.get("bounding_box") if imaging_data else None,
                "confidence_score": confidence_score,
                "uncertainty_level": uncertainty_level
            })

     # ---------------- IMAGING TEMPORAL TRENDS ----------------
    imaging_trend = None

    # Extract GradCAM metadata chronologically
    gradcam_series = []

    for r in reports:
        if r.report_type == "image" and r.extracted_data:
            imaging_data = r.extracted_data.get("imaging_analysis")
            if imaging_data and imaging_data.get("activation_area_percent") is not None:
                gradcam_series.append({
                    "date": r.created_at.date().isoformat(),
                    "activation": imaging_data.get("activation_area_percent"),
                    "severity": imaging_data.get("severity")
                })

    if len(gradcam_series) >= 2:
        first = gradcam_series[0]
        last = gradcam_series[-1]

        activation_change = last["activation"] - first["activation"]

        # Severity progression logic
        severity_scale = {"Minimal": 1, "Moderate": 2, "Extensive": 3}
        severity_progression = None

        if first["severity"] in severity_scale and last["severity"] in severity_scale:
            diff = severity_scale[last["severity"]] - severity_scale[first["severity"]]
            if diff > 0:
                severity_progression = "Worsening"
            elif diff < 0:
                severity_progression = "Improving"
            else:
                severity_progression = "Stable"

        imaging_trend = {
            "activation_change_percent": round(activation_change, 2),
            "severity_progression": severity_progression,
            "first_scan": first,
            "latest_scan": last
        }
        
        # ---------------- LLM-Based Imaging Trend Interpretation ----------------
        interpretation_prompt = f"""
        You are a radiology decision-support assistant.

        Prior Scan:
        - Date: {first["date"]}
        - Activation Area: {first["activation"]:.2f}%
        - Severity: {first["severity"]}

        Latest Scan:
        - Date: {last["date"]}
        - Activation Area: {last["activation"]:.2f}%
        - Severity: {last["severity"]}

        Quantitative Change:
        - Activation Difference: {activation_change:.2f}%

        Task:
        Provide a concise longitudinal imaging interpretation:
        - Describe progression, stability, or improvement
        - Mention regional consistency or shift
        - Maintain cautious radiology tone
        - Do NOT diagnose
        - Recommend clinical correlation if appropriate
        """

        imaging_trend_interpretation = generate_text(
            system_prompt="You are a professional radiology assistant.",
            user_prompt=interpretation_prompt,
            max_tokens=300,
            temperature=0.2
        )

        imaging_trend["interpretation"] = imaging_trend_interpretation

    # ---------------- CLINICAL NORMAL RANGES ----------------
    NORMAL_RANGES = {
        "hba1c": (0, 5.7),
        "glucose": (70, 140),
        "cholesterol": (0, 200),
        "bp": (0, 120),
    }

    # ---------------- LAB AGGREGATES (FROM numerical_reports) ----------------
    lab_aggregates = {}
    abnormal_markers = 0

    if numerical_reports:
        numeric_keys = [
            k for k in numerical_reports[0].keys()
            if k != "date"
        ]

        for key in numeric_keys:
            values = [
                r[key] for r in numerical_reports
                if isinstance(r.get(key), (int, float))
            ]

            if not values:
                continue

            avg_val = sum(values) / len(values)
            max_val = max(values)
            min_val = min(values)
            upper_limit = NORMAL_RANGES.get(key, (None, None))[1]
            is_abnormal = False
            if upper_limit is not None and max_val > upper_limit:
                is_abnormal = True
                abnormal_markers += 1


            lab_aggregates[key] = {
                "avg": round(avg_val, 2),
                "min": round(min_val, 2),
                "max": round(max_val, 2),
                "above_threshold": int(is_abnormal),
            }

    # ---------------- RISK & HEALTH SCORE (STABILIZED) ----------------
    PER_MARKER_PENALTY = 15   # instead of 25

    risk_score = abnormal_markers * PER_MARKER_PENALTY

    # Soft cap to avoid extreme collapse
    risk_score = min(risk_score, 75)

    if risk_score >= 50:
        risk_level = "High"
    elif risk_score >= 25:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    health_score = max(25, 100 - risk_score)


    # ---------------- INSIGHTS ----------------
    if abnormal_markers > 0:
        clinical_observations = (
            "Laboratory data shows abnormal trends that may require clinical attention."
        )
        next_steps = (
            "Recommend targeted follow-up tests and correlate findings with symptoms."
        )
    else:
        clinical_observations = (
            "Patient data appears clinically stable with no significant abnormalities."
        )
        next_steps = (
            "Continue routine monitoring as per standard clinical guidelines."
        )

    # ---------------- FINAL RESPONSE ----------------
    return {
    "patient_id": patient_id,
    "total_reports": total_reports,
    "last_report": last_report,

    # Flags (VERY IMPORTANT)
    "has_numerical_data": len(numerical_reports) > 0,
    "has_image_data": len(image_analytics) > 0,

    # Numerical
    "numerical_reports": numerical_reports,
    "lab_aggregates": lab_aggregates,

    # Image
    "image_analytics": image_analytics,
    "imaging_trend": imaging_trend,
    # Scores (temporary but honest)
    "health_score": health_score if numerical_reports else None,
    "risk_level": risk_level if numerical_reports else None,

    # Text
    "clinical_observations": clinical_observations,
    "next_steps": next_steps,
    }


# --------------------------------------------------
# DOCTOR ANALYTICS (POPULATION LEVEL)
# --------------------------------------------------
@router.get("/doctor")
def doctor_analytics_population(
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    if current_user.role not in ["doctor", "admin"]:
        raise HTTPException(status_code=403, detail="Doctor access required")

    risk_dist = compute_risk_distribution(db)

    return {
        "total_patients": db.query(models.Patient).count(),
        "reports_today": db.query(models.Report).count(),
        "risk_distribution": [
            {"name": "Low Risk", "value": risk_dist["low"]},
            {"name": "Medium Risk", "value": risk_dist["medium"]},
            {"name": "High Risk", "value": risk_dist["high"]},
        ],
    }

@router.post("/image")
def analyze_medical_image(image_path: str):
    embedding = extract_medclip_embedding(image_path)
    stats = summarize_image_embeddings([embedding])

    return {
        "modality": "medical_image",
        "model": "MedCLIP",
        "analytics": stats
    }

UPLOAD_DIR = "uploads/medical_images"
os.makedirs(UPLOAD_DIR, exist_ok=True)
@router.post("/image/upload")
async def upload_medical_image(
    patient_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    filename = f"{uuid.uuid4()}_{file.filename}"
    filepath = os.path.join(UPLOAD_DIR, filename)

    # 1️⃣ Save image to disk
    with open(filepath, "wb") as f:
        f.write(await file.read())

    # 🔥 NEW: Run Multimodal Imaging Pipeline
    pil_image = Image.open(filepath).convert("RGB")

    imaging_engine = ImagingAnalyticsEngine.get_instance()
    analysis_result = imaging_engine.run_pipeline(pil_image)

    visualized_image = analysis_result["visualization"]
    activation_area_percent = analysis_result["activation_area_percent"]
    severity_label = analysis_result["severity"]
    bounding_box = analysis_result["bounding_box"]
    modality_detected = analysis_result["modality"]

    # Save processed visualization
    processed_filename = f"{uuid.uuid4()}_processed.jpg"
    processed_path = os.path.join(UPLOAD_DIR, processed_filename)

    cv2.imwrite(processed_path, visualized_image)


    # 2️⃣ Extract MedCLIP embedding
    embedding = extract_medclip_embedding(filepath)

    # 3️⃣ STORE embedding in DB
    db_embedding = ImageEmbedding(
        patient_id=patient_id,
        image_path=filepath,
        embedding=embedding.tolist(),
        modality="medical_image"
    )
    db.add(db_embedding)
    db.commit()
    db.refresh(db_embedding)

    # 4️⃣ Semantic analysis (MedCLIP findings)
    findings = analyze_medical_image_semantically(filepath)

    # 5️⃣ Generate LLM summary
    system_prompt = (
        "You are a medical imaging assistant. "
        "Summarize the findings clearly and cautiously. "
        "Do not provide a diagnosis. Suggest clinical correlation."
    )

    user_prompt = f"""
        Imaging Semantic Findings:
        {build_medical_prompt(findings)}

        Imaging Quantitative Analysis:
        - Activation Area: {activation_area_percent:.2f}%
        - Severity Classification: {severity_label}

        Task:
        Provide a structured radiology-style explanation including:
        1. Image modality (if identifiable)
        2. Noted abnormal patterns
        3. Interpretation of GradCAM activation extent
        4. Clinical correlation recommendation

        Do NOT diagnose.
        Do NOT prescribe treatment.
        Maintain professional radiology tone.
        """

    summary = generate_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt
    )

    # 6️⃣ Store as Report
    from .. import models

    image_report = models.Report(
        patient_id=patient_id,
        uploaded_by=current_user.id,
        uploader_role=current_user.role,
        file_path=filepath,
        report_type="image",
        source_label="medclip",
        extracted_data={
            "findings": findings,
            "embedding_id": db_embedding.id,
            "modality": modality_detected,
            "imaging_analysis": {
                "activation_area_percent": activation_area_percent,
                "severity": severity_label,
                "bounding_box": bounding_box,
                "visualization_path": processed_path
            }
        },
        parsed_text=summary
    )

    db.add(image_report)
    db.commit()
    db.refresh(image_report)

    # 7️⃣ Return response
    return {
        "status": "stored",
        "image_id": db_embedding.id,
        "report_id": image_report.id,
        "original_image": filepath,
        "processed_image": processed_path,
        "detected_modality": modality_detected,
        "activation_area_percent": activation_area_percent,
        "severity": severity_label
    }


@router.post("/image/chat")
async def chat_with_medical_image(
    image_id: int,
    db: Session = Depends(get_db),
):
    image = db.query(ImageEmbedding).filter(ImageEmbedding.id == image_id).first()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")

    # 1️⃣ MedCLIP → findings
    findings = analyze_medical_image_semantically(image.image_path)

    # 2️⃣ Build medical prompt (YOU ALREADY HAVE THIS)
    system_prompt = build_medical_prompt(findings)

    # 3️⃣ Ask Ollama for summary
    response = generate_text(
        system_prompt=system_prompt,
        user_prompt="Generate the clinical explanation and summary."
    )

    return {
        "image_id": image_id,
        "findings": findings,
        "summary": response
    }

@router.get("/images/patient/{patient_id}")
def get_images_for_patient(
    patient_id: str,
    db: Session = Depends(get_db),
):
    images = (
        db.query(ImageEmbedding)
        .filter(ImageEmbedding.patient_id == patient_id)
        .order_by(ImageEmbedding.created_at.desc())
        .all()
    )

    return [
        {
            "image_id": img.id,
            "image_path": img.image_path,
            "created_at": img.created_at,
        }
        for img in images
    ]

# @router.get("/image/heatmap/{image_id}")
# def generate_image_heatmap(
#     image_id: int,
#     db: Session = Depends(get_db),
# ):
#     image = db.query(ImageEmbedding).filter(ImageEmbedding.id == image_id).first()
#     if not image:
#         raise HTTPException(status_code=404, detail="Image not found")

#     # ---- Generate Grad-CAM / attention heatmap ----
#     from app.utils_image import generate_attention_heatmap

#     heatmap_path = generate_attention_heatmap(image.image_path)

#     return {
#         "image_id": image_id,
#         "heatmap_path": heatmap_path,
#     }
