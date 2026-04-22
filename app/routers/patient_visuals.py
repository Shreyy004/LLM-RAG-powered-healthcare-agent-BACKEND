from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from collections import defaultdict
import json

from ..deps import get_db
from ..models import Report
from ..routers.auth import get_current_user
from ..llm import generate_text

router = APIRouter(
    prefix="/patient",
    tags=["patient-visuals"]
)

SYSTEM_PROMPT = """
You are a medical data extraction assistant.

Extract ALL numerical medical values mentioned in the text.

Rules:
- Extract approximate, comparative, and historical values
- Extract multiple values if present
- Ignore dates inside text
- Return STRICT JSON only
- No explanations

Each item must have:
- metric (string)
- value (number)

Example:
[
  {"metric": "HbA1c", "value": 6.9},
  {"metric": "Glucose", "value": 135}
]
"""

@router.get("/visual-summary/{patient_id}")
def get_patient_visual_summary(
    patient_id: str,
    db: Session = Depends(get_db),
    user=Depends(get_current_user)
):
    # 🔐 Access control
    if user.role == "patient" and user.patient_id != patient_id:
        raise HTTPException(status_code=403, detail="Access denied")

    reports = (
        db.query(Report)
        .filter(Report.patient_id == patient_id)
        .order_by(Report.created_at.asc())
        .all()
    )

    # ✅ GROUPED BY METRIC
    numeric_series = defaultdict(list)

    for report in reports:
        if not report.parsed_text:
            continue

        user_prompt = f"""
Text:
\"\"\"
{report.parsed_text}
\"\"\"

Return ALL numeric medical values.
"""

        llm_response = generate_text(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=400
        )

        print("LLM RAW OUTPUT:", llm_response)

        try:
            extracted = json.loads(llm_response)
        except Exception:
            continue

        for item in extracted:
            metric = item.get("metric")
            value = item.get("value")

            if metric is None or value is None:
                continue

            metric_key = metric.lower().strip()

            numeric_series[metric_key].append({
                "date": report.created_at.strftime("%Y-%m-%d"),
                "value": float(value)
            })

    # 🖼️ LATEST IMAGE (no LLM)
    latest_image = (
        db.query(Report)
        .filter(
            Report.patient_id == patient_id,
            Report.report_type == "image"
        )
        .order_by(Report.created_at.desc())
        .first()
    )

    image_data = None
    if latest_image:
        image_data = {
            "image_url": latest_image.file_path,
            "gradcam_url": None
        }

    return {
        "numeric_series": numeric_series,
        "latest_image": image_data
    }
