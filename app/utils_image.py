import torch
from PIL import Image
from torchvision import transforms
from sentence_transformers import SentenceTransformer
from .models_medclip import MedCLIPModel
import numpy as np
import cv2
import os
from .medical_findings import MEDICAL_FINDINGS
from sklearn.metrics.pairwise import cosine_similarity

_clip_model = SentenceTransformer("clip-ViT-B-32")

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
def generate_attention_heatmap(image_path: str) -> str:
    """
    Generates a pseudo Grad-CAM / attention heatmap overlay
    for medical images (MedCLIP-style visualization).
    """

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not load image")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Simulated attention map (safe + explainable) ---
    heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    # ---- Save heatmap ----
    base, ext = os.path.splitext(image_path)
    heatmap_path = f"{base}_heatmap{ext}"

    cv2.imwrite(heatmap_path, overlay)

    return heatmap_path.replace("\\", "/")

def extract_image_embedding(image_path: str):
    img = Image.open(image_path).convert("RGB")
    return _clip_model.encode([img], convert_to_numpy=True)[0].astype("float32")


def generate_image_caption(image_path: str) -> str:
    img = Image.open(image_path).convert("RGB")
    emb = _clip_model.encode([img], convert_to_numpy=True)

    return "Medical image uploaded (X-ray, scan, chart, or document). Extracted visual features available."

def extract_medclip_embedding(image):
    """
    Accepts either PIL.Image or image path.
    """

    if isinstance(image, str):
        image = Image.open(image).convert("RGB")

    medclip = MedCLIPModel.get_instance()
    embedding = medclip.encode_image(image)
    return embedding

def extract_medclip_text_embedding(text: str):
    medclip = MedCLIPModel.get_instance()
    embedding = medclip.encode_text(text)
    return embedding

def analyze_medical_image_semantically(image_path: str, top_k: int = 3):
    medclip = MedCLIPModel.get_instance()

    image = Image.open(image_path).convert("RGB")
    image_emb = medclip.encode_image(image)[0]  # (512,)

    text_embs = []
    for label in MEDICAL_FINDINGS:
        emb = medclip.encode_text(label)[0]
        text_embs.append(emb)

    text_embs = np.array(text_embs)

    sims = cosine_similarity([image_emb], text_embs)[0]
    top_idx = sims.argsort()[-top_k:][::-1]

    return [
        {
            "label": MEDICAL_FINDINGS[i],
            "confidence": float(sims[i])
        }
        for i in top_idx
    ]
