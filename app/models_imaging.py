import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image

from app.utils_image import extract_medclip_embedding
from app.utils_image import extract_medclip_text_embedding
import torch.nn.functional as F

class ImagingAnalyticsEngine:
    _instance = None

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Pretrained model for X-ray explainability
        self.model = models.densenet121(
            weights=models.DenseNet121_Weights.IMAGENET1K_V1
        )
        self.model.eval()
        self.model.to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.target_layers = [self.model.features[-1]]

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = ImagingAnalyticsEngine()
        return cls._instance

    # ---------------------------------------------------------
    # AUTO MODALITY DETECTION (Simple Heuristic)
    # ---------------------------------------------------------
    def detect_modality(self, image):
        """
        Detect imaging modality using BiomedCLIP semantic similarity.
        Accepts PIL.Image (NOT file path).
        """

        # 🔹 Get image embedding (works with PIL)
        image_embedding = extract_medclip_embedding(image)

        candidates = {
            "MRI": "Brain MRI scan",
            "X-RAY": "Chest X-ray radiograph",
            "CT": "Computed Tomography CT scan"
        }

        similarities = {}

        image_tensor = torch.tensor(image_embedding)

        for modality, text_prompt in candidates.items():
            text_embedding = extract_medclip_text_embedding(text_prompt)
            text_tensor = torch.tensor(text_embedding)

            sim = F.cosine_similarity(image_tensor, text_tensor)
            similarities[modality] = sim.item()

        detected_modality = max(similarities, key=similarities.get)

        return detected_modality
    
    # ---------------------------------------------------------
    # MRI → Lesion Segmentation
    # ---------------------------------------------------------
    def analyze_mri(self, image: Image.Image):
        original = np.array(image)
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

        # Adaptive threshold for lesion segmentation
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        _, thresh = cv2.threshold(
            blurred, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        kernel = np.ones((5, 5), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            cleaned,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        overlay = original.copy()
        activation_area_percent = 0
        bounding_box = None

        if contours:
            largest = max(contours, key=cv2.contourArea)

            if cv2.contourArea(largest) > 500:
                x, y, w, h = cv2.boundingRect(largest)
                bounding_box = (x, y, w, h)

                cv2.drawContours(overlay, [largest], -1, (0, 0, 255), 3)

                mask_area = cv2.contourArea(largest)
                total_area = gray.shape[0] * gray.shape[1]
                activation_area_percent = (mask_area / total_area) * 100

        return overlay, activation_area_percent, bounding_box

    # ---------------------------------------------------------
    # X-RAY → GradCAM Explainability
    # ---------------------------------------------------------
    def analyze_xray(self, image: Image.Image):
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        cam = GradCAMPlusPlus(
            model=self.model,
            target_layers=self.target_layers
        )

        grayscale_cam = cam(input_tensor=image_tensor)[0]

        original = np.array(image)
        resized = cv2.resize(original, (224, 224))

        heatmap = show_cam_on_image(
            resized.astype(np.float32) / 255.0,
            grayscale_cam,
            use_rgb=True
        )

        heatmap = cv2.resize(
            heatmap,
            (original.shape[1], original.shape[0])
        )

        threshold = 0.5
        mask = grayscale_cam > threshold
        activation_area_percent = (
            mask.sum() / mask.size
        ) * 100

        return heatmap, activation_area_percent, None

    # ---------------------------------------------------------
    # CT → Density-Based Abnormality Detection
    # ---------------------------------------------------------
    def analyze_ct(self, image: Image.Image):
        original = np.array(image)
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

        # Windowing simulation
        low_thresh = 50
        high_thresh = 200

        mask = cv2.inRange(gray, low_thresh, high_thresh)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        overlay = original.copy()
        activation_area_percent = 0
        bounding_box = None

        if contours:
            largest = max(contours, key=cv2.contourArea)

            if cv2.contourArea(largest) > 500:
                x, y, w, h = cv2.boundingRect(largest)
                bounding_box = (x, y, w, h)

                cv2.drawContours(overlay, [largest], -1, (255, 0, 0), 3)

                mask_area = cv2.contourArea(largest)
                total_area = gray.shape[0] * gray.shape[1]
                activation_area_percent = (mask_area / total_area) * 100

        return overlay, activation_area_percent, bounding_box

    # ---------------------------------------------------------
    # MAIN PIPELINE
    # ---------------------------------------------------------
    def run_pipeline(self, image: Image.Image):
        """
        Main imaging pipeline.
        Expects a PIL Image.
        """

        modality = self.detect_modality(image)

        if modality == "MRI":
            result_img, activation, bbox = self.analyze_mri(image)
        elif modality == "CT":
            result_img, activation, bbox = self.analyze_ct(image)
        else:
            result_img, activation, bbox = self.analyze_xray(image)

        severity = self.categorize_activation(activation)

        return {
            "modality": modality,
            "visualization": result_img,
            "activation_area_percent": float(activation),
            "severity": severity,
            "bounding_box": bbox,
        }

    # ---------------------------------------------------------
    # SEVERITY LOGIC
    # ---------------------------------------------------------
    def categorize_activation(self, activation_percent: float):
        if activation_percent < 10:
            return "Minimal"
        elif activation_percent < 30:
            return "Moderate"
        else:
            return "Extensive"
