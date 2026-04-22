import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

from pytorch_grad_cam import GradCAMPlusPlus


class GradCAMModel:
    _instance = None

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # pretrained DenseNet121
        self.model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        self.model.eval()
        self.model.to(self.device)

        # 🔹 Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # 🔹 Target layer for GradCAM++
        self.target_layers = [self.model.features[-1]]

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = GradCAMModel()
        return cls._instance

    def preprocess(self, image: Image.Image):
        return self.transform(image).unsqueeze(0).to(self.device)

    def generate_cam(self, image: Image.Image):
        """
        Clinical-style GradCAM visualization:
        - No rainbow heatmap
        - Clean contour overlay
        - Proper scaling to original image
        """

        image_tensor = self.preprocess(image)

        cam = GradCAMPlusPlus(
            model=self.model,
            target_layers=self.target_layers
        )

        grayscale_cam = cam(input_tensor=image_tensor)[0]

        # Original image
        original = np.array(image)
        h_original, w_original = original.shape[:2]

        # Resize CAM mask to original size
        cam_resized = cv2.resize(grayscale_cam, (w_original, h_original))

        # Threshold mask
        threshold = 0.5
        mask = cam_resized > threshold

        activation_area_percent = float(mask.sum()) / float(mask.size) * 100

        mask_uint8 = (mask.astype(np.uint8) * 255)

        contours, _ = cv2.findContours(
            mask_uint8,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        output_image = original.copy()
        bounding_box = None

        if contours:
            largest_contour = max(contours, key=cv2.contourArea)

            if cv2.contourArea(largest_contour) > 500:
                x, y, w, h = cv2.boundingRect(largest_contour)
                bounding_box = (int(x), int(y), int(w), int(h))

                # ---- Subtle semi-transparent fill ----
                overlay = output_image.copy()
                cv2.drawContours(
                    overlay,
                    [largest_contour],
                    -1,
                    (0, 255, 0),
                    -1
                )

                alpha = 0.15  # subtle clinical transparency
                output_image = cv2.addWeighted(
                    overlay,
                    alpha,
                    output_image,
                    1 - alpha,
                    0
                )

                # ---- Clean contour border ----
                cv2.drawContours(
                    output_image,
                    [largest_contour],
                    -1,
                    (0, 255, 0),
                    2
                )

                # ---- Label ----
                label = "Model Attention"
                (tw, th), _ = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    2
                )

                cv2.rectangle(
                    output_image,
                    (x, y - 30),
                    (x + tw + 10, y),
                    (0, 255, 0),
                    -1
                )

                cv2.putText(
                    output_image,
                    label,
                    (x + 5, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 0),
                    2
                )

        return output_image, activation_area_percent, bounding_box


    def categorize_activation(self, activation_percent: float) -> str:
        """
        Categorize GradCAM activation into clinical-style severity levels.
        """
        if activation_percent < 15:
            return "Focal"
        elif activation_percent < 35:
            return "Regional"
        else:
            return "Diffuse"
        
    def approximate_region(self, bounding_box, image_shape):
        """
        Rough anatomical region approximation for chest-style images.
        """
        if not bounding_box:
            return "Unknown"

        x1, y1, x2, y2 = bounding_box
        h, w = image_shape[:2]

        center_y = (y1 + y2) / 2
        center_x = (x1 + x2) / 2

        vertical = "Upper" if center_y < h / 2 else "Lower"
        horizontal = "Left" if center_x < w / 2 else "Right"

        return f"{vertical} {horizontal} Zone"

