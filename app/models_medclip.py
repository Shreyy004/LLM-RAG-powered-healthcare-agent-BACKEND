import torch
import open_clip
from PIL import Image


class MedCLIPModel:
    _instance = None

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # ✅ open-clip-torch 3.x returns (model, preprocess)
        model, preprocess = open_clip.create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )

        self.model = model.to(self.device)
        self.model.eval()
        self.preprocess = preprocess

        self.tokenizer = open_clip.get_tokenizer(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = MedCLIPModel()
        return cls._instance

    def encode_image(self, image: Image.Image):
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model.encode_image(image_tensor)
            features = features / features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy()

    def encode_text(self, text: str):
        tokens = self.tokenizer([text]).to(self.device)

        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy()
