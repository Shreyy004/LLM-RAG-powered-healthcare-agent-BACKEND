import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from app.models_medclip import MedCLIPModel
from PIL import Image

# CHANGE THIS to an actual image path from your storage
IMAGE_PATH = r"C:\Users\cb.en.u4cse22522\Downloads\pneumonia.jpeg"

TEXT_DESCRIPTIONS = [
    "Chest X-ray showing lung opacity",
    "Brain MRI scan",
    "Abdominal ultrasound image"
]

def compute_similarity(image_path, texts):
    model = MedCLIPModel.get_instance()

    image = Image.open(image_path).convert("RGB")
    image_embedding = model.encode_image(image)

    text_embeddings = []

    for t in texts:
        emb = model.encode_text(t)
        text_embeddings.append(emb)

    text_embeddings = np.vstack(text_embeddings)

    similarities = cosine_similarity(
        image_embedding.reshape(1, -1),
        text_embeddings
    )[0]

    return similarities

if __name__ == "__main__":

    print("\nImage text alignment test: \n")

    similarities = compute_similarity(IMAGE_PATH, TEXT_DESCRIPTIONS)

    for desc, score in zip(TEXT_DESCRIPTIONS, similarities):
        print(f"{desc}: {round(score, 4)}")

    print("\nHighest Similarity:",
          TEXT_DESCRIPTIONS[np.argmax(similarities)])
    

# Chest X-ray showing lung opacity: 0.39579999446868896
# Brain MRI scan: 0.2240999937057495
# Abdominal ultrasound image: 0.2079000025987625

# Highest Similarity: Chest X-ray showing lung opacity