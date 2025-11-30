from pathlib import Path
from typing import List

from PIL import Image
from sentence_transformers import SentenceTransformer

from lib.models.movie import MOVIE_PATH, Document, load_documents
from lib.semantic_search.utils import cosine_similarity


class MultimodalSearch:
    def __init__(self, documents: List[Document], model_name="clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        self.texts = [f"{doc.title}: {doc.description}" for doc in self.documents]
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True)

    def embed_image(self, img_path: Path):
        embedding = self.model.encode(Image.open(img_path))
        return embedding

    def search_with_image(self, img_path: Path):
        embedding = self.embed_image(img_path)
        results = []
        for idx, t in enumerate(self.text_embeddings):
            cosine_score = cosine_similarity(embedding, t)
            doc = self.documents[idx]
            results.append(
                {
                    "id": doc.id,
                    "title": doc.title,
                    "description": doc.description,
                    "score": cosine_score,
                }
            )

        return sorted(results, key=lambda x: x["score"], reverse=True)[:5]


def verify_image_embedding(img_path: Path):
    ms = MultimodalSearch()
    embedding = ms.embed_image(img_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")


def search_image(img_path: Path):
    docs = load_documents(MOVIE_PATH)
    ms = MultimodalSearch(docs)
    return ms.search_with_image(img_path)
