import json
import re
from functools import reduce
from typing import Dict, List, Optional, Tuple, TypeAlias

import numpy as np
from sentence_transformers import SentenceTransformer
from typing_extensions import Doc

from lib.models.movie import MOVIE_PATH, Document, load_documents
from lib.semantic_search.config import (
    CHUNK_EMBEDDING_CACHE_PATH,
    CHUNK_METADATA_CACHE_PATH,
    EMBEDDING_CACHE_PATH,
    LLM_MODEL,
)
from lib.semantic_search.utils import cosine_similarity

Embedding: TypeAlias = List[float]


class SemanticSearch:
    def __init__(
        self,
        model: SentenceTransformer = SentenceTransformer(LLM_MODEL),
    ) -> None:
        self.model = model
        self.embeddings = None
        self.documents: List[Document] | None = None
        self.document_map: Dict[int, Document] = {}

    def generate_embedding(self, text: str) -> Embedding:
        if text.strip(" ") == "":
            raise ValueError("text must not be whitespaces only")

        embedding = self.model.encode([text])
        return embedding[0]

    def build_embeddings(self, documents: List[Document]) -> np.ndarray:
        self.documents = documents
        str_docs = []
        for doc in documents:
            self.document_map[doc.id] = doc
            str_doc = f"{doc.title}: {doc.description}"
            str_docs.append(str_doc)

        embeddings = self.model.encode(str_docs, show_progress_bar=True)
        self.embeddings = embeddings
        with open(EMBEDDING_CACHE_PATH, "wb") as f:
            np.save(f, embeddings)

        return self.embeddings

    def load_or_create_embeddings(self, documents: List[Document]):
        self.documents = documents
        for doc in documents:
            self.document_map[doc.id] = doc

        if EMBEDDING_CACHE_PATH.exists():
            self.embeddings = np.load(EMBEDDING_CACHE_PATH)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        else:
            return self.build_embeddings(documents)

    def search(self, query: str, limit: int) -> Dict:
        if not self.embeddings.any():
            raise ValueError(
                "No embeddings loaded. Call `load_or_create_embeddings` first."
            )

        if not self.documents:
            raise ValueError("No documents to work with")

        similarity: List[Tuple] = []
        query_embedding = self.generate_embedding(query)
        for idx, embedding in enumerate(self.embeddings):
            similarity_score = cosine_similarity(query_embedding, embedding)
            similarity.append(tuple([self.documents[idx].id, similarity_score]))

        return dict(sorted(similarity, key=lambda t: t[1], reverse=True)[:limit])


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(
        self, model: SentenceTransformer = SentenceTransformer(LLM_MODEL)
    ) -> None:
        super().__init__(model)
        self.chunk_embeddings = None
        self.chunk_metadata = None
        self._documents: List[Document] | None = None
        self._doc_map: Dict[int, Document] | None = None

    @property
    def doc_map(self) -> Dict[int, Document]:
        if self._doc_map is None:
            self._doc_map = {}
        return self.doc_map

    @doc_map.setter
    def doc_map(self, document: Document) -> None:
        self.doc_map[document.id] = document

    @property
    def documents(self) -> List[Document]:
        if self._documents is None:
            self._documents = []
        return self._documents

    @documents.setter
    def documents(self, value: List[Document]) -> None:
        self._documents = value

    def build_chunk_embeddings(self, documents: List[Document]):
        self.documents.extend(documents)
        all_chunks: List[str] = []
        chunk_metadata: List[Dict] = []

        for doc_idx, document in enumerate(documents):
            if document.description.strip(" ") == "":
                continue
            self.doc_map = document
            chunks = semantic_chunk(document.description, max_chunk_size=4, overlap=1)
            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                chunk_metadata.append({tuple([doc_idx, chunk_idx, len(chunks)]): None})

        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = chunk_metadata
        with open(CHUNK_EMBEDDING_CACHE_PATH, "wb") as f:
            np.save(f, self.chunk_embeddings)

        with open(CHUNK_METADATA_CACHE_PATH, "w") as f:
            json.dump(
                {"chunks": chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2
            )
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: List[Document]):
        self.documents = documents
        for doc in documents:
            self.document_map[doc.id] = doc

        if CHUNK_EMBEDDING_CACHE_PATH.exists() and CHUNK_METADATA_CACHE_PATH.exists():
            self.chunk_embeddings = np.load(CHUNK_EMBEDDING_CACHE_PATH)
            with open(CHUNK_METADATA_CACHE_PATH, "r") as f:
                self.chunk_metadata = json.load(f)

            return self.chunk_embeddings
        else:
            return self.build_chunk_embeddings(documents)


def verify_model() -> None:
    semantic_model = SemanticSearch()
    print(f"Model loaded: {semantic_model.model}")
    print(f"Max sequence length: {semantic_model.model.max_seq_length}")


def embed_text(text: str) -> None:
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def verify_embeddings():
    ss = SemanticSearch()
    documents = load_documents(MOVIE_PATH)
    embeddings = ss.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )


def embed_query_text(query: str):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")


def search_semantic(query: str, limit: int):
    ss = SemanticSearch()
    movies = load_documents(MOVIE_PATH)
    ss.load_or_create_embeddings(movies)
    results = ss.search(query, limit)
    for idx, (doc_id, score) in enumerate(results.items(), start=1):
        print(f"{idx}. {ss.document_map[doc_id].title} (score: {score})")
        print(f"{ss.document_map[doc_id].description[:100]}")


def chunk(text: str, chunk_size: int, overlap: int) -> List[str]:
    tokens = text.split(" ")
    chunks = []
    pos = 0
    while pos < len(tokens) - overlap:
        if pos + chunk_size <= len(tokens):
            chunk = tokens[pos : pos + chunk_size]
        else:
            chunk = tokens[pos:]

        str_chunk = reduce(lambda x, y: x + " " + y, chunk)
        chunks.append(str_chunk)
        pos += chunk_size - overlap

    return chunks


def semantic_chunk(text: str, max_chunk_size: int, overlap: int):
    sentence_end_signal = r"(?<=[.!?])\s+"
    sentences = re.split(sentence_end_signal, text)
    chunks = []
    pos = 0
    while pos < len(sentences) - overlap:
        if pos + max_chunk_size < len(sentences):
            chunk = sentences[pos : pos + max_chunk_size]
        else:
            chunk = sentences[pos:]
        str_chunk = reduce(lambda x, y: x + " " + y, chunk)
        chunks.append(str_chunk)

        pos += max_chunk_size - overlap

    return chunks
