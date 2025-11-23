import math
from pathlib import Path
from typing import Any, Counter, Dict, List
import pickle

from lib.keyword_search.config import BM25_B, BM25_K1, DOC_LENGTH_CACHE_PATH, DOCMAP_CACHE_PATH, INDEX_CACHE_PATH, TF_CACHE_PATH
from lib.keyword_search.model import Movie
from lib.keyword_search.process_text import clean_text


class InvertedIndex:
    def __init__(
        self,
    ) -> None:
        self.index: Dict[str, List[int]] = load_pickle(INDEX_CACHE_PATH)
        self.docmap: Dict[int, Movie] = load_pickle(DOCMAP_CACHE_PATH)
        self.term_frequencies: Dict[int, Counter] = load_pickle(TF_CACHE_PATH)
        self.doc_lengths: Dict[int, int] = load_pickle(DOC_LENGTH_CACHE_PATH)

    def __add_document(self, doc_id: int, text: str):
        tokens = clean_text(text)
        for token in tokens:
            if doc_id not in self.term_frequencies:
                self.term_frequencies[doc_id] = Counter()
            self.term_frequencies[doc_id][token] += 1

            if doc_id not in self.index.get(token, []):
                self.index.setdefault(token, [])
                self.index[token].append(doc_id)

        self.doc_lengths[doc_id] = len(tokens)

    def __get_avg_doc_length(self) -> float:
        total_doc = len(self.doc_lengths)
        if total_doc == 0:
            return 0

        total_length = 0
        for length in self.doc_lengths.values():
            total_length += length

        return total_length/total_doc


    def get_documents(self, term: str) -> List[int]:
        return sorted(self.index[term.lower()])

    def get_tf(self, doc_id: int, term: str) -> int:
        tokens = clean_text(term)
        if len(tokens) > 1:
            raise Exception("Invalid term")

        token = tokens[0]
        if doc_id not in self.term_frequencies:
            self.term_frequencies[doc_id] = Counter()

        if token not in self.term_frequencies[doc_id]:
            return 0

        return self.term_frequencies[doc_id][token]

    def get_idf(self, term: str) -> float:
        tokens = clean_text(term)
        if len(tokens) != 1:
            raise ValueError("term must be a single token")

        token = tokens[0]
        doc_count = len(self.docmap)
        term_doc_count = len(self.index[token])
        return math.log((doc_count + 1) / (term_doc_count + 1))

    def get_tfidf(self, doc_id: int, term: str) -> float:
        return self.get_tf(doc_id, term) * self.get_idf(term)


    def get_bm25_tf(self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
        length_norm = 1 - b + b * (self.doc_lengths[doc_id]/self.__get_avg_doc_length())
        tf = self.get_tf(doc_id, term)
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def get_bm25_idf(self, term: str) -> float:
        tokens = clean_text(term)
        if len(tokens) != 1:
            raise ValueError("term must be a single token")

        token = tokens[0]
        doc_count = len(self.docmap)
        term_doc_count = len(self.index[token])

        return math.log( (doc_count - term_doc_count + 0.5) / (term_doc_count + 0.5) + 1)

    def get_bm25(self, doc_id: int, term: str):
        return self.get_bm25_idf(term) * self.get_bm25_tf(doc_id, term)

    def bm25_search(self, query: str, limit: int) -> Dict[int, float]:
        tokens = clean_text(query)
        scoring_docs = {}
        for token in tokens:
            docs = self.index.get(token, [])
            for doc in docs:
                scoring_docs.setdefault(doc,0)
                scoring_docs[doc] += self.get_bm25(doc, token)

        sorted_scoring_docs = sorted(scoring_docs.items(),
                                          key=lambda x: x[1],
                                          reverse=True)

        return dict(sorted_scoring_docs[:limit])

    def build(self, movies: List[Movie]) -> None:
        for movie in movies:
            self.__add_document(movie.id, f"{movie.title} {movie.description}")
            self.docmap[movie.id] = movie

    def save(self) -> None:
        save_pickle(self.index, INDEX_CACHE_PATH)
        save_pickle(self.term_frequencies, TF_CACHE_PATH)
        save_pickle(self.docmap, DOCMAP_CACHE_PATH)
        save_pickle(self.doc_lengths, DOC_LENGTH_CACHE_PATH)

    def load(self) -> None:
        self.index = load_pickle(INDEX_CACHE_PATH)
        self.term_frequencies = load_pickle(TF_CACHE_PATH)
        self. docmap = load_pickle(DOCMAP_CACHE_PATH)
        self.doc_lengths = load_pickle(DOC_LENGTH_CACHE_PATH)


def save_pickle(obj: Any, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(path: Path) -> Dict:
    if not path.exists():
        return {}

    with open(path, "rb") as f:
        return pickle.load(f)
