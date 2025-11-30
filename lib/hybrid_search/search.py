from typing import Dict, List

from lib.keyword_search.inverted_index import InvertedIndex
from lib.models.movie import MOVIE_PATH, Document, load_documents
from lib.semantic_search.search import ChunkedSemanticSearch
from lib.utils import normalize


class HybridSearch:
    def __init__(self, documents: List[Document]):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not self.idx.index_path.is_file():
            self.idx.build(self.documents)
            self.idx.save()

    def _bm25_search(self, query, limit):
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query, alpha, limit=5):
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        bm25_scores = list(bm25_results.values())
        semantic_scores = [r["score"] for r in semantic_results]

        norm_bm25 = normalize(bm25_scores) if bm25_scores else []
        norm_semantic = normalize(semantic_scores) if semantic_scores else []

        bm25_normalized = dict(zip(bm25_results.keys(), norm_bm25))
        semantic_normalized = dict(
            zip([r["id"] for r in semantic_results], norm_semantic)
        )

        all_doc_ids = set(bm25_normalized.keys()) | set(semantic_normalized.keys())

        hybrid_scores = {}
        for doc_id in all_doc_ids:
            bm25_score = bm25_normalized.get(doc_id, 0.0)
            semantic_score = semantic_normalized.get(doc_id, 0.0)
            hybrid_scores[doc_id] = {
                "doc": self.semantic_search.doc_map[doc_id],
                "bm25_score": bm25_score,
                "semantic_score": semantic_score,
                "hybrid_score": hybrid_score(bm25_score, semantic_score, alpha),
            }

        # Sort and return top-k
        sorted_results = sorted(
            hybrid_scores.items(), key=lambda x: x[1]["hybrid_score"], reverse=True
        )[:limit]

        return dict(sorted_results)


def hybrid_score(bm25_score, semantic_score, alpha):
    return alpha * bm25_score + (1 - alpha) * semantic_score


def hybrid_search(query: str, alpha: float, limit: int):
    docs = load_documents(MOVIE_PATH)
    hybrid = HybridSearch(docs)
    hybrid.semantic_search.load_or_create_embeddings(docs)
    results = hybrid.weighted_search(query, alpha, limit)
    return results


def rrf_search(query: str, k: int, limit: int) -> Dict[int, Dict]:
    docs = load_documents(MOVIE_PATH)
    hybrid = HybridSearch(docs)
    hybrid.semantic_search.load_or_create_embeddings(docs)
    bm25_results = hybrid._bm25_search(query, 500 * limit).keys()
    semantic = hybrid.semantic_search.search_chunks(query, 500 * limit)
    semantic_results = [r["id"] for r in semantic]

    bm25_rank = {doc_id: rank + 1 for rank, doc_id in enumerate(bm25_results)}
    semantic_rank = {doc_id: rank + 1 for rank, doc_id in enumerate(semantic_results)}

    all_doc_ids = set(bm25_results) | set(semantic_results)
    doc_rrf_map = {}
    for doc_id in all_doc_ids:
        score = 0.0
        doc_rrf_map[doc_id] = {}
        doc_rrf_map[doc_id]["doc"] = hybrid.semantic_search.doc_map[doc_id]
        if doc_id in bm25_rank:
            doc_rrf_map[doc_id]["bm25_rank"] = bm25_rank[doc_id]
            score += 1.0 / (k + bm25_rank[doc_id])
        else:
            doc_rrf_map[doc_id]["bm25_rank"] = None
        if doc_id in semantic_rank:
            doc_rrf_map[doc_id]["semantic_rank"] = semantic_rank[doc_id]
            score += 1.0 / (k + semantic_rank[doc_id])
        else:
            doc_rrf_map[doc_id]["semantic_rank"] = None
        doc_rrf_map[doc_id]["rrf_score"] = score

    results = dict(
        sorted(doc_rrf_map.items(), key=lambda x: x[1]["rrf_score"], reverse=True)[
            :limit
        ]
    )
    return results


def rrf_score(rank, k=60):
    return 1 / (k + rank)
