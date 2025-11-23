from pathlib import Path

MOVIE_PATH = Path("./data/movies.json")
INDEX_CACHE_PATH = Path("cache") / "index.pkl"
DOCMAP_CACHE_PATH = Path("cache") / "docmap.pkl"
TF_CACHE_PATH = Path("cache") / "term_frequencies.pkl"
DOC_LENGTH_CACHE_PATH = Path("cache") / "doc_lengths.pkl"

BM25_K1 = 1.5
BM25_B = 0.75
