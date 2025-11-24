from pathlib import Path

LLM_MODEL = "all-MiniLM-L6-v2"

EMBEDDING_CACHE_PATH = Path("cache") / "movie_embeddings.npy"
CHUNK_EMBEDDING_CACHE_PATH = Path("cache") / "movie_chunk_embeddings.npy"
CHUNK_METADATA_CACHE_PATH = Path("cache") / "movie_chunk_metadata.json"


SCORE_PRECISION = 2
