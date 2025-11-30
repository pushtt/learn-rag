import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

MOVIE_PATH = Path("./data/movies.json")


@dataclass
class Document:
    id: int
    title: str
    description: str


def load_documents(doc_path: Path) -> List[Document]:
    with open(doc_path, "r") as f:
        movies_json = json.load(f)

    movies = movies_json["movies"] if "movies" in movies_json else []
    return [Document(**m) for m in movies]


def load_document_map(doc_path: Path) -> Dict[int, Document]:
    with open(doc_path, "r") as f:
        movies_json = json.load(f)

    movies = movies_json["movies"] if "movies" in movies_json else []
    movie_map = {}
    for m in movies:
        d = Document(**m)
        movie_map[d.id] = d

    return movie_map
