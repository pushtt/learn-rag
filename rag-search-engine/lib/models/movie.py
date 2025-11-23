import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

MOVIE_PATH = Path("./data/movies.json")


@dataclass
class Document:
    id: int
    title: str
    description: str


def load_documents(movies_path: Path) -> List[Document]:
    with open(movies_path, "r") as f:
        movies_json = json.load(f)

    movies = movies_json["movies"] if "movies" in movies_json else []
    return [Document(**m) for m in movies]
